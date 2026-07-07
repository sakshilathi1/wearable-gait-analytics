from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import accuracy_score, classification_report, f1_score
from sklearn.preprocessing import LabelEncoder
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from wearable_gait.config import FIGURES_DIR, MODELS_DIR, PipelineConfig, RESULTS_DIR
from wearable_gait.dataset import build_windowed_dataset
from wearable_gait.plots import plot_confusion_matrix_png
from wearable_gait.signal_quality import summarize_quality
from wearable_gait.utils import ensure_dirs, save_json


class CNN1D(nn.Module):
    def __init__(self, n_channels: int, n_classes: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv1d(n_channels, 32, kernel_size=5, padding=2),
            nn.BatchNorm1d(32),
            nn.ReLU(),
            nn.MaxPool1d(2),
            nn.Conv1d(32, 64, kernel_size=5, padding=2),
            nn.BatchNorm1d(64),
            nn.ReLU(),
            nn.MaxPool1d(2),
            nn.Conv1d(64, 128, kernel_size=3, padding=1),
            nn.BatchNorm1d(128),
            nn.ReLU(),
            nn.AdaptiveAvgPool1d(1),
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(0.2),
            nn.Linear(128, n_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.transpose(1, 2)
        return self.classifier(self.net(x))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train PyTorch 1D-CNN on raw windows.")
    parser.add_argument("--data", type=Path, default=Path("data/raw"))
    parser.add_argument("--out", type=Path, default=RESULTS_DIR)
    parser.add_argument("--models-dir", type=Path, default=MODELS_DIR)
    parser.add_argument("--sampling-rate-hz", type=int, default=50)
    parser.add_argument("--window-size", type=int, default=100)
    parser.add_argument("--step-size", type=int, default=50)
    parser.add_argument("--epochs", type=int, default=8)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=1e-3)
    return parser.parse_args()


def make_loader(X: np.ndarray, y: np.ndarray, batch_size: int, shuffle: bool) -> DataLoader:
    ds = TensorDataset(torch.tensor(X, dtype=torch.float32), torch.tensor(y, dtype=torch.long))
    return DataLoader(ds, batch_size=batch_size, shuffle=shuffle)


def evaluate_model(model: nn.Module, loader: DataLoader, device: torch.device) -> tuple[np.ndarray, np.ndarray]:
    model.eval()
    preds: list[np.ndarray] = []
    truths: list[np.ndarray] = []
    with torch.no_grad():
        for xb, yb in loader:
            xb = xb.to(device)
            logits = model(xb)
            pred = torch.argmax(logits, dim=1).cpu().numpy()
            preds.append(pred)
            truths.append(yb.numpy())
    return np.concatenate(truths), np.concatenate(preds)


def main() -> None:
    args = parse_args()
    ensure_dirs(args.out, args.models_dir, FIGURES_DIR)
    config = PipelineConfig(
        sampling_rate_hz=args.sampling_rate_hz,
        window_size=args.window_size,
        step_size=args.step_size,
    )
    dataset = build_windowed_dataset(args.data, config, make_plot=False, figures_dir=FIGURES_DIR)
    X = dataset["normalized_windows"]
    y_text = dataset["labels"]

    encoder = LabelEncoder()
    y = encoder.fit_transform(y_text)
    labels = list(encoder.classes_)

    train_idx = dataset["train_idx"]
    val_idx = dataset["val_idx"]
    test_idx = dataset["test_idx"]

    train_loader = make_loader(X[train_idx], y[train_idx], args.batch_size, shuffle=True)
    val_loader = make_loader(X[val_idx], y[val_idx], args.batch_size, shuffle=False) if val_idx.any() else None
    test_loader = make_loader(X[test_idx], y[test_idx], args.batch_size, shuffle=False)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = CNN1D(n_channels=X.shape[-1], n_classes=len(labels)).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    criterion = nn.CrossEntropyLoss()

    history: list[dict[str, float]] = []
    best_state = None
    best_val_f1 = -1.0

    for epoch in range(1, args.epochs + 1):
        model.train()
        losses = []
        for xb, yb in train_loader:
            xb = xb.to(device)
            yb = yb.to(device)
            optimizer.zero_grad()
            logits = model(xb)
            loss = criterion(logits, yb)
            loss.backward()
            optimizer.step()
            losses.append(float(loss.item()))

        eval_loader = val_loader or test_loader
        val_true, val_pred = evaluate_model(model, eval_loader, device)
        val_f1 = f1_score(val_true, val_pred, average="macro")
        history.append({"epoch": epoch, "train_loss": float(np.mean(losses)), "val_macro_f1": float(val_f1)})
        print(f"epoch={epoch} loss={np.mean(losses):.4f} val_macro_f1={val_f1:.4f}")
        if val_f1 > best_val_f1:
            best_val_f1 = float(val_f1)
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}

    if best_state is not None:
        model.load_state_dict(best_state)

    test_true, test_pred = evaluate_model(model, test_loader, device)
    test_true_labels = encoder.inverse_transform(test_true)
    test_pred_labels = encoder.inverse_transform(test_pred)

    metrics = {
        "warning": "Use resume metrics only if this was run on real data, not synthetic demo data.",
        "device": str(device),
        "sampling_rate_hz": config.sampling_rate_hz,
        "window_size": config.window_size,
        "step_size": config.step_size,
        "sensor_columns": dataset["sensor_columns"],
        "n_windows": int(len(X)),
        "n_subjects": int(len(set(dataset["subjects"]))),
        "subjects_train": sorted(set(dataset["subjects"][train_idx])),
        "subjects_val": sorted(set(dataset["subjects"][val_idx])),
        "subjects_test": sorted(set(dataset["subjects"][test_idx])),
        "quality_summary": summarize_quality(dataset["windows"], dataset["sensor_columns"]),
        "history": history,
        "test": {
            "accuracy": accuracy_score(test_true_labels, test_pred_labels),
            "macro_f1": f1_score(test_true_labels, test_pred_labels, average="macro"),
            "classification_report": classification_report(
                test_true_labels,
                test_pred_labels,
                labels=labels,
                output_dict=True,
                zero_division=0,
            ),
        },
    }

    plot_confusion_matrix_png(
        test_true_labels,
        test_pred_labels,
        labels,
        FIGURES_DIR / "cnn_confusion_matrix.png",
        "1D-CNN confusion matrix",
    )

    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "labels": labels,
            "sensor_columns": dataset["sensor_columns"],
            "normalization_mean": dataset["normalization_mean"],
            "normalization_std": dataset["normalization_std"],
            "window_size": config.window_size,
            "sampling_rate_hz": config.sampling_rate_hz,
        },
        args.models_dir / "cnn_model.pt",
    )
    save_json(metrics, args.out / "cnn_metrics.json")
    print(f"CNN training complete. Results written to {args.out / 'cnn_metrics.json'}")


if __name__ == "__main__":
    main()
