"""Evaluate a trained food recognition checkpoint on the official test split."""

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision.datasets import Food101, ImageFolder

from food_recognition.model import image_transform, load_checkpoint


class IndexedTestDataset(Dataset):
    """Test dataset filtered to checkpoint classes and exposing source image paths."""

    def __init__(self, source: Dataset, paths: list[Path], raw_labels: list[int], source_classes: list[str], target_classes: list[str]):
        missing = set(target_classes) - set(source_classes)
        if missing:
            raise ValueError(f"Checkpoint classes missing from test dataset: {sorted(missing)}")
        target_index = {name: idx for idx, name in enumerate(target_classes)}
        self.source = source
        self.indices: list[int] = []
        self.paths: list[str] = []
        self.targets: list[int] = []
        for idx, raw_label in enumerate(raw_labels):
            name = source_classes[raw_label]
            if name in target_index:
                self.indices.append(idx)
                self.paths.append(str(paths[idx]))
                self.targets.append(target_index[name])
        if not self.indices:
            raise ValueError("No test images matched checkpoint classes")

    def __len__(self) -> int:
        return len(self.indices)

    def __getitem__(self, idx: int):
        image, _ = self.source[self.indices[idx]]
        return image, self.targets[idx], self.paths[idx]


def _load_test_dataset(dataset_type: str, data_root: Path, target_classes: list[str]) -> IndexedTestDataset:
    transform = image_transform(training=False)
    if dataset_type == "food101":
        ds = Food101(data_root, split="test", transform=transform, download=False)
        paths = [Path(p) for p in ds._image_files]
        raw_labels = ds._labels
        source_classes = ds.classes
    else:
        ds = ImageFolder(data_root / "test", transform=transform)
        paths = [Path(p) for p, _ in ds.samples]
        raw_labels = ds.targets
        source_classes = ds.classes
    return IndexedTestDataset(ds, paths, raw_labels, source_classes, target_classes)


def _select_samples(records: list[dict], limit: int) -> list[dict]:
    """Select representative samples spread across classes."""
    if len(records) <= limit:
        return records
    by_class: dict[str, list[dict]] = {}
    for rec in records:
        by_class.setdefault(rec["true_class"], []).append(rec)
    for items in by_class.values():
        items.sort(key=lambda x: x["confidence"], reverse=True)
    selected: list[dict] = []
    class_keys = sorted(by_class)
    idx = 0
    while len(selected) < limit:
        added = False
        for key in class_keys:
            if idx < len(by_class[key]):
                selected.append(by_class[key][idx])
                added = True
                if len(selected) == limit:
                    break
        if not added:
            break
        idx += 1
    return selected


def _save_confusion_matrix(cm: np.ndarray, classes: list[str], output_path: Path) -> None:
    fig_size = max(6, min(20, len(classes) * 1.1))
    fig, ax = plt.subplots(figsize=(fig_size, fig_size * 0.85))
    im = ax.imshow(cm, interpolation="nearest", cmap="Blues")
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    ax.set(
        xticks=np.arange(len(classes)),
        yticks=np.arange(len(classes)),
        xticklabels=classes,
        yticklabels=classes,
        ylabel="True label",
        xlabel="Predicted label",
        title="Test Confusion Matrix",
    )
    plt.setp(ax.get_xticklabels(), rotation=35, ha="right", rotation_mode="anchor")
    if len(classes) <= 20:
        thresh = cm.max() / 2.0 if cm.size else 0
        for i in range(cm.shape[0]):
            for j in range(cm.shape[1]):
                ax.text(
                    j, i, str(cm[i, j]),
                    ha="center", va="center",
                    color="white" if cm[i, j] > thresh else "black",
                )
    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)


def _save_sample_grid(correct: list[dict], incorrect: list[dict], output_path: Path) -> None:
    rows = [("Correct", correct), ("Incorrect", incorrect)]
    cols = max(len(correct), len(incorrect), 1)
    fig, axes = plt.subplots(2, cols, figsize=(cols * 2.4, 6.2))
    if cols == 1:
        axes = np.array([[axes[0]], [axes[1]]])

    for row_idx, (group_name, items) in enumerate(rows):
        for col_idx in range(cols):
            ax = axes[row_idx, col_idx]
            ax.axis("off")
            if col_idx >= len(items):
                continue
            item = items[col_idx]
            with Image.open(item["path"]) as img:
                ax.imshow(img.convert("RGB"))
            color = "green" if group_name == "Correct" else "crimson"
            ax.set_title(
                f"{group_name}\nT: {item['true_class']}\nP: {item['predicted_class']} ({item['confidence']:.0%})",
                fontsize=8,
                color=color,
            )
    fig.suptitle("Sample Test Predictions (Correct vs Incorrect)", fontsize=12)
    fig.tight_layout(rect=[0, 0, 1, 0.95], h_pad=1.5)
    fig.savefig(output_path, dpi=150)
    plt.close(fig)


def _compute_classification_metrics(targets: np.ndarray, preds: np.ndarray, classes: list[str]) -> tuple[np.ndarray, dict]:
    """Compute confusion matrix and per-class / macro / weighted precision, recall, F1."""
    num_classes = len(classes)
    cm = np.zeros((num_classes, num_classes), dtype=int)
    np.add.at(cm, (targets, preds), 1)

    per_class: dict[str, dict] = {}
    precisions, recalls, f1s, supports = [], [], [], []
    for i, name in enumerate(classes):
        tp = int(cm[i, i])
        fp = int(cm[:, i].sum() - tp)
        fn = int(cm[i, :].sum() - tp)
        support = int(cm[i, :].sum())
        prec = tp / (tp + fp) if (tp + fp) else 0.0
        rec = tp / (tp + fn) if (tp + fn) else 0.0
        f1 = (2 * prec * rec / (prec + rec)) if (prec + rec) else 0.0
        per_class[name] = {"precision": prec, "recall": rec, "f1-score": f1, "support": float(support)}
        precisions.append(prec)
        recalls.append(rec)
        f1s.append(f1)
        supports.append(support)

    total = float(sum(supports))
    macro = {
        "precision": float(np.mean(precisions)),
        "recall": float(np.mean(recalls)),
        "f1-score": float(np.mean(f1s)),
        "support": total,
    }
    weights = np.array(supports, dtype=float) / total if total else np.zeros(num_classes)
    weighted = {
        "precision": float(np.dot(precisions, weights)),
        "recall": float(np.dot(recalls, weights)),
        "f1-score": float(np.dot(f1s, weights)),
        "support": total,
    }
    return cm, {"per_class": per_class, "macro_avg": macro, "weighted_avg": weighted}


def evaluate_checkpoint(
    checkpoint_path: str | Path,
    dataset_type: str,
    data_root: str | Path,
    output_dir: str | Path,
    batch_size: int = 32,
    sample_count: int = 10,
) -> dict:
    """Run full test-set evaluation and save metrics, confusion matrix, and sample grids."""
    model, classes = load_checkpoint(checkpoint_path)
    device = torch.device("cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu")
    model = model.to(device).eval()

    test_ds = _load_test_dataset(dataset_type, Path(data_root), classes)
    loader = DataLoader(test_ds, batch_size=batch_size, shuffle=False)

    all_targets: list[int] = []
    all_preds: list[int] = []
    all_probs: list[np.ndarray] = []
    all_paths: list[str] = []

    with torch.inference_mode():
        for images, targets, paths in loader:
            logits = model(images.to(device))
            probs = torch.softmax(logits, dim=1).cpu().numpy()
            preds = probs.argmax(axis=1)
            all_targets.extend(targets.numpy().tolist())
            all_preds.extend(preds.tolist())
            all_probs.append(probs)
            all_paths.extend(paths)

    probs_mat = np.concatenate(all_probs, axis=0)
    targets_arr = np.array(all_targets)
    preds_arr = np.array(all_preds)
    top1_acc = float((preds_arr == targets_arr).mean())

    top_k = min(5, len(classes))
    topk_indices = np.argsort(-probs_mat, axis=1)[:, :top_k]
    topk_acc = float(np.mean([t in row for t, row in zip(targets_arr, topk_indices)]))

    cm, summary = _compute_classification_metrics(targets_arr, preds_arr, classes)

    correct_records: list[dict] = []
    incorrect_records: list[dict] = []
    for idx, (path, true_id, pred_id) in enumerate(zip(all_paths, all_targets, all_preds)):
        prob_row = probs_mat[idx]
        rec = {
            "path": path,
            "true_class": classes[true_id],
            "predicted_class": classes[pred_id],
            "confidence": float(prob_row[pred_id]),
            "true_class_confidence": float(prob_row[true_id]),
        }
        if true_id == pred_id:
            correct_records.append(rec)
        else:
            incorrect_records.append(rec)

    selected_correct = _select_samples(correct_records, sample_count)
    selected_incorrect = _select_samples(incorrect_records, sample_count)

    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)

    metrics = {
        "checkpoint": str(checkpoint_path),
        "dataset": dataset_type,
        "num_classes": len(classes),
        "classes": classes,
        "test_samples": len(all_targets),
        "correct_count": len(correct_records),
        "incorrect_count": len(incorrect_records),
        "top1_accuracy": top1_acc,
        "top5_accuracy": topk_acc,
        "top5_k_used": top_k,
        "macro_avg": summary["macro_avg"],
        "weighted_avg": summary["weighted_avg"],
        "per_class": summary["per_class"],
        "confusion_matrix": cm.tolist(),
    }

    (out / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    (out / "samples.json").write_text(
        json.dumps({"correct": selected_correct, "incorrect": selected_incorrect}, indent=2),
        encoding="utf-8",
    )
    _save_confusion_matrix(cm, classes, out / "confusion_matrix.png")
    _save_sample_grid(selected_correct, selected_incorrect, out / "sample_predictions.png")
    return metrics


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", default="artifacts/food_model.pt")
    parser.add_argument("--dataset", choices=["food101", "folders"], default="food101")
    parser.add_argument("--data-root", default="data")
    parser.add_argument("--output-dir", default="evaluation")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--sample-count", type=int, default=10)
    args = parser.parse_args()

    metrics = evaluate_checkpoint(
        checkpoint_path=args.checkpoint,
        dataset_type=args.dataset,
        data_root=args.data_root,
        output_dir=args.output_dir,
        batch_size=args.batch_size,
        sample_count=args.sample_count,
    )
    print(f"Evaluated {metrics['test_samples']} test images across {metrics['num_classes']} classes")
    print(f"Top-1 accuracy: {metrics['top1_accuracy']:.4f}")
    print(f"Top-{metrics['top5_k_used']} accuracy: {metrics['top5_accuracy']:.4f}")
    print(f"Macro F1: {metrics['macro_avg']['f1-score']:.4f}")


if __name__ == "__main__":
    main()
