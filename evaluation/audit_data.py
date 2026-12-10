"""Audit Food-101 (or folder) splits, class counts, overlap, and image integrity."""

import argparse
import json
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from PIL import Image, UnidentifiedImageError
from torchvision.datasets import Food101, ImageFolder

DEFAULT_DEMO_CLASSES = ["pizza", "hamburger", "sushi", "spaghetti_bolognese", "ice_cream"]


def _verify_image(item: tuple[Path, str]) -> dict:
    path, class_name = item
    try:
        with Image.open(path) as img:
            img.load()
            return {
                "ok": True,
                "class_name": class_name,
                "size": list(img.size),
                "mode": img.mode,
            }
    except (UnidentifiedImageError, OSError, ValueError) as exc:
        return {
            "ok": False,
            "path": str(path),
            "class_name": class_name,
            "error": str(exc),
        }


def _collect_split(dataset_type: str, data_root: Path, split: str):
    if dataset_type == "food101":
        ds = Food101(data_root, split=split, download=False)
        paths = [Path(p) for p in ds._image_files]
        labels = ds._labels
        classes = ds.classes
        class_to_idx = ds.class_to_idx
    else:
        ds = ImageFolder(data_root / split)
        paths = [Path(p) for p, _ in ds.samples]
        labels = ds.targets
        classes = ds.classes
        class_to_idx = ds.class_to_idx
    return paths, labels, classes, class_to_idx


def audit_split(paths: list[Path], labels: list[int], classes: list[str], workers: int = 8) -> dict:
    """Verify all images in a split and summarize counts, modes, and corrupt files."""
    per_class = Counter(classes[label] for label in labels)
    items = [(path, classes[label]) for path, label in zip(paths, labels)]
    modes = Counter()
    widths: list[int] = []
    heights: list[int] = []
    corrupt: list[dict] = []

    with ThreadPoolExecutor(max_workers=max(1, workers)) as pool:
        for res in pool.map(_verify_image, items, chunksize=64):
            if res["ok"]:
                modes[res["mode"]] += 1
                widths.append(res["size"][0])
                heights.append(res["size"][1])
            else:
                corrupt.append({k: v for k, v in res.items() if k != "ok"})

    counts_list = [per_class[c] for c in classes]
    return {
        "total_images": len(paths),
        "num_classes": len(classes),
        "min_per_class": min(counts_list) if counts_list else 0,
        "max_per_class": max(counts_list) if counts_list else 0,
        "corrupt_count": len(corrupt),
        "corrupt_files": corrupt,
        "image_modes": dict(modes),
        "width_range": [min(widths), max(widths)] if widths else None,
        "height_range": [min(heights), max(heights)] if heights else None,
        "per_class_counts": {c: per_class[c] for c in classes},
    }


def run_audit(
    dataset_type: str,
    data_root: str | Path,
    demo_classes: list[str],
    workers: int = 8,
) -> dict:
    """Run full audit across train and test splits."""
    root = Path(data_root)
    tr_paths, tr_labels, tr_classes, class_to_idx = _collect_split(dataset_type, root, "train")
    te_paths, te_labels, te_classes, _ = _collect_split(dataset_type, root, "test")
    if tr_classes != te_classes:
        raise ValueError("Train and test splits do not share identical class lists")

    train_report = audit_split(tr_paths, tr_labels, tr_classes, workers=workers)
    test_report = audit_split(te_paths, te_labels, te_classes, workers=workers)
    overlap = len({p.resolve() for p in tr_paths} & {p.resolve() for p in te_paths})

    missing_demo = [c for c in demo_classes if c not in class_to_idx]
    if missing_demo:
        raise ValueError(f"Demo classes not found in dataset: {missing_demo}")

    demo_summary = {
        name: {
            "class_id": class_to_idx[name],
            "train_count": train_report["per_class_counts"][name],
            "test_count": test_report["per_class_counts"][name],
        }
        for name in demo_classes
    }

    return {
        "dataset": dataset_type,
        "data_root": str(root),
        "num_classes": len(tr_classes),
        "classes": tr_classes,
        "class_to_idx": class_to_idx,
        "train_test_path_overlap": overlap,
        "demo_classes": demo_summary,
        "splits": {
            "train": train_report,
            "test": test_report,
        },
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=["food101", "folders"], default="food101")
    parser.add_argument("--data-root", default="data")
    parser.add_argument("--output", default="evaluation/data_audit.json")
    parser.add_argument("--demo-classes", nargs="+", default=DEFAULT_DEMO_CLASSES)
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()

    report = run_audit(args.dataset, args.data_root, args.demo_classes, workers=args.workers)
    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")

    tr = report["splits"]["train"]
    te = report["splits"]["test"]
    print(f"Classes: {report['num_classes']} | Train: {tr['total_images']} (corrupt={tr['corrupt_count']}) | Test: {te['total_images']} (corrupt={te['corrupt_count']})")
    print(f"Train/test file overlap: {report['train_test_path_overlap']}")
    print(f"Saved audit report to {out_path}")


if __name__ == "__main__":
    main()
