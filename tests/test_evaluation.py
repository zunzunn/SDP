from pathlib import Path

from PIL import Image

from evaluation.audit_data import run_audit
from evaluation.evaluate import evaluate_checkpoint
from food_recognition.model import make_model, save_checkpoint
from food_recognition.train import split_train_val


def _make_folder_dataset(root: Path, corrupt_test_file: bool = False) -> None:
    classes = ["hamburger", "pizza"]
    for split, per_class in [("train", 4), ("test", 3)]:
        for cls in classes:
            cls_dir = root / split / cls
            cls_dir.mkdir(parents=True, exist_ok=True)
            for idx in range(per_class):
                img_path = cls_dir / f"{idx}.jpg"
                Image.new("RGB", (32, 32), color=(idx * 40, 100, 150)).save(img_path, format="JPEG")
    if corrupt_test_file:
        (root / "test" / "pizza" / "corrupt.jpg").write_bytes(b"not-a-valid-image")


def test_split_train_val_is_deterministic():
    train_items = list(range(10))
    val_source = list(range(10))
    tr1, va1 = split_train_val(train_items, val_source, 0.2, seed=42)
    tr2, va2 = split_train_val(train_items, val_source, 0.2, seed=42)
    assert tr1.indices == tr2.indices
    assert va1.indices == va2.indices
    assert set(tr1.indices).isdisjoint(set(va1.indices))
    assert len(tr1) + len(va1) == 10


def test_audit_detects_counts_and_corrupt_images(tmp_path):
    _make_folder_dataset(tmp_path, corrupt_test_file=True)
    report = run_audit("folders", tmp_path, demo_classes=["pizza", "hamburger"], workers=2)
    assert report["num_classes"] == 2
    assert report["train_test_path_overlap"] == 0
    assert report["splits"]["train"]["total_images"] == 8
    assert report["splits"]["train"]["corrupt_count"] == 0
    assert report["splits"]["test"]["total_images"] == 7
    assert report["splits"]["test"]["corrupt_count"] == 1
    assert report["demo_classes"]["pizza"]["train_count"] == 4


def test_evaluate_checkpoint_generates_artifacts(tmp_path):
    data_root = tmp_path / "dataset"
    _make_folder_dataset(data_root, corrupt_test_file=False)
    ckpt = tmp_path / "model.pt"
    save_checkpoint(ckpt, make_model(2), ["hamburger", "pizza"])
    out_dir = tmp_path / "eval_out"

    metrics = evaluate_checkpoint(ckpt, "folders", data_root, out_dir, batch_size=2, sample_count=2)
    assert metrics["test_samples"] == 6
    assert metrics["num_classes"] == 2
    assert metrics["top5_k_used"] == 2
    assert (out_dir / "metrics.json").exists()
    assert (out_dir / "samples.json").exists()
    assert (out_dir / "confusion_matrix.png").exists()
    assert (out_dir / "sample_predictions.png").exists()
