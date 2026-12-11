"""Attack the trained food model and test simple defences.

    python -m security.run_experiment

Steps
1. Attack the normal model with FGSM (one step) and PGD (10 steps).
2. Defence A: blur the input before the model.
3. Detection: flag an image when the model and the blurred model disagree.
4. Defence B: fine-tune a copy of the model on attacked images.
5. Integrity: SHA-256 check of the model file, including a tampered copy.

Results go to security/results.json and security/results.png. The trained model
in artifacts/food_model.pt is never changed.
"""

import argparse
import json
import shutil
import tempfile
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
from torch.utils.data import DataLoader, Subset
from torchvision.datasets import ImageFolder

from food_recognition.model import load_checkpoint, save_checkpoint
from security import integrity
from security.robustness import Normalized, adversarial_finetune, blur, fgsm, pgd, raw_transform

EPS_LIST = [2 / 255, 4 / 255, 8 / 255]
PGD_EPS = 4 / 255


def log(message):
    print(f"[{time.strftime('%H:%M:%S')}] {message}", flush=True)


def pct(value):
    return round(100 * value, 2)


def evaluate(model, loader):
    """Return all accuracy numbers for one model on the test images."""
    model.eval()
    keys = ["n", "clean_ok", "blur_clean_ok", "flag_clean"]
    totals = {k: 0 for k in keys}
    for eps in EPS_LIST:
        name = round(eps * 255)
        for k in ("adv_ok", "flipped", "blur_adv_ok", "flag_adv"):
            totals[f"{k}_{name}"] = 0
    for k in ("pgd_ok", "pgd_flipped", "pgd_blur_ok"):
        totals[k] = 0
    for images, labels in loader:
        with torch.no_grad():
            clean_pred = model(images).argmax(1)
            blur_pred = model(blur(images)).argmax(1)
        clean_ok = clean_pred == labels
        totals["n"] += labels.numel()
        totals["clean_ok"] += clean_ok.sum().item()
        totals["blur_clean_ok"] += (blur_pred == labels).sum().item()
        totals["flag_clean"] += (clean_pred != blur_pred).sum().item()
        attacks = {round(e * 255): fgsm(model, images, labels, e) for e in EPS_LIST}
        for name, adv in attacks.items():
            with torch.no_grad():
                adv_pred = model(adv).argmax(1)
                adv_blur_pred = model(blur(adv)).argmax(1)
            totals[f"adv_ok_{name}"] += (adv_pred == labels).sum().item()
            totals[f"flipped_{name}"] += (clean_ok & (adv_pred != labels)).sum().item()
            totals[f"blur_adv_ok_{name}"] += (adv_blur_pred == labels).sum().item()
            totals[f"flag_adv_{name}"] += (adv_pred != adv_blur_pred).sum().item()
        adv = pgd(model, images, labels, PGD_EPS)
        with torch.no_grad():
            adv_pred = model(adv).argmax(1)
            adv_blur_pred = model(blur(adv)).argmax(1)
        totals["pgd_ok"] += (adv_pred == labels).sum().item()
        totals["pgd_flipped"] += (clean_ok & (adv_pred != labels)).sum().item()
        totals["pgd_blur_ok"] += (adv_blur_pred == labels).sum().item()
    n, ok = totals["n"], totals["clean_ok"]
    result = {
        "images": n,
        "clean_accuracy": pct(ok / n),
        "clean_accuracy_with_blur": pct(totals["blur_clean_ok"] / n),
        "false_positive_rate_of_detector": pct(totals["flag_clean"] / n),
        "pgd_4_255": {
            "accuracy": pct(totals["pgd_ok"] / n),
            "attack_success_rate": pct(totals["pgd_flipped"] / ok),
            "accuracy_with_blur": pct(totals["pgd_blur_ok"] / n),
        },
    }
    for eps in EPS_LIST:
        name = round(eps * 255)
        result[f"fgsm_{name}_255"] = {
            "accuracy": pct(totals[f"adv_ok_{name}"] / n),
            "attack_success_rate": pct(totals[f"flipped_{name}"] / ok),
            "accuracy_with_blur": pct(totals[f"blur_adv_ok_{name}"] / n),
            "detection_rate": pct(totals[f"flag_adv_{name}"] / n),
        }
    return result


def integrity_check(checkpoint: Path):
    """Check the real file, then a copy with one changed byte."""
    integrity.write_hash(checkpoint)
    genuine = integrity.verify(checkpoint)
    with tempfile.TemporaryDirectory() as folder:
        copy = Path(folder) / checkpoint.name
        shutil.copy(checkpoint, copy)
        shutil.copy(integrity.hash_file_for(checkpoint), integrity.hash_file_for(copy))
        data = bytearray(copy.read_bytes())
        data[len(data) // 2] ^= 0x01
        copy.write_bytes(bytes(data))
        tampered = integrity.verify(copy)
    return {"sha256": integrity.sha256_of(checkpoint), "genuine_file_passes": genuine,
            "tampered_file_passes": tampered}


def draw_chart(results, path):
    labels = ["clean", "FGSM 2/255", "FGSM 4/255", "FGSM 8/255", "PGD 4/255"]
    series = {
        "Normal model": ("baseline", "accuracy"),
        "Normal model + blur": ("baseline", "accuracy_with_blur"),
        "Fine-tuned on attacked images": ("robust", "accuracy"),
    }
    colors = ["#c0392b", "#e69f00", "#1f77b4"]
    keys = ["clean", "fgsm_2_255", "fgsm_4_255", "fgsm_8_255", "pgd_4_255"]
    fig, ax = plt.subplots(figsize=(9, 4.5))
    width = 0.26
    for i, (title, (model, field)) in enumerate(series.items()):
        values = []
        for key in keys:
            r = results[model]
            if key == "clean":
                values.append(r["clean_accuracy_with_blur"] if field == "accuracy_with_blur" else r["clean_accuracy"])
            else:
                values.append(r[key][field])
        bars = ax.bar([x + (i - 1) * width for x in range(len(keys))], values, width, label=title, color=colors[i])
        ax.bar_label(bars, fmt="%.0f", fontsize=8)
    ax.set_xticks(range(len(keys)), labels)
    ax.set_ylabel("Accuracy on test images (%)")
    ax.set_ylim(0, 105)
    ax.set_title("Food model accuracy: clean images and attacked images")
    ax.legend(loc="upper right", fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=150)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", default="artifacts/food_model.pt")
    parser.add_argument("--data-root", default="data")
    parser.add_argument("--robust-output", default="artifacts/food_model_robust.pt")
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--limit", type=int, default=0, help="Use only the first N test images (quick test)")
    parser.add_argument("--output", default="security/results.json")
    parser.add_argument("--chart", default="security/results.png")
    args = parser.parse_args()
    torch.manual_seed(42)

    checkpoint = Path(args.checkpoint)
    base, classes = load_checkpoint(checkpoint)
    base = Normalized(base).eval()
    for p in base.parameters():
        p.requires_grad_(False)

    test = ImageFolder(Path(args.data_root) / "test", transform=raw_transform())
    if test.classes != classes:
        raise SystemExit(f"Class order differs: {test.classes} vs {classes}")
    if args.limit:
        step = max(1, len(test) // args.limit)
        test = Subset(test, list(range(0, len(test), step))[: args.limit])
    test_loader = DataLoader(test, batch_size=32)

    results = {"classes": classes, "settings": {
        "fgsm_eps": ["2/255", "4/255", "8/255"], "pgd_eps": "4/255", "pgd_steps": 10,
        "blur": "Gaussian, kernel 5, sigma 1", "finetune_epochs": args.epochs, "seed": 42}}
    results["integrity"] = integrity_check(checkpoint)
    log(f"integrity: {results['integrity']}")

    log("attacking the normal model")
    results["baseline"] = evaluate(base, test_loader)
    log(json.dumps(results["baseline"]))

    log("fine-tuning a copy on attacked images")
    robust_inner, _ = load_checkpoint(checkpoint)
    robust = Normalized(robust_inner)
    for p in robust.parameters():
        p.requires_grad_(True)
    train = ImageFolder(Path(args.data_root) / "train", transform=raw_transform(training=True))
    if args.limit:
        train = Subset(train, list(range(0, len(train), max(1, len(train) // (args.limit * 2)))))
    generator = torch.Generator().manual_seed(42)
    train_loader = DataLoader(train, batch_size=32, shuffle=True, generator=generator)
    adversarial_finetune(robust, train_loader, args.epochs, EPS_LIST, 1e-4, log)
    for p in robust.parameters():
        p.requires_grad_(False)
    save_checkpoint(args.robust_output, robust.model, classes)
    results["robust"] = evaluate(robust, test_loader)
    log(json.dumps(results["robust"]))

    Path(args.output).write_text(json.dumps(results, indent=2) + "\n")
    draw_chart(results, args.chart)
    log(f"wrote {args.output} and {args.chart}")


if __name__ == "__main__":
    main()
