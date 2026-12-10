"""Train a Food-101 or folder-based food classifier."""

import argparse
import random
from pathlib import Path

import torch
from torch.utils.data import DataLoader, Dataset, Subset
from torchvision.datasets import Food101, ImageFolder

from .model import image_transform, make_model, save_checkpoint


class SelectedClasses(Dataset):
    def __init__(self, source: Dataset, source_labels: list[int], selected_ids: list[int]):
        self.source = source
        self.indices = [i for i, label in enumerate(source_labels) if label in selected_ids]
        self.mapping = {old: new for new, old in enumerate(selected_ids)}
        if not self.indices:
            raise ValueError("No images matched the selected classes")

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, index):
        image, label = self.source[self.indices[index]]
        return image, self.mapping[label]


def _load_split(args, split: str, transform):
    if args.dataset == "food101":
        dataset = Food101(args.data_root, split=split, transform=transform, download=True)
        names = dataset.classes
        raw_labels = dataset._labels
    else:
        dataset = ImageFolder(Path(args.data_root) / split, transform=transform)
        names = dataset.classes
        raw_labels = dataset.targets
    if args.classes:
        unknown = set(args.classes) - set(names)
        if unknown:
            raise ValueError(f"Unknown {args.dataset} classes: {sorted(unknown)}")
        selected = [name for name in names if name in args.classes]
        ids = [names.index(name) for name in selected]
        dataset = SelectedClasses(dataset, raw_labels, ids)
        names = selected
    return dataset, names


def load_datasets(args):
    train, names = _load_split(args, "train", image_transform(training=True))
    test, test_names = _load_split(args, "test", image_transform())
    if names != test_names:
        raise ValueError("Train and test splits must contain identical class names")
    if len(names) < 2:
        raise ValueError("At least two classes are required")
    return train, test, names


def split_train_val(train_dataset: Dataset, val_source: Dataset, val_fraction: float, seed: int):
    """Split only the training partition into deterministic train/val subsets."""
    if not 0.0 < val_fraction < 1.0:
        raise ValueError("val_fraction must be between 0 and 1")
    total = len(train_dataset)
    val_size = max(1, int(total * val_fraction))
    if val_size >= total:
        raise ValueError("Training set too small for the requested val_fraction")
    perm = torch.randperm(total, generator=torch.Generator().manual_seed(seed)).tolist()
    return Subset(train_dataset, perm[val_size:]), Subset(val_source, perm[:val_size])


def evaluate(model, loader, device):
    model.eval()
    correct = total = 0
    with torch.inference_mode():
        for images, labels in loader:
            predictions = model(images.to(device)).argmax(dim=1)
            correct += (predictions == labels.to(device)).sum().item()
            total += labels.numel()
    return correct / total if total else 0.0


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=["food101", "folders"], default="food101")
    parser.add_argument("--data-root", default="data")
    parser.add_argument("--output", default="artifacts/food_model.pt")
    parser.add_argument("--classes", nargs="+", help="Exact dataset class names")
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--learning-rate", type=float, default=0.0003)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--val-fraction", type=float, default=0.0,
                        help="Hold out a deterministic fraction of the training split for validation")
    parser.add_argument("--no-pretrained", action="store_true")
    args = parser.parse_args()
    if args.epochs < 1 or args.batch_size < 1 or args.learning_rate <= 0:
        parser.error("epochs, batch size, and learning rate must be positive")
    if not 0.0 <= args.val_fraction < 1.0:
        parser.error("val-fraction must be in [0, 1)")

    random.seed(args.seed)
    torch.manual_seed(args.seed)
    train, test, classes = load_datasets(args)
    val_loader = None
    if args.val_fraction > 0:
        val_source, _ = _load_split(args, "train", image_transform())
        train, val_dataset = split_train_val(train, val_source, args.val_fraction, args.seed)
        val_loader = DataLoader(val_dataset, batch_size=args.batch_size)
    generator = torch.Generator().manual_seed(args.seed)
    train_loader = DataLoader(train, batch_size=args.batch_size, shuffle=True, generator=generator)
    test_loader = DataLoader(test, batch_size=args.batch_size)
    device = torch.device("cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu")
    model = make_model(len(classes), pretrained=not args.no_pretrained).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate)
    loss_fn = torch.nn.CrossEntropyLoss()
    print(f"Training {len(train)} images across {len(classes)} classes on {device}", flush=True)
    best_val_acc = -1.0
    best_state = None
    for epoch in range(args.epochs):
        model.train()
        loss_sum = 0.0
        for images, labels in train_loader:
            images, labels = images.to(device), labels.to(device)
            optimizer.zero_grad()
            loss = loss_fn(model(images), labels)
            loss.backward()
            optimizer.step()
            loss_sum += loss.item() * labels.numel()
        msg = f"epoch {epoch + 1}/{args.epochs} loss={loss_sum / len(train):.4f}"
        if val_loader is not None:
            val_acc = evaluate(model, val_loader, device)
            msg += f" val_acc={val_acc:.4f}"
            if val_acc >= best_val_acc:
                best_val_acc = val_acc
                best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
        print(msg, flush=True)
    if best_state is not None:
        model.load_state_dict(best_state)
    save_checkpoint(args.output, model.cpu(), classes)
    model.to(device)
    print(f"Official test accuracy={evaluate(model, test_loader, device):.4f}")
    print(f"Saved checkpoint: {args.output}")


if __name__ == "__main__":
    main()
