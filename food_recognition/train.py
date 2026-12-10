"""Train a Food-101 or folder-based food classifier."""

import argparse
import random
from pathlib import Path

import torch
from torch.utils.data import DataLoader, Dataset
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


def load_datasets(args):
    transform_train = image_transform(training=True)
    transform_test = image_transform()
    if args.dataset == "food101":
        train = Food101(args.data_root, split="train", transform=transform_train, download=True)
        test = Food101(args.data_root, split="test", transform=transform_test, download=True)
        names = train.classes
        if args.classes:
            unknown = set(args.classes) - set(names)
            if unknown:
                raise ValueError(f"Unknown Food-101 classes: {sorted(unknown)}")
            selected = [name for name in names if name in args.classes]
            ids = [names.index(name) for name in selected]
            train = SelectedClasses(train, train._labels, ids)
            test = SelectedClasses(test, test._labels, ids)
            names = selected
    else:
        root = Path(args.data_root)
        train = ImageFolder(root / "train", transform=transform_train)
        test = ImageFolder(root / "test", transform=transform_test)
        if train.classes != test.classes:
            raise ValueError("Train and test folders must contain identical class names")
        names = train.classes
        if args.classes:
            unknown = set(args.classes) - set(names)
            if unknown:
                raise ValueError(f"Unknown folder classes: {sorted(unknown)}")
            selected = [name for name in names if name in args.classes]
            ids = [names.index(name) for name in selected]
            train = SelectedClasses(train, train.targets, ids)
            test = SelectedClasses(test, test.targets, ids)
            names = selected
    if len(names) < 2:
        raise ValueError("At least two classes are required")
    return train, test, names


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
    parser.add_argument("--no-pretrained", action="store_true")
    args = parser.parse_args()
    if args.epochs < 1 or args.batch_size < 1 or args.learning_rate <= 0:
        parser.error("epochs, batch size, and learning rate must be positive")

    random.seed(args.seed)
    torch.manual_seed(args.seed)
    train, test, classes = load_datasets(args)
    generator = torch.Generator().manual_seed(args.seed)
    train_loader = DataLoader(train, batch_size=args.batch_size, shuffle=True, generator=generator)
    test_loader = DataLoader(test, batch_size=args.batch_size)
    device = torch.device("cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu")
    model = make_model(len(classes), pretrained=not args.no_pretrained).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate)
    loss_fn = torch.nn.CrossEntropyLoss()
    print(f"Training {len(train)} images across {len(classes)} classes on {device}", flush=True)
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
        print(f"epoch {epoch + 1}/{args.epochs} loss={loss_sum / len(train):.4f}", flush=True)
    save_checkpoint(args.output, model.cpu(), classes)
    model.to(device)
    print(f"Official test accuracy={evaluate(model, test_loader, device):.4f}")
    print(f"Saved checkpoint: {args.output}")


if __name__ == "__main__":
    main()
