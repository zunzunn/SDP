"""Model construction, checkpoint I/O, and image inference."""

from pathlib import Path

import torch
from PIL import Image
from torchvision import models, transforms

IMAGE_SIZE = 224
ARCHITECTURE = "mobilenet_v3_small"


def make_model(num_classes: int, pretrained: bool = False) -> torch.nn.Module:
    weights = models.MobileNet_V3_Small_Weights.DEFAULT if pretrained else None
    model = models.mobilenet_v3_small(weights=weights)
    model.classifier[-1] = torch.nn.Linear(model.classifier[-1].in_features, num_classes)
    return model


def image_transform(training: bool = False):
    common = [transforms.Resize((IMAGE_SIZE, IMAGE_SIZE))]
    if training:
        common.append(transforms.RandomHorizontalFlip())
    return transforms.Compose(common + [
        transforms.ToTensor(),
        transforms.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
    ])


def save_checkpoint(path: str | Path, model: torch.nn.Module, classes: list[str]) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"architecture": ARCHITECTURE, "classes": classes,
                "image_size": IMAGE_SIZE, "state_dict": model.state_dict()}, path)


def load_checkpoint(path: str | Path) -> tuple[torch.nn.Module, list[str]]:
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    if checkpoint.get("architecture") != ARCHITECTURE or checkpoint.get("image_size") != IMAGE_SIZE:
        raise ValueError("Unsupported checkpoint architecture or image size")
    classes = checkpoint["classes"]
    if not classes or len(classes) != len(set(classes)):
        raise ValueError("Checkpoint has invalid classes")
    model = make_model(len(classes))
    model.load_state_dict(checkpoint["state_dict"])
    model.eval()
    return model, classes


@torch.inference_mode()
def predict(model: torch.nn.Module, classes: list[str], image: Image.Image, top_k: int = 5) -> list[dict]:
    tensor = image_transform()(image.convert("RGB")).unsqueeze(0)
    probabilities = torch.softmax(model(tensor), dim=1)[0]
    values, indices = torch.topk(probabilities, min(top_k, len(classes)))
    return [{"class_name": classes[index], "confidence": float(value)}
            for value, index in zip(values.tolist(), indices.tolist())]
