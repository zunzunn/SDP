"""Attack (FGSM, PGD) and defence helpers for the food classifier.

All attacks work on images with pixel values in [0, 1]. The model itself expects
normalised input, so `Normalized` adds that step in front of the real model.
"""

import torch
from torchvision import transforms
from torchvision.transforms import functional as TF

MEAN = (0.485, 0.456, 0.406)
STD = (0.229, 0.224, 0.225)


class Normalized(torch.nn.Module):
    """Wrap a model so it accepts pixel values in [0, 1]."""

    def __init__(self, model: torch.nn.Module):
        super().__init__()
        self.model = model
        self.register_buffer("mean", torch.tensor(MEAN).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor(STD).view(1, 3, 1, 1))

    def forward(self, x):
        return self.model((x - self.mean) / self.std)


def raw_transform(training: bool = False):
    steps = [transforms.Resize((224, 224))]
    if training:
        steps.append(transforms.RandomHorizontalFlip())
    return transforms.Compose(steps + [transforms.ToTensor()])


def fgsm(model, images, labels, eps):
    """One step: move every pixel by eps in the direction that raises the loss."""
    images = images.clone().requires_grad_(True)
    loss = torch.nn.functional.cross_entropy(model(images), labels)
    grad, = torch.autograd.grad(loss, images)
    return (images + eps * grad.sign()).clamp(0, 1).detach()


def pgd(model, images, labels, eps, steps=10, step_size=None):
    """Many small FGSM steps, each kept within eps of the original image."""
    step_size = step_size or eps / 4
    adv = images.clone()
    for _ in range(steps):
        adv.requires_grad_(True)
        loss = torch.nn.functional.cross_entropy(model(adv), labels)
        grad, = torch.autograd.grad(loss, adv)
        adv = adv.detach() + step_size * grad.sign()
        adv = torch.min(torch.max(adv, images - eps), images + eps).clamp(0, 1)
    return adv.detach()


def blur(images):
    """Defence: smooth the image so tiny pixel noise is washed out."""
    return TF.gaussian_blur(images, kernel_size=5, sigma=1.0)


def adversarial_finetune(model, loader, epochs, eps_choices, lr, log=print):
    """Defence: train on a mix of clean and FGSM-attacked images."""
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr)
    for epoch in range(epochs):
        total = 0.0
        count = 0
        for step, (images, labels) in enumerate(loader):
            eps = eps_choices[step % len(eps_choices)]
            model.eval()
            adv = fgsm(model, images, labels, eps)
            model.train()
            optimizer.zero_grad()
            loss = (torch.nn.functional.cross_entropy(model(images), labels)
                    + torch.nn.functional.cross_entropy(model(adv), labels)) / 2
            loss.backward()
            optimizer.step()
            total += loss.item() * labels.numel()
            count += labels.numel()
        log(f"adversarial fine-tune epoch {epoch + 1}/{epochs} loss={total / count:.4f}")
    model.eval()
    return model
