import torch

from security import integrity
from security.robustness import Normalized, blur, fgsm, pgd


def tiny_model():
    torch.manual_seed(0)
    return Normalized(torch.nn.Sequential(torch.nn.Flatten(), torch.nn.Linear(3 * 8 * 8, 3))).eval()


def test_attacks_stay_within_eps_and_valid_pixels():
    model = tiny_model()
    images = torch.rand(4, 3, 8, 8)
    labels = torch.tensor([0, 1, 2, 0])
    for adv in (fgsm(model, images, labels, 0.05), pgd(model, images, labels, 0.05, steps=3)):
        assert (adv - images).abs().max() <= 0.05 + 1e-6
        assert adv.min() >= 0 and adv.max() <= 1


def test_blur_keeps_shape():
    assert blur(torch.rand(2, 3, 16, 16)).shape == (2, 3, 16, 16)


def test_integrity_detects_changed_file(tmp_path):
    model_file = tmp_path / "model.pt"
    model_file.write_bytes(b"trusted model bytes")
    integrity.write_hash(model_file)
    assert integrity.verify(model_file)
    model_file.write_bytes(b"trusted model byteZ")
    assert not integrity.verify(model_file)
