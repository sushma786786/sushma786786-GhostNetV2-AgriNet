import torch
from src.ghostnetv2_agrinet import build_model


def test_forward_pass():
    model = build_model(num_classes=10)
    x = torch.randn(2, 3, 224, 224)
    y = model(x)
    assert y.shape == (2, 10)
