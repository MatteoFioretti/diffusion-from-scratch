"""MNIST for the diffusion model (Card 4): load, scale to [-1, 1], pad 28x28 -> 32x32.

Uses torchvision's MNIST reader. The raw files live in <repo>/data/MNIST/raw
(data/ is gitignored, so on Colab/Kaggle download=True fetches them once).
"""
from pathlib import Path

import torch
import torch.nn.functional as F
from torchvision.datasets import MNIST

DATA_ROOT = Path(__file__).resolve().parents[2] / "data"   # <repo>/data, wherever the notebook runs from

    
def load_mnist(train=True, root=DATA_ROOT, download=True):
    """Whole MNIST split as tensors in memory, ready for q_sample.

    Pixels uint8 0..255 -> x / 127.5 - 1 in [-1, 1] (Ho et al. 2020 scale data to [-1, 1]).
    Padding comes AFTER scaling, with -1 (the background value): padding with 0 would draw
    a grey frame around every digit, and the model would learn to generate it.

    train: True -> 60 000 training images, False -> 10 000 test images
    returns: images (N, 1, 32, 32) float32 in [-1, 1], labels (N,) int64 in 0..9
    """
    ds = MNIST(root=str(root), train=train, download=download)
    x = ds.data.float() / 127.5 - 1.0                    # (N, 28, 28) in [-1, 1]
    x = x.unsqueeze(1)                                   # (N, 1, 28, 28): channel dimension
    x = F.pad(x, (2, 2, 2, 2), value=-1.0)               # (N, 1, 32, 32): 2 pixels each side
    labels = ds.targets.long()                           # (N,) int64
    return x, labels