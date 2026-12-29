import torch
import torch.nn.functional as F
import random

def rand_roll(x: torch.Tensor, max_shift: int = 32):
    # x: [B,C,H,W]; roll along W (theta)
    if max_shift <= 0:
        return x
    shift = random.randint(-max_shift, max_shift)
    return torch.roll(x, shifts=shift, dims=-1)

def rand_hflip(x: torch.Tensor, p: float = 0.5):
    if random.random() < p:
        return torch.flip(x, dims=[-1])
    return x

def rand_vflip(x: torch.Tensor, p: float = 0.5):
    if random.random() < p:
        return torch.flip(x, dims=[-2])
    return x

def add_noise(x: torch.Tensor, sigma: float = 0.05, p: float = 0.5):
    if random.random() < p:
        return x + sigma * torch.randn_like(x)
    return x

def intensity_jitter(x: torch.Tensor, scale: float = 0.15, bias: float = 0.05, p: float = 0.5):
    if random.random() < p:
        s = 1.0 + random.uniform(-scale, scale)
        b = random.uniform(-bias, bias)
        return x * s + b
    return x

def cutout(x: torch.Tensor, ratio: float = 0.25, p: float = 0.5):
    # x: [B,C,H,W]
    if random.random() >= p:
        return x
    B, C, H, W = x.shape
    ch = int(H * ratio)
    cw = int(W * ratio)
    y0 = random.randint(0, max(0, H - ch))
    x0 = random.randint(0, max(0, W - cw))
    x = x.clone()
    x[:, :, y0:y0+ch, x0:x0+cw] = 0.0
    return x

def weak_aug(x: torch.Tensor):
    x = rand_roll(x, max_shift=32)
    x = rand_hflip(x, p=0.3)
    x = intensity_jitter(x, p=0.3)
    return x

def strong_aug(x: torch.Tensor):
    x = rand_roll(x, max_shift=64)
    x = rand_hflip(x, p=0.5)
    x = rand_vflip(x, p=0.2)
    x = intensity_jitter(x, p=0.7)
    x = add_noise(x, sigma=0.08, p=0.7)
    x = cutout(x, ratio=0.25, p=0.5)
    return x
