from dataclasses import dataclass
from typing import Tuple

@dataclass
class ModelConfig:
    in_ch: int = 1
    num_classes: int = 4  # 0..3
    backbone: str = "unet"
    base_ch: int = 32
    dropout: float = 0.0

@dataclass
class TrainConfig:
    device: str = "cuda"
    seed: int = 42
    epochs: int = 200
    batch: int = 8
    num_workers: int = 4

    lr: float = 3e-4
    weight_decay: float = 1e-4
    amp: bool = True
    

@dataclass
class DataConfig:
    sample_shape: Tuple[int, int] = (256, 256)
