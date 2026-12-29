from dataclasses import dataclass
from typing import Tuple


@dataclass
class ModelConfig:
    num_classes: int = 4                  # 含背景
    backbone: str = "dinov2"              # "dinov2" | "dinov3"
    vit_type: str = "small"               # "small" | "base"  (dinov3 额外支持 "large")
    decoder_type: str = "mla"             # "linear" | "pup" | "mla" | "dpt"
    finetune_method: str = "unfrozen"     # "unfrozen" | "frozen" | "lora"
    pretrained_path: str = None
    pretrained: bool = True
    dinov3_mask_k_bias: bool = False      # 训练时自动设置，eval时从checkpoint恢复


@dataclass
class TrainConfig:
    device: str = "cuda"
    seed: int = 42
    epochs: int = 200
    batch: int = 8
    num_workers: int = 4
    lr: float = 3e-4
    encoder_lr_scale: float = 0.1        # encoder lr = lr * encoder_lr_scale
    weight_decay: float = 1e-4
    amp: bool = True
    scnp_w: int = 0                      # 0 = disabled
    scnp_joint: bool = False


@dataclass
class DataConfig:
    sample_shape: Tuple[int, int] = (256, 256), 
    labeled_x: str = None, 
    labeled_y: str = None, 
    val_x: str = None, 
    val_y: str = None, 
    test_x: str = None, 
    test_y: str = None, 
    out_dir: str = None
