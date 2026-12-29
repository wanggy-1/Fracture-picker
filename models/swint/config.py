from dataclasses import dataclass
from typing import Tuple


@dataclass
class ModelConfig:
    num_classes: int = 4                  # 含背景
    backbone: str = "swint"              # "dinov2" | "dinov3" | "swint"
    vit_type: str = "small"               # dinov2/dinov3 专用
    decoder_type: str = "upernet"         # swint 骨干固定使用 "upernet"；dino 骨干: linear/pup/mla/dpt
    finetune_method: str = "unfrozen"     # "unfrozen" | "frozen" | "lora"
    pretrained_path: str = None
    pretrained: bool = False              # swint 从头训练，默认 False
    dinov3_mask_k_bias: bool = False      # dinov3 专用
    swint_size: str = "tiny"             # "tiny" | "small" | "base"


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
    scnp_w: int = 0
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
