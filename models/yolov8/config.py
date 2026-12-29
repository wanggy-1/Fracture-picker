from dataclasses import dataclass
from typing import Tuple


@dataclass
class ModelConfig:
    num_classes: int = 4                  # 含背景
    backbone: str = "yolov8"             # "dinov2" | "dinov3" | "yolov8"
    vit_type: str = "small"               # dinov2/dinov3 专用
    decoder_type: str = "mla"             # "pup" | "mla"  (yolov8 不支持 linear/dpt)
    finetune_method: str = "unfrozen"     # "unfrozen" | "frozen"  (yolov8 不支持 lora)
    pretrained_path: str = None
    pretrained: bool = False              # yolov8 从头训练，默认 False
    dinov3_mask_k_bias: bool = False      # dinov3 专用
    yolov8_size: str = "s"               # "n" | "s" | "m" | "l" | "x"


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
