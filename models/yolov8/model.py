"""
model.py — FracturePicker v8

骨干 (--backbone):
    dinov2  — DINOv2 ViT, patch_size=14 (保留兼容)
    dinov3  — DINOv3 ViT, patch_size=16 (保留兼容)
    yolov8  — YOLOv8 CSPDarknet, 从头训练，无预训练权重

解码器 (--decoder):
    yolov8 骨干: pup | mla  (4 尺度特征经 channel 投影后接入)
    dino   骨干: linear | pup | mla | dpt  (同 v7)

微调模式 (--finetune_method):
    unfrozen — 编码器全量训练
    frozen   — 编码器冻结
    lora     — 仅 dino 骨干支持

输入: [B, 3, H, W]  (H/W 须为 32 的倍数，推荐 256)
输出: [B, num_classes, H, W]
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


# ============================================================
# HuggingFace → Meta DINOv3 key 转换 (同 v7，保留兼容)
# ============================================================

def _convert_hf_to_meta_dinov3(hf_state: dict) -> dict:
    import re
    meta = {}
    qkv_buf = {}

    for hf_key, val in hf_state.items():
        if hf_key == "embeddings.cls_token":
            meta["cls_token"] = val
        elif hf_key == "embeddings.mask_token":
            meta["mask_token"] = val.reshape(1, -1)
        elif hf_key == "embeddings.register_tokens":
            meta["storage_tokens"] = val
        elif hf_key == "embeddings.patch_embeddings.weight":
            meta["patch_embed.proj.weight"] = val
        elif hf_key == "embeddings.patch_embeddings.bias":
            meta["patch_embed.proj.bias"] = val
        elif hf_key.startswith("layer."):
            m = re.match(r"layer\.(\d+)\.(.*)", hf_key)
            if m is None:
                continue
            n, sub = m.group(1), m.group(2)
            idx = int(n)
            if sub.startswith("attention."):
                attn_sub = sub[len("attention."):]
                if attn_sub.startswith("q_proj."):
                    suffix = attn_sub[len("q_proj."):]
                    qkv_buf.setdefault(idx, {}).setdefault("q_" + suffix, val)
                elif attn_sub.startswith("k_proj."):
                    suffix = attn_sub[len("k_proj."):]
                    qkv_buf.setdefault(idx, {}).setdefault("k_" + suffix, val)
                elif attn_sub.startswith("v_proj."):
                    suffix = attn_sub[len("v_proj."):]
                    qkv_buf.setdefault(idx, {}).setdefault("v_" + suffix, val)
                elif attn_sub.startswith("o_proj."):
                    suffix = attn_sub[len("o_proj."):]
                    meta[f"blocks.{n}.attn.proj.{suffix}"] = val
            elif sub.startswith("mlp."):
                mlp_sub = sub[len("mlp."):]
                if mlp_sub.startswith("up_proj."):
                    suffix = mlp_sub[len("up_proj."):]
                    meta[f"blocks.{n}.mlp.fc1.{suffix}"] = val
                elif mlp_sub.startswith("down_proj."):
                    suffix = mlp_sub[len("down_proj."):]
                    meta[f"blocks.{n}.mlp.fc2.{suffix}"] = val
            elif sub == "norm1.weight":
                meta[f"blocks.{n}.norm1.weight"] = val
            elif sub == "norm1.bias":
                meta[f"blocks.{n}.norm1.bias"] = val
            elif sub == "norm2.weight":
                meta[f"blocks.{n}.norm2.weight"] = val
            elif sub == "norm2.bias":
                meta[f"blocks.{n}.norm2.bias"] = val
            elif sub == "layer_scale1.lambda1":
                meta[f"blocks.{n}.ls1.gamma"] = val
            elif sub == "layer_scale2.lambda1":
                meta[f"blocks.{n}.ls2.gamma"] = val
        elif hf_key == "norm.weight":
            meta["norm.weight"] = val
        elif hf_key == "norm.bias":
            meta["norm.bias"] = val

    for idx, qkv in qkv_buf.items():
        n = str(idx)
        if "q_weight" in qkv and "k_weight" in qkv and "v_weight" in qkv:
            meta[f"blocks.{n}.attn.qkv.weight"] = torch.cat(
                [qkv["q_weight"], qkv["k_weight"], qkv["v_weight"]], dim=0)
        q_bias = qkv.get("q_bias")
        k_bias = qkv.get("k_bias")
        v_bias = qkv.get("v_bias")
        if q_bias is not None and v_bias is not None:
            if k_bias is None:
                k_bias = torch.zeros_like(q_bias)
            meta[f"blocks.{n}.attn.qkv.bias"] = torch.cat(
                [q_bias, k_bias, v_bias], dim=0)

    return meta


# ============================================================
# 共用: 设置可训练参数
# ============================================================

def _apply_finetune(encoder: nn.Module, finetune_method: str):
    if finetune_method == "frozen":
        for p in encoder.parameters():
            p.requires_grad = False
    elif finetune_method == "unfrozen":
        for p in encoder.parameters():
            p.requires_grad = True
    elif finetune_method == "lora":
        import loralib as lora
        lora.mark_only_lora_as_trainable(encoder)


# ============================================================
# DINOv2 编码器工厂 (同 v7)
# ============================================================

_DINOV2_BASE_URL = "https://dl.fbaipublicfiles.com/dinov2"
_DINOV2_VIT_EMB  = {"small": 384, "base": 768}


def _build_dinov2_encoder(vit_type, finetune_method, pretrained, pretrained_path=""):
    vit_kwargs = dict(in_chans=3, img_size=518, patch_size=14, init_values=1.0e-5,
                      ffn_layer="mlp", block_chunks=0, qkv_bias=True,
                      proj_bias=True, ffn_bias=True)
    if finetune_method == "lora":
        import loralib as lora  # noqa
        from dinov2_src.vision_transformer_lora import vit_small_lora as vs_lora
        from dinov2_src.vision_transformer_lora import vit_base_lora  as vb_lora
        _builders = {"small": vs_lora, "base": vb_lora}
        strict = False
    else:
        from dinov2_src.vision_transformer import vit_small, vit_base
        _builders = {"small": vit_small, "base": vit_base}
        strict = True
    encoder = _builders[vit_type](**vit_kwargs)
    emb = _DINOV2_VIT_EMB[vit_type]
    if pretrained:
        if pretrained_path:
            state = (torch.load(pretrained_path, map_location="cpu")
                     if not pretrained_path.endswith(".safetensors")
                     else __import__("safetensors.torch", fromlist=["load_file"]).load_file(pretrained_path, device="cpu"))
        else:
            name = f"dinov2_vit{vit_type[0]}14"
            url  = f"{_DINOV2_BASE_URL}/{name}/{name}_pretrain.pth"
            state = torch.hub.load_state_dict_from_url(url, map_location="cpu")
        encoder.load_state_dict(state, strict=strict)
    _apply_finetune(encoder, finetune_method)
    return encoder, emb


# ============================================================
# DINOv3 编码器工厂 (同 v7)
# ============================================================

_DINOV3_BASE_URL = "https://dinov3.llamameta.net/dinov3"
_DINOV3_VIT_EMB  = {"small": 384, "base": 768, "large": 1024}
_DINOV3_HASHES   = {"small": "08c60483", "base": "f21a9c8d", "large": "eadcf0ff"}


def _build_dinov3_encoder(vit_type, finetune_method, pretrained, pretrained_path="",
                          mask_k_bias=True):
    vit_kwargs = dict(in_chans=3, img_size=224, patch_size=16, pos_embed_rope_base=100.0,
                      pos_embed_rope_normalize_coords="separate", pos_embed_rope_rescale_coords=2.0,
                      pos_embed_rope_dtype="fp32", ffn_layer="mlp", qkv_bias=True,
                      proj_bias=True, ffn_bias=True, drop_path_rate=0.0,
                      layerscale_init=1.0e-5, norm_layer="layernormbf16",
                      n_storage_tokens=4, mask_k_bias=mask_k_bias)
    if finetune_method == "lora":
        vit_kwargs["mask_k_bias"] = False
        import loralib as lora  # noqa
        from dinov3_src.models.vision_transformer_lora import vit_small as vs_lora
        from dinov3_src.models.vision_transformer_lora import vit_base  as vb_lora
        from dinov3_src.models.vision_transformer_lora import vit_large as vl_lora
        _builders = {"small": vs_lora, "base": vb_lora, "large": vl_lora}
        strict = False
    else:
        from dinov3_src.models.vision_transformer import vit_small, vit_base, vit_large
        _builders = {"small": vit_small, "base": vit_base, "large": vit_large}
        strict = True
    encoder = _builders[vit_type](**vit_kwargs)
    emb = _DINOV3_VIT_EMB[vit_type]
    if pretrained:
        if pretrained_path:
            if pretrained_path.endswith(".safetensors"):
                from safetensors.torch import load_file
                state = load_file(pretrained_path, device="cpu")
            else:
                state = torch.load(pretrained_path, map_location="cpu")
            if any(k.startswith("embeddings.") or k.startswith("layer.") for k in state):
                state = _convert_hf_to_meta_dinov3(state)
                vit_kwargs["mask_k_bias"] = False
                encoder = _builders[vit_type](**vit_kwargs)
            encoder.load_state_dict(state, strict=False)
        else:
            h   = _DINOV3_HASHES[vit_type]
            url = f"{_DINOV3_BASE_URL}/dinov3_vit{vit_type[0]}16/dinov3_vit{vit_type[0]}16_pretrain_lvd1689m-{h}.pth"
            state = torch.hub.load_state_dict_from_url(url, map_location="cpu")
            encoder.load_state_dict(state, strict=strict)
    _apply_finetune(encoder, finetune_method)
    actual_mask_k_bias = vit_kwargs["mask_k_bias"]
    return encoder, emb, actual_mask_k_bias


# ============================================================
# YOLOv8 CSPDarknet 骨干
# ============================================================

class _YOLOv8Backbone(nn.Module):
    """
    从 ultralytics 提取 YOLOv8 CSPDarknet 骨干 (layers 0-9)，
    输出 4 个尺度的 feature maps: P2/P3/P4/P5。
    从头训练，不加载预训练权重。
    """
    _SAVE_INDICES = {2, 4, 6, 9}   # P2, P3, P4, P5 对应的 backbone layer 索引

    def __init__(self, size: str = "s"):
        super().__init__()
        from ultralytics import YOLO
        # 使用 .yaml 配置构建骨干，随机初始化（不下载权重）
        yolo = YOLO(f"yolov8{size}.yaml")
        # 取前 10 层（backbone 部分，layers 0-9）
        self.layers = nn.ModuleList(list(yolo.model.model)[:10])
        # 通过 dummy forward 自动推断每个尺度的输出 channel 数
        self.out_channels = self._probe_channels()

    def _probe_channels(self):
        with torch.no_grad():
            dummy = torch.zeros(1, 3, 256, 256)
            feats = self._run(dummy)
        return [f.shape[1] for f in feats]

    def _run(self, x: torch.Tensor):
        feats = []
        for i, layer in enumerate(self.layers):
            x = layer(x)
            if i in self._SAVE_INDICES:
                feats.append(x)
        return feats   # [P2, P3, P4, P5]

    def forward(self, x: torch.Tensor):
        return self._run(x)


def _build_yolov8_encoder(size: str, finetune_method: str):
    encoder = _YOLOv8Backbone(size)
    _apply_finetune(encoder, finetune_method)
    return encoder


# ============================================================
# Channel 投影层: 将多尺度异构 channel 统一为 emb 维度
# ============================================================

class _ChannelProjection(nn.Module):
    """4 个独立 1×1 Conv，将 YOLOv8 各尺度 channel 投影到统一维度 emb。"""
    def __init__(self, in_channels_list, emb: int):
        super().__init__()
        self.projs = nn.ModuleList([
            nn.Sequential(
                nn.Conv2d(c, emb, kernel_size=1, bias=False),
                nn.BatchNorm2d(emb),
                nn.ReLU(inplace=True),
            )
            for c in in_channels_list
        ])

    def forward(self, feats):
        return [proj(f) for proj, f in zip(self.projs, feats)]


# ============================================================
# 解码器: Linear / PUP / MLA / DPT (同 v7)
# ============================================================

class _LinearDecoder(nn.Module):
    def __init__(self, emb, num_classes):
        super().__init__()
        self.head = nn.Conv2d(emb, num_classes, kernel_size=1)

    def forward(self, feat_last, size):
        return F.interpolate(self.head(feat_last), size=size,
                             mode="bilinear", align_corners=False)


class _PUPDecoder(nn.Module):
    def __init__(self, emb, num_classes):
        super().__init__()
        mid = emb // 4
        self.stages = nn.ModuleList()
        in_ch = emb
        for _ in range(4):
            self.stages.append(nn.Sequential(
                nn.Conv2d(in_ch, mid, 3, padding=1, bias=False),
                nn.BatchNorm2d(mid), nn.ReLU(inplace=True),
                nn.Conv2d(mid, mid, 3, padding=1, bias=False),
                nn.BatchNorm2d(mid), nn.ReLU(inplace=True),
            ))
            in_ch = mid
        self.head = nn.Conv2d(mid, num_classes, kernel_size=1)

    def forward(self, feat_last, size):
        H, W = size
        x = feat_last
        targets = [(max(1, H//8), max(1, W//8)), (max(1, H//4), max(1, W//4)),
                   (max(1, H//2), max(1, W//2)), (H, W)]
        for stage, tgt in zip(self.stages, targets):
            x = stage(x)
            x = F.interpolate(x, size=tgt, mode="bilinear", align_corners=False)
        return self.head(x)


class _MLADecoder(nn.Module):
    def __init__(self, emb, num_classes):
        super().__init__()
        mid = emb // 2
        qtr = emb // 4
        self.net_ins    = nn.ModuleList()
        self.net_intmds = nn.ModuleList()
        self.net_outs   = nn.ModuleList()
        for _ in range(4):
            self.net_ins.append(self._cb(emb, mid))
            self.net_intmds.append(self._cb(mid, mid))
            self.net_outs.append(nn.Sequential(
                self._cb(mid, mid), self._cb(mid, qtr),
                nn.Upsample(scale_factor=4, mode="bilinear", align_corners=False),
                self._cb(qtr, qtr),
            ))
        self.output_conv = nn.Conv2d(qtr * 4, num_classes, kernel_size=1)

    @staticmethod
    def _cb(in_ch, out_ch):
        return nn.Sequential(
            nn.Conv2d(in_ch, out_ch, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch), nn.ReLU(inplace=True),
            nn.Conv2d(out_ch, out_ch, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch), nn.ReLU(inplace=True),
        )

    def forward(self, feats_4, size):
        intmd = [None] * 4
        # top-down 融合：较深特征 upsample 到较浅特征的空间尺寸后再相加
        # 兼容 DINO（各尺度相同空间大小）和 YOLOv8（各尺度不同空间大小）
        intmd[3] = self.net_ins[3](feats_4[3])
        out12    = self.net_outs[3](self.net_intmds[3](intmd[3]))
        intmd[2] = self.net_intmds[2](
            self.net_ins[2](feats_4[2]) +
            F.interpolate(intmd[3], size=feats_4[2].shape[-2:],
                          mode="bilinear", align_corners=False))
        out9     = self.net_outs[2](intmd[2])
        intmd[1] = self.net_intmds[1](
            self.net_ins[1](feats_4[1]) +
            F.interpolate(intmd[2], size=feats_4[1].shape[-2:],
                          mode="bilinear", align_corners=False))
        out6     = self.net_outs[1](intmd[1])
        intmd[0] = self.net_intmds[0](
            self.net_ins[0](feats_4[0]) +
            F.interpolate(intmd[1], size=feats_4[0].shape[-2:],
                          mode="bilinear", align_corners=False))
        out3     = self.net_outs[0](intmd[0])
        # 各 branch 输出经 net_outs 中的 scale_factor=4 后空间尺寸各不相同，
        # 统一 upsample 到最大（out3）后再 concat
        target_size = out3.shape[-2:]
        fused = torch.cat([
            F.interpolate(out12, size=target_size, mode="bilinear", align_corners=False),
            F.interpolate(out9,  size=target_size, mode="bilinear", align_corners=False),
            F.interpolate(out6,  size=target_size, mode="bilinear", align_corners=False),
            out3,
        ], dim=1)
        return F.interpolate(self.output_conv(fused), size=size,
                             mode="bilinear", align_corners=False)


class _DPTDecoder(nn.Module):
    def __init__(self, emb, num_classes, features=256):
        super().__init__()
        from dinov2_src.dpt import _make_scratch, _make_fusion_block
        self.scratch = _make_scratch([emb, emb, emb, emb], out_shape=features)
        for i in range(1, 5):
            setattr(self.scratch, f"refinenet{i}", _make_fusion_block(features, use_bn=True))
        self.single_conv = nn.Conv2d(features, features // 2, 3, 1, 1)
        self.output_conv = nn.Sequential(
            nn.Conv2d(features // 2, 32, 3, 1, 1), nn.ReLU(True),
            nn.Conv2d(32, num_classes, 1),
        )

    def forward(self, feats_4, size):
        l1, l2, l3, l4 = feats_4
        l1_rn = self.scratch.layer1_rn(l1)
        l2_rn = self.scratch.layer2_rn(l2)
        l3_rn = self.scratch.layer3_rn(l3)
        l4_rn = self.scratch.layer4_rn(l4)
        H, W  = size
        path4 = self.scratch.refinenet4((H // 16, W // 16), l4_rn)
        path3 = self.scratch.refinenet3((H // 8,  W // 8),  path4, l3_rn)
        path2 = self.scratch.refinenet2((H // 4,  W // 4),  path3, l2_rn)
        path1 = self.scratch.refinenet1((H // 2,  W // 2),  path2, l1_rn)
        out = F.interpolate(self.single_conv(path1), size=size,
                            mode="bilinear", align_corners=False)
        return self.output_conv(out)


# ============================================================
# 统一模型入口
# ============================================================

class DINOSegModel(nn.Module):
    """
    支持 DINOv2 / DINOv3 / YOLOv8 骨干的统一分割模型。

    backbone='yolov8' 时:
        - 骨干为 CSPDarknet，从头训练，忽略 pretrained/pretrained_path/vit_type
        - 解码器支持 pup | mla (推荐 mla)
        - finetune_method 支持 unfrozen | frozen (lora 不适用)
        - 各尺度 channel 经 _ChannelProjection 投影后送入解码器
    """

    _MULTILAYER = {"mla", "dpt"}

    def __init__(
        self,
        backbone: str = "yolov8",
        num_classes: int = 4,
        vit_type: str = "small",
        decoder_type: str = "mla",
        finetune_method: str = "unfrozen",
        pretrained: bool = False,
        pretrained_path: str = "",
        dinov3_mask_k_bias: bool = True,
        yolov8_size: str = "s",
    ):
        super().__init__()

        self.backbone        = backbone
        self.decoder_type    = decoder_type
        self._use_multilayer = decoder_type in self._MULTILAYER

        # ---- 编码器 ----
        if backbone == "dinov2":
            self.encoder, self.emb = _build_dinov2_encoder(
                vit_type, finetune_method, pretrained, pretrained_path)
            self.patch_size       = 14
            self.n_storage_tokens = 0
            self.dinov3_mask_k_bias = True
            self.proj = None

        elif backbone == "dinov3":
            self.encoder, self.emb, self.dinov3_mask_k_bias = _build_dinov3_encoder(
                vit_type, finetune_method, pretrained, pretrained_path,
                mask_k_bias=dinov3_mask_k_bias)
            self.patch_size       = 16
            self.n_storage_tokens = 4
            self.proj = None

        elif backbone == "yolov8":
            if finetune_method == "lora":
                raise ValueError("YOLOv8 骨干不支持 lora 微调模式，请使用 unfrozen 或 frozen")
            self.encoder = _build_yolov8_encoder(yolov8_size, finetune_method)
            # emb = P5 channel 数（最深层），作为统一特征维度
            self.emb = self.encoder.out_channels[-1]
            self.dinov3_mask_k_bias = False
            self.patch_size = 32   # YOLOv8 最大下采样步长
            self.n_storage_tokens = 0
            # channel 投影：将 [P2, P3, P4, P5] 各自 channel 统一到 emb
            self.proj = _ChannelProjection(self.encoder.out_channels, self.emb)
            print(f"[YOLOv8-{yolov8_size}] 骨干 channel: {self.encoder.out_channels} → emb={self.emb}")

        else:
            raise ValueError(f"backbone 须为 dinov2/dinov3/yolov8，收到: {backbone}")

        # ---- 解码器 ----
        if decoder_type == "linear":
            self.decoder = _LinearDecoder(self.emb, num_classes)
        elif decoder_type == "pup":
            self.decoder = _PUPDecoder(self.emb, num_classes)
        elif decoder_type == "mla":
            self.decoder = _MLADecoder(self.emb, num_classes)
        elif decoder_type == "dpt":
            self.decoder = _DPTDecoder(self.emb, num_classes)
        else:
            raise ValueError(f"decoder_type 须为 linear/pup/mla/dpt，收到: {decoder_type}")

    # ----------------------------------------------------------
    def _extract_features(self, x):
        B, _, H, W = x.shape

        if self.backbone == "yolov8":
            # backbone 输出 4 尺度 feature maps，经 channel 投影后返回
            feats = self.encoder(x)        # list[4] of [B, C_i, H_i, W_i]
            feats = self.proj(feats)       # list[4] of [B, emb, H_i, W_i]
            if self._use_multilayer:
                return feats               # mla/dpt 使用
            else:
                return feats[-1]           # linear/pup 使用最深层

        # --- dino 分支 (同 v7) ---
        Hp = H // self.patch_size
        Wp = W // self.patch_size

        if self.backbone == "dinov2":
            feat_out, x_middle = self.encoder.forward_features(x)
            if not self._use_multilayer:
                tokens = feat_out["x_norm_patchtokens"]
                return (tokens.view(B, Hp, Wp, self.emb)
                        .permute(0, 3, 1, 2).contiguous())
            else:
                return [
                    x_middle[k].view(B, Hp, Wp, self.emb)
                    .permute(0, 3, 1, 2).contiguous()
                    for k in sorted(x_middle.keys(), key=lambda s: int(s))
                ]
        else:  # dinov3
            if not self._use_multilayer:
                return self.encoder.get_intermediate_layers(x, n=1, reshape=True)[0]
            else:
                return list(self.encoder.get_intermediate_layers(
                    x, n=[2, 5, 8, 11], reshape=True))

    # ----------------------------------------------------------
    def forward(self, x):
        size  = (x.shape[-2], x.shape[-1])
        feats = self._extract_features(x)
        return self.decoder(feats, size)


# 向后兼容别名
DINOv2SegModel = DINOSegModel
