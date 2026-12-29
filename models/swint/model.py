"""
model.py — FracturePicker v9

骨干 (--backbone):
    dinov2  — DINOv2 ViT, patch_size=14 (保留兼容)
    dinov3  — DINOv3 ViT, patch_size=16 (保留兼容)
    swint   — Swin Transformer (tiny/small/base)，从头训练，无预训练权重

解码器:
    swint  骨干: 固定使用 UperNet (FPN + PPM)
    dino   骨干: linear | pup | mla | dpt (同 v7)

微调模式 (--finetune_method):
    unfrozen / frozen / lora  (swint 支持全部三种)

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
                    qkv_buf.setdefault(idx, {}).setdefault("q_" + attn_sub[len("q_proj."):], val)
                elif attn_sub.startswith("k_proj."):
                    qkv_buf.setdefault(idx, {}).setdefault("k_" + attn_sub[len("k_proj."):], val)
                elif attn_sub.startswith("v_proj."):
                    qkv_buf.setdefault(idx, {}).setdefault("v_" + attn_sub[len("v_proj."):], val)
                elif attn_sub.startswith("o_proj."):
                    meta[f"blocks.{n}.attn.proj.{attn_sub[len('o_proj.'):]}"] = val
            elif sub.startswith("mlp."):
                mlp_sub = sub[len("mlp."):]
                if mlp_sub.startswith("up_proj."):
                    meta[f"blocks.{n}.mlp.fc1.{mlp_sub[len('up_proj.'):]}"] = val
                elif mlp_sub.startswith("down_proj."):
                    meta[f"blocks.{n}.mlp.fc2.{mlp_sub[len('down_proj.'):]}"] = val
            elif sub in ("norm1.weight", "norm1.bias", "norm2.weight", "norm2.bias"):
                meta[f"blocks.{n}.{sub}"] = val
            elif sub == "layer_scale1.lambda1":
                meta[f"blocks.{n}.ls1.gamma"] = val
            elif sub == "layer_scale2.lambda1":
                meta[f"blocks.{n}.ls2.gamma"] = val
        elif hf_key in ("norm.weight", "norm.bias"):
            meta[hf_key] = val
    for idx, qkv in qkv_buf.items():
        n = str(idx)
        if all(f"q_{s}" in qkv and f"k_{s}" in qkv and f"v_{s}" in qkv
               for s in ("weight",)):
            meta[f"blocks.{n}.attn.qkv.weight"] = torch.cat(
                [qkv["q_weight"], qkv["k_weight"], qkv["v_weight"]], dim=0)
        q_bias, k_bias, v_bias = qkv.get("q_bias"), qkv.get("k_bias"), qkv.get("v_bias")
        if q_bias is not None and v_bias is not None:
            meta[f"blocks.{n}.attn.qkv.bias"] = torch.cat(
                [q_bias, k_bias or torch.zeros_like(q_bias), v_bias], dim=0)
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
        from dinov2_src.vision_transformer_lora import vit_small_lora, vit_base_lora
        _builders = {"small": vit_small_lora, "base": vit_base_lora}
        strict = False
    else:
        from dinov2_src.vision_transformer import vit_small, vit_base
        _builders = {"small": vit_small, "base": vit_base}
        strict = True
    encoder = _builders[vit_type](**vit_kwargs)
    emb = _DINOV2_VIT_EMB[vit_type]
    if pretrained:
        if pretrained_path:
            state = torch.load(pretrained_path, map_location="cpu")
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
        from dinov3_src.models.vision_transformer_lora import vit_small, vit_base, vit_large
        _builders = {"small": vit_small, "base": vit_base, "large": vit_large}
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
    return encoder, emb, vit_kwargs["mask_k_bias"]


# ============================================================
# Swin Transformer 骨干
# ============================================================

class _SwinTBackbone(nn.Module):
    """
    使用 timm 构建 Swin Transformer 骨干，从头训练（pretrained=False）。
    输出 4 个尺度的 feature maps: [stride4, stride8, stride16, stride32]。
    """
    _TIMM_CFG = {
        "tiny":  "swin_tiny_patch4_window7_224",
        "small": "swin_small_patch4_window7_224",
        "base":  "swin_base_patch4_window7_224",
    }
    # Swin 各规格各阶段 channel 数 (C, 2C, 4C, 8C)
    _CHANNELS = {
        "tiny":  [96,  192, 384,  768],
        "small": [96,  192, 384,  768],
        "base":  [128, 256, 512, 1024],
    }

    def __init__(self, size: str = "tiny"):
        super().__init__()
        import timm
        cfg = self._TIMM_CFG.get(size, self._TIMM_CFG["tiny"])
        self.encoder = timm.create_model(
            cfg,
            pretrained=False,
            features_only=True,
            out_indices=(0, 1, 2, 3),
        )
        self.out_channels = self._CHANNELS.get(size, self._CHANNELS["tiny"])
        print(f"[SwinT-{size}] 骨干 channel: {self.out_channels}")

    def forward(self, x: torch.Tensor):
        # Swin-T 设计输入尺寸为 224×224，统一 resize 后送入骨干。
        # UperNet 解码器的最终输出会由 F.interpolate 上采样回原始分辨率。
        x = F.interpolate(x, size=(224, 224), mode="bilinear", align_corners=False)
        feats = self.encoder(x)
        result = []
        for i, f in enumerate(feats):
            # timm Swin 输出 NHWC 格式 [B, H', W', C]，转为 NCHW
            if f.ndim == 4 and f.shape[1] != self.out_channels[i]:
                f = f.permute(0, 3, 1, 2).contiguous()
            result.append(f)
        return result   # list[4] of [B, C_i, H_i, W_i]


def _build_swint_encoder(size: str, finetune_method: str):
    encoder = _SwinTBackbone(size)
    _apply_finetune(encoder, finetune_method)
    return encoder


# ============================================================
# UperNet 解码器 (Swin-T 原生解码器)
# ============================================================

class _PPM(nn.Module):
    """Pyramid Pooling Module，用于捕捉全局上下文。"""
    def __init__(self, in_ch: int, pool_sizes=(1, 2, 3, 6)):
        super().__init__()
        mid = in_ch // len(pool_sizes)
        self.pools = nn.ModuleList([
            nn.Sequential(
                nn.AdaptiveAvgPool2d(s),
                nn.Conv2d(in_ch, mid, 1, bias=False),
                nn.BatchNorm2d(mid),
                nn.ReLU(inplace=True),
            )
            for s in pool_sizes
        ])
        self.bottleneck = nn.Sequential(
            nn.Conv2d(in_ch + mid * len(pool_sizes), in_ch, 3, padding=1, bias=False),
            nn.BatchNorm2d(in_ch),
            nn.ReLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h, w = x.shape[-2:]
        parts = [x] + [
            F.interpolate(p(x), size=(h, w), mode="bilinear", align_corners=False)
            for p in self.pools
        ]
        return self.bottleneck(torch.cat(parts, dim=1))


class _UperNetDecoder(nn.Module):
    """
    简化版 UperNet：FPN + PPM，Swin Transformer 论文原配解码器。

    参数
    ----
    in_channels_list : list[int]  各阶段 backbone 输出 channel，浅→深
    num_classes      : int
    fpn_ch           : int  FPN 统一特征维度，默认 256
    """
    def __init__(self, in_channels_list, num_classes: int, fpn_ch: int = 256):
        super().__init__()

        # PPM 作用于最深层特征
        self.ppm = _PPM(in_channels_list[-1])

        # FPN lateral 1×1 投影（浅→深，最深层接 PPM 输出，channel 不变）
        self.laterals = nn.ModuleList([
            nn.Sequential(
                nn.Conv2d(c, fpn_ch, 1, bias=False),
                nn.BatchNorm2d(fpn_ch),
                nn.ReLU(inplace=True),
            )
            for c in in_channels_list
        ])

        # FPN output 3×3 conv
        self.fpn_convs = nn.ModuleList([
            nn.Sequential(
                nn.Conv2d(fpn_ch, fpn_ch, 3, padding=1, bias=False),
                nn.BatchNorm2d(fpn_ch),
                nn.ReLU(inplace=True),
            )
            for _ in in_channels_list
        ])

        # 最终分类头：拼接所有 FPN 层 → predict
        n = len(in_channels_list)
        self.head = nn.Sequential(
            nn.Conv2d(fpn_ch * n, fpn_ch, 3, padding=1, bias=False),
            nn.BatchNorm2d(fpn_ch),
            nn.ReLU(inplace=True),
            nn.Dropout2d(0.1),
            nn.Conv2d(fpn_ch, num_classes, 1),
        )

    def forward(self, feats, size):
        """
        feats : list[4] of [B, C_i, H_i, W_i], 浅→深
        size  : (H, W) 输出分辨率
        """
        # 对最深层应用 PPM（channel 不变）
        deep = self.ppm(feats[-1])
        feat_with_ppm = list(feats[:-1]) + [deep]

        # Lateral 投影
        laterals = [lat(f) for lat, f in zip(self.laterals, feat_with_ppm)]

        # Top-down FPN 融合
        for i in range(len(laterals) - 2, -1, -1):
            laterals[i] = laterals[i] + F.interpolate(
                laterals[i + 1], size=laterals[i].shape[-2:],
                mode="bilinear", align_corners=False,
            )

        # FPN output conv + 上采样到 P2（最浅层）空间尺寸
        p2_size = feats[0].shape[-2:]
        fpn_outs = [
            F.interpolate(
                self.fpn_convs[i](laterals[i]),
                size=p2_size, mode="bilinear", align_corners=False,
            )
            for i in range(len(laterals))
        ]

        out = self.head(torch.cat(fpn_outs, dim=1))
        return F.interpolate(out, size=size, mode="bilinear", align_corners=False)


# ============================================================
# DINO 解码器 (同 v7，保留兼容)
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
        for stage, tgt in zip(self.stages,
                              [(max(1, H//8), max(1, W//8)),
                               (max(1, H//4), max(1, W//4)),
                               (max(1, H//2), max(1, W//2)),
                               (H, W)]):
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
        intmd[3] = self.net_ins[3](feats_4[3])
        out12    = self.net_outs[3](self.net_intmds[3](intmd[3]))
        intmd[2] = self.net_intmds[2](self.net_ins[2](feats_4[2]) + intmd[3])
        out9     = self.net_outs[2](intmd[2])
        intmd[1] = self.net_intmds[1](self.net_ins[1](feats_4[1]) + intmd[2])
        out6     = self.net_outs[1](intmd[1])
        intmd[0] = self.net_intmds[0](self.net_ins[0](feats_4[0]) + intmd[1])
        out3     = self.net_outs[0](intmd[0])
        return F.interpolate(self.output_conv(
            torch.cat([out12, out9, out6, out3], dim=1)),
            size=size, mode="bilinear", align_corners=False)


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
        l1_rn, l2_rn = self.scratch.layer1_rn(l1), self.scratch.layer2_rn(l2)
        l3_rn, l4_rn = self.scratch.layer3_rn(l3), self.scratch.layer4_rn(l4)
        H, W  = size
        path4 = self.scratch.refinenet4((H//16, W//16), l4_rn)
        path3 = self.scratch.refinenet3((H//8,  W//8),  path4, l3_rn)
        path2 = self.scratch.refinenet2((H//4,  W//4),  path3, l2_rn)
        path1 = self.scratch.refinenet1((H//2,  W//2),  path2, l1_rn)
        out = F.interpolate(self.single_conv(path1), size=size,
                            mode="bilinear", align_corners=False)
        return self.output_conv(out)


# ============================================================
# 统一模型入口
# ============================================================

class DINOSegModel(nn.Module):
    """
    支持 DINOv2 / DINOv3 / Swin-T 骨干的统一分割模型。

    backbone='swint' 时:
        - 骨干为 Swin Transformer，从头训练，忽略 pretrained/pretrained_path/vit_type
        - 解码器固定为 UperNet（decoder_type 参数忽略）
        - finetune_method 支持 unfrozen | frozen | lora
    """

    _MULTILAYER = {"mla", "dpt"}

    def __init__(
        self,
        backbone: str = "swint",
        num_classes: int = 4,
        vit_type: str = "small",
        decoder_type: str = "upernet",
        finetune_method: str = "unfrozen",
        pretrained: bool = False,
        pretrained_path: str = "",
        dinov3_mask_k_bias: bool = True,
        swint_size: str = "tiny",
        sample_shape: tuple = (256, 256),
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

        elif backbone == "dinov3":
            self.encoder, self.emb, self.dinov3_mask_k_bias = _build_dinov3_encoder(
                vit_type, finetune_method, pretrained, pretrained_path,
                mask_k_bias=dinov3_mask_k_bias)
            self.patch_size       = 16
            self.n_storage_tokens = 4

        elif backbone == "swint":
            self.encoder = _build_swint_encoder(swint_size, finetune_method)
            self.emb = self.encoder.out_channels[-1]   # 最深层 channel 仅供参考
            self.dinov3_mask_k_bias = False
            self.patch_size = 32
            self.n_storage_tokens = 0

        else:
            raise ValueError(f"backbone 须为 dinov2/dinov3/swint，收到: {backbone}")

        # ---- 解码器 ----
        if backbone == "swint":
            # Swin-T 固定使用 UperNet
            self.decoder = _UperNetDecoder(
                in_channels_list=self.encoder.out_channels,
                num_classes=num_classes,
                fpn_ch=256,
            )
            self.decoder_type = "upernet"
            self._use_multilayer = False  # swint forward 路径单独处理

        elif decoder_type == "linear":
            self.decoder = _LinearDecoder(self.emb, num_classes)
        elif decoder_type == "pup":
            self.decoder = _PUPDecoder(self.emb, num_classes)
        elif decoder_type == "mla":
            self.decoder = _MLADecoder(self.emb, num_classes)
        elif decoder_type == "dpt":
            self.decoder = _DPTDecoder(self.emb, num_classes)
        else:
            raise ValueError(f"decoder_type 须为 upernet/linear/pup/mla/dpt，收到: {decoder_type}")

    # ----------------------------------------------------------
    def _extract_features(self, x):
        B, _, H, W = x.shape

        if self.backbone == "swint":
            # 直接返回 4 尺度 NCHW feature maps
            return self.encoder(x)   # list[4] of [B, C_i, H_i, W_i]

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
