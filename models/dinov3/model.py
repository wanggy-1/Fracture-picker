"""
model.py — FracturePicker v7

骨干 (--backbone):
    dinov2  — DINOv2 ViT, patch_size=14 (原v6方案)
    dinov3  — DINOv3 ViT, patch_size=16

解码器 (--decoder):
    linear  — 最后一层 patch tokens → 1×1 Conv → 插值
    pup     — 最后一层 patch tokens → SETR 渐进上采样 (4×Conv+Up)
    mla     — 3/6/9/12 层多尺度残差融合 (SETR_MLA)
    dpt     — 3/6/9/12 层 DPT FeatureFusionBlock 融合

微调模式 (--finetune_method):
    unfrozen — 编码器全量微调
    frozen   — 编码器全部冻结
    lora     — 仅训练 LoRA 权重 (需要 loralib)

输入: [B, 3, H, W]
    DINOv2: H/W 须为 14 的倍数 (推荐 252)
    DINOv3: H/W 须为 16 的倍数 (推荐 256)
输出: [B, num_classes, H, W]
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


# ============================================================
# HuggingFace Transformers → Meta 原始格式 key 转换
# ============================================================

def _convert_hf_to_meta_dinov3(hf_state: dict) -> dict:
    """
    将 HuggingFace Transformers 格式的 DINOv3 权重 key 名转换为
    Meta 原始代码 (dinov3_src) 的 key 名，并将 q/k/v 三个独立矩阵
    合并为单一 qkv 矩阵。
    """
    import re
    meta = {}

    # 收集每一层的 q/k/v，用于后续合并
    qkv_buf = {}   # {layer_idx: {"q": ..., "k": ..., "v": ...}}

    for hf_key, val in hf_state.items():

        # ---- 固定 token / embed ----
        if hf_key == "embeddings.cls_token":
            # HF: [1, 1, D] → Meta: [1, 1, D]，保持不变
            meta["cls_token"] = val
        elif hf_key == "embeddings.mask_token":
            # HF: [1, 1, D] → Meta: [1, D]
            meta["mask_token"] = val.reshape(1, -1)
        elif hf_key == "embeddings.register_tokens":
            # HF: [1, n_reg, D] → Meta: [1, n_reg, D]，保持不变
            meta["storage_tokens"] = val
        elif hf_key == "embeddings.patch_embeddings.weight":
            meta["patch_embed.proj.weight"] = val
        elif hf_key == "embeddings.patch_embeddings.bias":
            meta["patch_embed.proj.bias"] = val

        # ---- Transformer blocks ----
        elif hf_key.startswith("layer."):
            # 解析层号和子 key
            m = re.match(r"layer\.(\d+)\.(.*)", hf_key)
            if m is None:
                continue
            n, sub = m.group(1), m.group(2)
            idx = int(n)

            if sub.startswith("attention."):
                attn_sub = sub[len("attention."):]
                if attn_sub.startswith("q_proj."):
                    suffix = attn_sub[len("q_proj."):]   # "weight" or "bias"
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

        # ---- 最终 norm ----
        elif hf_key == "norm.weight":
            meta["norm.weight"] = val
        elif hf_key == "norm.bias":
            meta["norm.bias"] = val

    # ---- 合并 q/k/v → qkv ----
    for idx, qkv in qkv_buf.items():
        n = str(idx)
        # weight: [D, D] each → concat → [3D, D]
        if "q_weight" in qkv and "k_weight" in qkv and "v_weight" in qkv:
            meta[f"blocks.{n}.attn.qkv.weight"] = torch.cat(
                [qkv["q_weight"], qkv["k_weight"], qkv["v_weight"]], dim=0)
        # bias: [D] each → concat → [3D]  (k may have no bias)
        q_bias = qkv.get("q_bias")
        k_bias = qkv.get("k_bias")
        v_bias = qkv.get("v_bias")
        if q_bias is not None and v_bias is not None:
            if k_bias is None:
                # k_bias absent → use zeros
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
# DINOv2 编码器工厂
# ============================================================

_DINOV2_BASE_URL = "https://dl.fbaipublicfiles.com/dinov2"
_DINOV2_VIT_EMB  = {"small": 384, "base": 768}


def _build_dinov2_encoder(vit_type: str, finetune_method: str,
                          pretrained: bool, pretrained_path: str = ""):
    vit_kwargs = dict(
        in_chans=3,
        img_size=518,
        patch_size=14,
        init_values=1.0e-5,
        ffn_layer="mlp",
        block_chunks=0,
        qkv_bias=True,
        proj_bias=True,
        ffn_bias=True,
    )

    if finetune_method == "lora":
        try:
            import loralib as lora  # noqa: F401
            from dinov2_src.vision_transformer_lora import vit_small_lora as vs_lora
            from dinov2_src.vision_transformer_lora import vit_base_lora  as vb_lora
            _builders = {"small": vs_lora, "base": vb_lora}
            strict = False
        except ImportError as e:
            raise ImportError(
                "finetune_method='lora' 需要安装 loralib: pip install loralib"
            ) from e
    else:
        from dinov2_src.vision_transformer import vit_small, vit_base
        _builders = {"small": vit_small, "base": vit_base}
        strict = True

    if vit_type not in _builders:
        raise ValueError(f"DINOv2 vit_type 须为 'small' 或 'base'，收到: {vit_type}")

    encoder = _builders[vit_type](**vit_kwargs)
    emb = _DINOV2_VIT_EMB[vit_type]

    if pretrained:
        if pretrained_path:
            print(f"[DINOv2] 从本地加载权重: {pretrained_path}")
            if pretrained_path.endswith(".safetensors"):
                from safetensors.torch import load_file
                state = load_file(pretrained_path, device="cpu")
            else:
                state = torch.load(pretrained_path, map_location="cpu")
            msg = encoder.load_state_dict(state, strict=False)
        else:
            name = f"dinov2_vit{vit_type[0]}14"
            url  = f"{_DINOV2_BASE_URL}/{name}/{name}_pretrain.pth"
            print(f"[DINOv2] 下载预训练权重: {url}")
            state = torch.hub.load_state_dict_from_url(url, map_location="cpu")
            msg = encoder.load_state_dict(state, strict=strict)
        print(f"[DINOv2] 权重加载: {msg}")

    _apply_finetune(encoder, finetune_method)
    return encoder, emb


# ============================================================
# DINOv3 编码器工厂
# ============================================================

_DINOV3_BASE_URL = "https://dinov3.llamameta.net/dinov3"
_DINOV3_VIT_EMB  = {"small": 384, "base": 768, "large": 1024}
_DINOV3_HASHES   = {"small": "08c60483", "base": "f21a9c8d", "large": "eadcf0ff"}


def _build_dinov3_encoder(vit_type: str, finetune_method: str,
                          pretrained: bool, pretrained_path: str = "",
                          mask_k_bias: bool = True):
    if vit_type not in _DINOV3_VIT_EMB:
        raise ValueError(
            f"DINOv3 vit_type 须为 'small'/'base'/'large'，收到: {vit_type}")

    vit_kwargs = dict(
        in_chans=3,
        img_size=224,
        patch_size=16,
        pos_embed_rope_base=100.0,
        pos_embed_rope_normalize_coords="separate",
        pos_embed_rope_rescale_coords=2.0,
        pos_embed_rope_dtype="fp32",
        ffn_layer="mlp",
        qkv_bias=True,
        proj_bias=True,
        ffn_bias=True,
        drop_path_rate=0.0,
        layerscale_init=1.0e-5,
        norm_layer="layernormbf16",
        n_storage_tokens=4,
        mask_k_bias=mask_k_bias,
    )

    # lora 模式下 mask_k_bias 不支持 lora.Linear，强制关闭
    if finetune_method == "lora":
        vit_kwargs["mask_k_bias"] = False

    if finetune_method == "lora":
        try:
            import loralib as lora  # noqa: F401
            from dinov3_src.models.vision_transformer_lora import vit_small as vs_lora
            from dinov3_src.models.vision_transformer_lora import vit_base  as vb_lora
            from dinov3_src.models.vision_transformer_lora import vit_large as vl_lora
            _builders = {"small": vs_lora, "base": vb_lora, "large": vl_lora}
            strict = False
        except ImportError as e:
            raise ImportError(
                "finetune_method='lora' 需要安装 loralib: pip install loralib"
            ) from e
    else:
        from dinov3_src.models.vision_transformer import vit_small, vit_base, vit_large
        _builders = {"small": vit_small, "base": vit_base, "large": vit_large}
        strict = True

    encoder = _builders[vit_type](**vit_kwargs)
    emb = _DINOV3_VIT_EMB[vit_type]

    if pretrained:
        if pretrained_path:
            print(f"[DINOv3] 从本地加载权重: {pretrained_path}")
            if pretrained_path.endswith(".safetensors"):
                from safetensors.torch import load_file
                state = load_file(pretrained_path, device="cpu")
            else:
                state = torch.load(pretrained_path, map_location="cpu")

            # 检测是否为 HuggingFace Transformers 格式，若是则转换 key
            if any(k.startswith("embeddings.") or k.startswith("layer.") for k in state):
                print("[DINOv3] 检测到 HuggingFace 格式权重，转换 key 名称...")
                state = _convert_hf_to_meta_dinov3(state)
                # HuggingFace 格式的权重没有 K bias，mask_k_bias 必须关闭
                # 用 mask_k_bias=False 重建编码器，确保 qkv 层结构匹配
                vit_kwargs["mask_k_bias"] = False
                encoder = _builders[vit_type](**vit_kwargs)

            msg = encoder.load_state_dict(state, strict=False)
        else:
            h    = _DINOV3_HASHES[vit_type]
            arch = f"vit{vit_type[0]}"
            name = f"dinov3_{arch}16"
            url  = f"{_DINOV3_BASE_URL}/{name}/{name}_pretrain_lvd1689m-{h}.pth"
            print(f"[DINOv3] 下载预训练权重: {url}")
            state = torch.hub.load_state_dict_from_url(url, map_location="cpu")
            msg = encoder.load_state_dict(state, strict=strict)
        print(f"[DINOv3] 权重加载: {msg}")

    _apply_finetune(encoder, finetune_method)
    # 返回实际使用的 mask_k_bias 值，供 DINOSegModel 保存到 model_config
    actual_mask_k_bias = vit_kwargs["mask_k_bias"]
    return encoder, emb, actual_mask_k_bias


# ============================================================
# 解码器: Linear
# ============================================================

class _LinearDecoder(nn.Module):
    def __init__(self, emb: int, num_classes: int):
        super().__init__()
        self.head = nn.Conv2d(emb, num_classes, kernel_size=1)

    def forward(self, feat_last, size):
        out = self.head(feat_last)
        return F.interpolate(out, size=size, mode="bilinear", align_corners=False)


# ============================================================
# 解码器: SETR_PUP
# ============================================================

class _PUPDecoder(nn.Module):
    def __init__(self, emb: int, num_classes: int):
        super().__init__()
        mid = emb // 4
        self.stages = nn.ModuleList()
        in_ch = emb
        for _ in range(4):
            self.stages.append(nn.Sequential(
                nn.Conv2d(in_ch, mid, 3, padding=1, bias=False),
                nn.BatchNorm2d(mid),
                nn.ReLU(inplace=True),
                nn.Conv2d(mid, mid, 3, padding=1, bias=False),
                nn.BatchNorm2d(mid),
                nn.ReLU(inplace=True),
            ))
            in_ch = mid
        self.head = nn.Conv2d(mid, num_classes, kernel_size=1)

    def forward(self, feat_last, size):
        H, W = size
        x = feat_last
        targets = [
            (max(1, H // 8),  max(1, W // 8)),
            (max(1, H // 4),  max(1, W // 4)),
            (max(1, H // 2),  max(1, W // 2)),
            (H, W),
        ]
        for stage, tgt in zip(self.stages, targets):
            x = stage(x)
            x = F.interpolate(x, size=tgt, mode="bilinear", align_corners=False)
        return self.head(x)


# ============================================================
# 解码器: SETR_MLA
# ============================================================

class _MLADecoder(nn.Module):
    def __init__(self, emb: int, num_classes: int):
        super().__init__()
        mid = emb // 2
        qtr = emb // 4

        self.net_ins    = nn.ModuleList()
        self.net_intmds = nn.ModuleList()
        self.net_outs   = nn.ModuleList()
        for _ in range(4):
            self.net_ins.append(self._conv_block(emb, mid))
            self.net_intmds.append(self._conv_block(mid, mid))
            self.net_outs.append(nn.Sequential(
                self._conv_block(mid, mid),
                self._conv_block(mid, qtr),
                nn.Upsample(scale_factor=4, mode="bilinear", align_corners=False),
                self._conv_block(qtr, qtr),
            ))

        self.output_conv = nn.Conv2d(qtr * 4, num_classes, kernel_size=1)

    @staticmethod
    def _conv_block(in_ch, out_ch):
        return nn.Sequential(
            nn.Conv2d(in_ch, out_ch, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_ch, out_ch, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
        )

    def forward(self, feats_4, size):
        intmd = [None] * 4
        intmd[3] = self.net_ins[3](feats_4[3])
        out12    = self.net_outs[3](self.net_intmds[3](intmd[3]))
        x9_in    = self.net_ins[2](feats_4[2])
        intmd[2] = self.net_intmds[2](x9_in + intmd[3])
        out9     = self.net_outs[2](intmd[2])
        x6_in    = self.net_ins[1](feats_4[1])
        intmd[1] = self.net_intmds[1](x6_in + intmd[2])
        out6     = self.net_outs[1](intmd[1])
        x3_in    = self.net_ins[0](feats_4[0])
        intmd[0] = self.net_intmds[0](x3_in + intmd[1])
        out3     = self.net_outs[0](intmd[0])
        fused = torch.cat([out12, out9, out6, out3], dim=1)
        out   = self.output_conv(fused)
        return F.interpolate(out, size=size, mode="bilinear", align_corners=False)


# ============================================================
# 解码器: DPT
# ============================================================

class _DPTDecoder(nn.Module):
    def __init__(self, emb: int, num_classes: int, features: int = 256):
        super().__init__()
        from dinov2_src.dpt import _make_scratch, _make_fusion_block

        self.scratch = _make_scratch([emb, emb, emb, emb], out_shape=features)
        self.scratch.refinenet1 = _make_fusion_block(features, use_bn=True)
        self.scratch.refinenet2 = _make_fusion_block(features, use_bn=True)
        self.scratch.refinenet3 = _make_fusion_block(features, use_bn=True)
        self.scratch.refinenet4 = _make_fusion_block(features, use_bn=True)

        self.single_conv = nn.Conv2d(features, features // 2, kernel_size=3,
                                     stride=1, padding=1)
        self.output_conv = nn.Sequential(
            nn.Conv2d(features // 2, 32, kernel_size=3, stride=1, padding=1),
            nn.ReLU(True),
            nn.Conv2d(32, num_classes, kernel_size=1),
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
        out = self.single_conv(path1)
        out = F.interpolate(out, size=size, mode="bilinear", align_corners=False)
        return self.output_conv(out)


# ============================================================
# 统一模型入口
# ============================================================

class DINOSegModel(nn.Module):
    """
    DINOv2 / DINOv3 编码器 + 可选解码器的统一分割模型.

    参数
    ----
    backbone        : "dinov2" | "dinov3"
    num_classes     : 分割类别数 (含背景)
    vit_type        : "small" | "base"  (dinov3 额外支持 "large")
    decoder_type    : "linear" | "pup" | "mla" | "dpt"
    finetune_method : "unfrozen" | "frozen" | "lora"
    pretrained      : 是否加载官方预训练权重
    """

    _MULTILAYER = {"mla", "dpt"}

    def __init__(
        self,
        backbone: str = "dinov2",
        num_classes: int = 4,
        vit_type: str = "small",
        decoder_type: str = "mla",
        finetune_method: str = "unfrozen",
        pretrained: bool = True,
        pretrained_path: str = "",
        dinov3_mask_k_bias: bool = True,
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
            self.dinov3_mask_k_bias = True   # dinov2 无此概念，占位
        elif backbone == "dinov3":
            self.encoder, self.emb, self.dinov3_mask_k_bias = _build_dinov3_encoder(
                vit_type, finetune_method, pretrained, pretrained_path,
                mask_k_bias=dinov3_mask_k_bias)
            self.patch_size       = 16
            self.n_storage_tokens = 4
        else:
            raise ValueError(
                f"backbone 须为 'dinov2' 或 'dinov3'，收到: {backbone}")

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
            raise ValueError(
                f"decoder_type 须为 linear/pup/mla/dpt，收到: {decoder_type}")

    # ----------------------------------------------------------
    def _extract_features(self, x):
        B, _, H, W = x.shape
        Hp = H // self.patch_size
        Wp = W // self.patch_size

        if self.backbone == "dinov2":
            feat_out, x_middle = self.encoder.forward_features(x)

            if not self._use_multilayer:
                tokens = feat_out["x_norm_patchtokens"]      # [B, Hp*Wp, emb]
                return (tokens
                        .view(B, Hp, Wp, self.emb)
                        .permute(0, 3, 1, 2)
                        .contiguous())
            else:
                feats = []
                for k in sorted(x_middle.keys(), key=lambda s: int(s)):
                    tokens = x_middle[k]
                    feat = (tokens
                            .view(B, Hp, Wp, self.emb)
                            .permute(0, 3, 1, 2)
                            .contiguous())
                    feats.append(feat)
                return feats

        else:  # dinov3
            # get_intermediate_layers 内部已跳过 cls token 和 register tokens
            if not self._use_multilayer:
                outputs = self.encoder.get_intermediate_layers(
                    x, n=1, reshape=True)          # tuple[1] of [B, emb, Hp, Wp]
                return outputs[0]
            else:
                # 12层ViT: 取第3/6/9/12层 → 0-indexed: 2/5/8/11
                outputs = self.encoder.get_intermediate_layers(
                    x, n=[2, 5, 8, 11], reshape=True)  # tuple[4] of [B,emb,Hp,Wp]
                return list(outputs)               # list[4] 浅→深

    # ----------------------------------------------------------
    def forward(self, x):
        size  = (x.shape[-2], x.shape[-1])
        feats = self._extract_features(x)
        return self.decoder(feats, size)


# 向后兼容别名：eval/infer 脚本里 load_model 用的是 DINOv2SegModel
DINOv2SegModel = DINOSegModel
