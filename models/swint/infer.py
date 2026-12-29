"""
Use the trained model for fracture segmentation from image log.
The image log will be directly input to the model after normalization.
"""


import argparse
import os
import sys
import time
from typing import List
import numpy as np
import torch
from skimage.transform import resize
from tqdm import tqdm
from tools import parse_dirs, fill_nan, standardize, evaluate_long_log
from model import DINOSegModel
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if PROJECT_ROOT not in sys.path:
    sys.path.append(PROJECT_ROOT)
import utils.imglogio as ilio
from utils.depth_resampling import (
    validate_depth,
    depth_sampling_interval,
    make_resampled_depth,
    resample_depth,
)
import matplotlib.pyplot as plt


# -------------------------
# Model loader
# -------------------------
def load_model(ckpt_path: str, device: str):
    ckpt  = torch.load(ckpt_path, map_location="cpu")
    mcfg  = ckpt["model_config"]
    model = DINOSegModel(
        backbone=mcfg.get("backbone", "dinov2"),
        num_classes=mcfg["num_classes"],
        vit_type=mcfg.get("vit_type", "small"),
        decoder_type=mcfg.get("decoder_type", "mla"),
        finetune_method=mcfg.get("finetune_method", "unfrozen"),
        pretrained=False,
        dinov3_mask_k_bias=mcfg.get("dinov3_mask_k_bias", False),
        swint_size=mcfg.get("swint_size", "tiny"),
    )
    model.load_state_dict(ckpt["model_state_dict"], strict=True)
    model.to(device).eval()
    return model, mcfg


# -------------------------
# Helper: make start indices with overlap on Z
# -------------------------
def make_starts(H: int, h: int, overlap_ratio: float) -> List[int]:
    """Return start indices so patches [s, s+h) cover [0, H) with overlap."""
    if H <= h:
        return [0]
    overlap_ratio = float(np.clip(overlap_ratio, 0.0, 0.9))
    stride = max(1, int(round(h * (1.0 - overlap_ratio))))
    starts = list(range(0, H - h + 1, stride))
    if starts[-1] != H - h:
        starts.append(H - h)
    starts = sorted(set(starts))
    return starts


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input_path", type=str, required=True, help="Path(s) to image log channels, comma-separated for multi-channel input")
    ap.add_argument("--label_path", type=str, default="", help="Optional GT mask npz path")
    ap.add_argument("--ckpt_path", type=str, required=True, help="Path to model checkpoint")
    ap.add_argument("--out_dir", type=str, required=True, help="Output directory")
    ap.add_argument("--sample_shape", type=str, default="256, 256", help="(height, width) patch shape")
    ap.add_argument("--batch_size", type=int, default=8)
    ap.add_argument("--overlap_ratio", type=float, default=0.2)
    ap.add_argument(
        "--depth_interval",
        type=float,
        default=None,
        help="Optional target depth sampling interval before inference, in the NPZ depth unit; omit to disable depth resampling",
    )
    ap.add_argument("--save_vis", action="store_true", help="Save visualization images")
    ap.add_argument("--device", type=str, default="cuda:0")
    args = ap.parse_args()

    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    os.makedirs(args.out_dir, exist_ok=True)
    if args.save_vis:
        vis_dir = os.path.join(args.out_dir, "input_vis")
        os.makedirs(vis_dir, exist_ok=True)

    sys.stdout.write(f"Loading model checkpoint from {args.ckpt_path}...")
    model, mcfg = load_model(args.ckpt_path, str(device))
    sys.stdout.write(" Done\n")
    n_class = int(mcfg["num_classes"])

    input_paths = parse_dirs(args.input_path)
    n_channel   = 1   # 仅用于加载原始数据通道
    if len(input_paths) > 1:
        raise ValueError(f"Only support single-file input. Got {len(input_paths)} files instead.")

    H_target, W_target = map(int, [s.strip() for s in args.sample_shape.split(",")])

    # load all channels of a single long log
    channels = []
    channel_depths = []
    meta_log = None
    for i, p in enumerate(input_paths):
        sys.stdout.write(f"Loading data from {p}...")
        log = np.load(p, allow_pickle=True)
        val = log["data"].astype(np.float32)
        if "depth" not in log:
            raise ValueError(f"{p}: NPZ file does not contain a 'depth' field")
        depth = validate_depth(log["depth"], val.shape[0], source=p)
        channels.append(val)
        channel_depths.append(depth)
        if meta_log is None:
            meta_log = log
        sys.stdout.write(" Done\n")

    if meta_log is None:
        raise RuntimeError("No input logs loaded")

    H_full, W_full = channels[0].shape
    for i, arr in enumerate(channels[1:], start=1):
        if arr.shape != (H_full, W_full):
            raise ValueError(f"Channel 0 shape {(H_full, W_full)} != channel {i} shape {arr.shape}")

    original_depth = channel_depths[0]
    for i, depth in enumerate(channel_depths[1:], start=1):
        if not np.allclose(depth, original_depth, rtol=1e-7, atol=1e-9):
            raise ValueError(f"Channel {i} depth coordinates do not match channel 0")

    original_interval = depth_sampling_interval(original_depth)
    depth_unit = meta_log["depth_unit"] if "depth_unit" in meta_log else "unknown"
    if args.depth_interval is None:
        inference_depth = original_depth
        print(
            f"Depth resampling disabled; original interval: "
            f"{original_interval:.6g} {depth_unit}"
        )
    else:
        inference_depth = make_resampled_depth(original_depth, args.depth_interval)
        channels = [
            resample_depth(
                channel, original_depth, inference_depth, axis=0, kind="linear"
            )
            for channel in channels
        ]
        H_full = inference_depth.size
        print(
            f"Depth resampling: {original_interval:.6g} -> "
            f"{args.depth_interval:.6g} {depth_unit}; "
            f"{original_depth.size} -> {inference_depth.size} samples"
        )

    # accumulators at model patch width
    logits_accum = np.zeros((n_class, H_full, W_target), dtype=np.float64)
    weight_accum = np.zeros((H_full, W_target), dtype=np.float64)

    starts = make_starts(H_full, H_target, args.overlap_ratio)

    t0 = time.perf_counter()
    pbar = tqdm(range(0, len(starts), args.batch_size), desc=f"Inference ({args.overlap_ratio*100:.1f}% overlap)")
    i_vis = 0
    for bi in pbar:
        batch_starts = starts[bi: bi + args.batch_size]
        B = len(batch_starts)
        xb = np.zeros((B, n_channel, H_target, W_target), dtype=np.float32)

        for j, s in enumerate(batch_starts):
            s_end = s + H_target
            for c, img in enumerate(channels):
                patch = img[s:s_end, :].copy()
                # Fill negatives and NaN.
                patch[patch < 0] = np.nan
                if np.isnan(patch).any():
                    patch = fill_nan(patch)
                if patch.shape[1] != W_target:
                    patch = resize(
                        patch,
                        (patch.shape[0], W_target),
                        order=1,
                        mode="reflect",
                        anti_aliasing=True,
                        preserve_range=True,
                    ).astype(np.float32)
                # Normalize log values.
                patch_n = standardize(patch).astype(np.float32)
                
                xb[j, c] = patch_n
                
                if args.save_vis:
                    # Visualize patches.
                    i_vis += 1
                    fig, ax = plt.subplots(1, 2, figsize=(8, 4))
                    # Subplot 1: Original image log.
                    ax[0].set_title("Original")
                    ilio.plot_image_log(
                        log=patch, 
                        cbar_label="Value", 
                        cmap="afmhot", 
                        vmin=None, vmax=None, 
                        use_ax=ax[0]
                    )
                    # Subplot 2: Normalized image log.
                    ax[1].set_title("Norm")
                    ilio.plot_image_log(
                        log=patch_n, 
                        cbar_label="Value", 
                        cmap="afmhot", 
                        vmin=None, vmax=None, 
                        use_ax=ax[1]
                    )
                    fig.tight_layout()
                    fig.savefig(os.path.join(vis_dir, f"Patch-{i_vis:06d}.png"))
                    plt.close()

        # 将数据通道转为 3 通道以匹配 DINOv2/DINOv3 输入要求
        if xb.shape[1] == 1:
            xb_3ch = np.repeat(xb, 3, axis=1)               # [B, 3, H, W]
        elif xb.shape[1] == 2:
            xb_3ch = np.concatenate(
                [xb, xb[:, :1]], axis=1)                     # [B, 3, H, W]: [ch0, ch1, ch0]
        elif xb.shape[1] == 3:
            xb_3ch = xb
        else:
            xb_3ch = xb[:, :3]                               # 取前3通道（容错）

        xb_t   = torch.from_numpy(xb_3ch).to(device=device, dtype=torch.float32,
                                              non_blocking=True)
        logits = model(xb_t)  # [B, C, H_target, W_target]
        logits_np = logits.detach().cpu().numpy()

        for j, s in enumerate(batch_starts):
            s_end = s + H_target
            logits_accum[:, s:s_end, :] += logits_np[j]
            weight_accum[s:s_end, :] += 1.0

    weight_accum[weight_accum == 0] = 1.0
    logits_avg = (logits_accum / weight_accum[None, :, :]).astype(np.float32)  # [C, H_full, W_target]

    if W_target != W_full:
        logits_final = np.stack([
            resize(
                logits_avg[c],
                (H_full, W_full),
                order=1,
                mode="reflect",
                anti_aliasing=True,
                preserve_range=True,
            ).astype(np.float32)
            for c in range(n_class)
        ], axis=0)
    else:
        logits_final = logits_avg

    logits_t = torch.from_numpy(logits_final)
    prob_inference = torch.softmax(logits_t, dim=0).cpu().numpy().astype(np.float32)  # [C, H, W]
    pred_inference = np.argmax(logits_final, axis=0).astype(np.uint8)  # [H, W]

    if args.depth_interval is None:
        prob = prob_inference
        pred = pred_inference
    else:
        prob = resample_depth(
            prob_inference, inference_depth, original_depth, axis=1, kind="linear"
        )
        prob = np.clip(prob, 0.0, 1.0)
        prob /= np.maximum(prob.sum(axis=0, keepdims=True), 1e-8)
        pred = resample_depth(
            pred_inference, inference_depth, original_depth, axis=0, kind="nearest"
        ).astype(np.uint8)

    t1 = time.perf_counter()

    # save probability maps
    sys.stdout.write("Saving probability maps...")
    for c in range(prob.shape[0]):
        prob_path = os.path.join(args.out_dir, f"probability_c{c}.npz")
        np.savez_compressed(
            prob_path,
            data=prob[c],
            depth=original_depth,
            azimuth=meta_log["azimuth"] if "azimuth" in meta_log else None,
            data_unit=None,
            depth_unit=meta_log["depth_unit"] if "depth_unit" in meta_log else None,
        )
    sys.stdout.write(" Done\n")

    # save predicted mask
    sys.stdout.write("Saving predicted mask...")
    pred_path = os.path.join(args.out_dir, "mask.npz")
    np.savez_compressed(
        pred_path,
        data=pred,
        depth=original_depth,
        azimuth=meta_log["azimuth"] if "azimuth" in meta_log else None,
        data_unit=None,
        depth_unit=meta_log["depth_unit"] if "depth_unit" in meta_log else None,
    )
    sys.stdout.write(" Done\n")

    # compute segmentation metrics if GT is provided
    if args.label_path:
        gt = np.load(args.label_path, allow_pickle=True)["data"]
        gt = gt.astype(np.uint8, copy=False)
        if gt.shape != pred.shape:
            raise ValueError(f"GT shape {gt.shape} != pred shape {pred.shape}")

        m = evaluate_long_log(pred, gt, num_classes=n_class, block=(H_target, pred.shape[1]), pred_is_prob=False)
        with open(os.path.join(args.out_dir, "metrics.txt"), "w", encoding="utf-8") as f:
            f.write(f"Model file path: {args.ckpt_path}\n")
            f.write(f"Predict mask file path: {pred_path}\n")
            f.write(f"Ground truth file path: {args.label_path}\n")
            f.write(f"Inference time: {t1 - t0:.2f} seconds\n")
            f.write(f"mean_dice_all: {m['mean_dice_all']:.6f}\n")
            f.write(f"mean_cldice_all: {m['mean_cldice_all']:.6f}\n")
            f.write(f"dice_per_class: {m['dice_per_class']}\n")
            f.write(f"cldice_per_class: {m['cldice_per_class']}\n")
            if 'iou_per_class' in m:
                f.write(f"iou_per_class: {m['iou_per_class']}\n")

    print(f"All done. Inference time: {t1 - t0:.2f} seconds")
    print(f"Inference results have been saved to {args.out_dir}")


if __name__ == "__main__":
    main()
