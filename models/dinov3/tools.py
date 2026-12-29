import csv
import math
import os
import random
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F
from scipy.interpolate import NearestNDInterpolator, interp1d

try:
    from scipy import ndimage as ndi
except Exception:
    ndi = None

try:
    from skimage.morphology import skeletonize as _sk_skeletonize
except Exception:
    _sk_skeletonize = None


# ---------- reproducibility ----------
def seed_everything(seed: int = 42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


# ---------- io helpers ----------
def parse_dirs(csv_dirs: str):
    return [d.strip() for d in csv_dirs.split(",") if d.strip()]


def validate_depth(depth: np.ndarray, height: int, source: str = "input") -> np.ndarray:
    """Validate and return a strictly monotonic 1-D depth coordinate."""
    z = np.asarray(depth, dtype=np.float64).squeeze()
    if z.ndim != 1:
        raise ValueError(f"{source}: depth must be one-dimensional, got shape {z.shape}")
    if z.size != height:
        raise ValueError(
            f"{source}: depth length {z.size} does not match data height {height}"
        )
    if z.size < 2:
        raise ValueError(f"{source}: at least two depth samples are required")
    if not np.isfinite(z).all():
        raise ValueError(f"{source}: depth contains NaN or infinite values")

    dz = np.diff(z)
    if not (np.all(dz > 0) or np.all(dz < 0)):
        raise ValueError(f"{source}: depth must be strictly monotonic")
    return z


def depth_sampling_interval(depth: np.ndarray) -> float:
    """Return the median absolute sampling interval of a depth coordinate."""
    return float(np.median(np.abs(np.diff(depth))))


def make_resampled_depth(depth: np.ndarray, target_interval: float) -> np.ndarray:
    """Build a depth coordinate with the requested interval and original endpoints."""
    if not np.isfinite(target_interval) or target_interval <= 0:
        raise ValueError("depth_interval must be a positive finite number")

    direction = 1.0 if depth[-1] > depth[0] else -1.0
    span = abs(float(depth[-1] - depth[0]))
    n_steps = int(np.floor(span / target_interval))
    depth_new = depth[0] + direction * target_interval * np.arange(
        n_steps + 1, dtype=np.float64
    )

    endpoint_tolerance = max(target_interval * 1e-6, 1e-10)
    if abs(float(depth_new[-1] - depth[-1])) <= endpoint_tolerance:
        depth_new[-1] = depth[-1]
    else:
        depth_new = np.append(depth_new, depth[-1])
    return depth_new


def resample_depth(
    data: np.ndarray,
    source_depth: np.ndarray,
    target_depth: np.ndarray,
    *,
    axis: int = 0,
    kind: str = "linear",
) -> np.ndarray:
    """Resample an array along its depth axis."""
    source_depth = np.asarray(source_depth, dtype=np.float64)
    target_depth = np.asarray(target_depth, dtype=np.float64)
    data_work = np.asarray(data)

    # scipy interpolation expects the source coordinate in increasing order.
    if source_depth[-1] < source_depth[0]:
        source_depth = source_depth[::-1]
        data_work = np.flip(data_work, axis=axis)

    interpolator = interp1d(
        source_depth,
        data_work,
        axis=axis,
        kind=kind,
        bounds_error=True,
        assume_sorted=True,
    )
    return np.asarray(interpolator(target_depth), dtype=np.float32)


def fill_nan(arr: np.ndarray) -> np.ndarray:
    if not np.isnan(arr).any():
        return arr
    mask = ~np.isnan(arr)
    yy, xx = np.indices(arr.shape)
    xy = np.c_[xx[mask].ravel(), yy[mask].ravel()]
    interp = NearestNDInterpolator(xy, arr[mask].ravel())
    out = interp(xx.ravel(), yy.ravel()).reshape(arr.shape)
    return out


def standardize_per_channel(x: np.ndarray) -> np.ndarray:
    mean = x.mean(axis=(1, 2), keepdims=True)
    std = x.std(axis=(1, 2), keepdims=True)
    return (x - mean) / (std + 1e-6)


def standardize(x: np.ndarray) -> np.ndarray:
    return (x - x.mean()) / (x.std() + 1e-6)


# ---------- segmentation metrics ----------
@torch.no_grad()
def confusion_per_class(pred: torch.Tensor, gt: torch.Tensor, num_classes: int):
    cm = torch.zeros((num_classes, num_classes), device=pred.device, dtype=torch.int64)
    for t in range(num_classes):
        for p in range(num_classes):
            cm[t, p] = ((gt == t) & (pred == p)).sum()
    return cm


@torch.no_grad()
def iou_dice_from_cm(cm: torch.Tensor, eps: float = 1e-6):
    C = cm.shape[0]
    iou = torch.full((C,), float("nan"), device=cm.device, dtype=torch.float32)
    dice = torch.full((C,), float("nan"), device=cm.device, dtype=torch.float32)
    for c in range(C):
        tp = cm[c, c].float()
        fp = cm[:, c].sum().float() - tp
        fn = cm[c, :].sum().float() - tp
        denom_iou = tp + fp + fn
        denom_dice = 2 * tp + fp + fn
        if denom_iou > 0:
            if tp == 0:
                iou[c] = 0.0          # pred有非0或gt有非0但无交集，IoU=0
            else:
                iou[c] = (tp + eps) / (denom_iou + eps)
        # denom_iou == 0 时 pred 和 gt 都全0，IoU 保持 nan（无定义）
        if denom_dice > 0:
            dice[c] = (2 * tp + eps) / (denom_dice + eps)
    return iou, dice


# ---------- clDice ----------
def _fallback_skeletonize(mask2d: np.ndarray) -> np.ndarray:
    mask = mask2d.astype(bool)
    if ndi is None:
        return mask
    skel = np.zeros_like(mask, dtype=bool)
    element = ndi.generate_binary_structure(2, 1)
    eroded = mask.copy()
    while eroded.any():
        opened = ndi.binary_dilation(ndi.binary_erosion(eroded, structure=element), structure=element)
        temp = eroded & (~opened)
        skel |= temp
        eroded = ndi.binary_erosion(eroded, structure=element)
    return skel


def skeletonize_2d(mask2d: np.ndarray) -> np.ndarray:
    mask = mask2d.astype(bool)
    if _sk_skeletonize is not None:
        return _sk_skeletonize(mask)
    return _fallback_skeletonize(mask)


def cldice_stats_from_pred_target(pred: torch.Tensor, target: torch.Tensor, num_classes: int):
    pred_np = pred.detach().cpu().numpy()
    target_np = target.detach().cpu().numpy()

    spg = np.zeros((num_classes,), dtype=np.float64)
    sp = np.zeros((num_classes,), dtype=np.float64)
    sgp = np.zeros((num_classes,), dtype=np.float64)
    sg = np.zeros((num_classes,), dtype=np.float64)

    for b in range(pred_np.shape[0]):
        for c in range(num_classes):
            pred_c = pred_np[b] == c
            tgt_c = target_np[b] == c
            sk_pred = skeletonize_2d(pred_c)
            sk_tgt = skeletonize_2d(tgt_c)

            sp[c] += float(sk_pred.sum())
            sg[c] += float(sk_tgt.sum())
            spg[c] += float((sk_pred & tgt_c).sum())
            sgp[c] += float((sk_tgt & pred_c).sum())

    return spg, sp, sgp, sg


def cldice_from_stats(spg: torch.Tensor, sp: torch.Tensor, sgp: torch.Tensor, sg: torch.Tensor) -> torch.Tensor:
    vals = []
    for i in range(sp.numel()):
        sp_i = float(sp[i].item())
        sg_i = float(sg[i].item())
        spg_i = float(spg[i].item())
        sgp_i = float(sgp[i].item())

        if sp_i == 0.0 and sg_i == 0.0:
            cl = float("nan")
        else:
            tprec = spg_i / sp_i if sp_i > 0.0 else 0.0
            tsens = sgp_i / sg_i if sg_i > 0.0 else 0.0
            denom = tprec + tsens
            cl = 0.0 if denom == 0.0 else (2.0 * tprec * tsens / denom)
        vals.append(cl)
    return torch.tensor(vals, dtype=torch.float64, device=sp.device)


# ---------- binary confusion utils (kept for compatibility) ----------
@dataclass
class Confusion:
    TP: int = 0
    FP: int = 0
    FN: int = 0
    TN: int = 0

    def update(self, other: "Confusion") -> None:
        self.TP += other.TP
        self.FP += other.FP
        self.FN += other.FN
        self.TN += other.TN

    def to_dict(self) -> Dict[str, int]:
        return {"TP": self.TP, "FP": self.FP, "FN": self.FN, "TN": self.TN}


def _safe_div(n: float, d: float) -> float:
    return float(n / d) if d > 0 else float("nan")


def confusion_from_arrays(
    pred: np.ndarray,
    gt: np.ndarray,
    *,
    pred_is_prob: bool = False,
    thr: float = 0.5,
    ignore_index: Optional[int] = None,
) -> Confusion:
    p = pred
    g = gt
    if pred_is_prob:
        p = (p >= thr).astype(np.uint8)
    else:
        p = p.astype(np.uint8)
    g = g.astype(np.uint8)

    if ignore_index is not None:
        valid = g != ignore_index
        p = p[valid]
        g = g[valid]

    tp = int(np.logical_and(p == 1, g == 1).sum())
    fp = int(np.logical_and(p == 1, g == 0).sum())
    fn = int(np.logical_and(p == 0, g == 1).sum())
    tn = int(np.logical_and(p == 0, g == 0).sum())
    return Confusion(tp, fp, fn, tn)


def confusion_blockwise(
    pred: np.ndarray,
    gt: np.ndarray,
    block: Tuple[int, int] = (256, 256),
    *,
    pred_is_prob: bool = False,
    thr: float = 0.5,
    ignore_index: Optional[int] = None,
) -> Confusion:
    assert pred.shape == gt.shape, "pred/gt shapes must match"
    H, W = gt.shape
    bh, bw = block
    total = Confusion()
    for y in range(0, H, bh):
        for x in range(0, W, bw):
            sl = np.s_[y:min(y + bh, H), x:min(x + bw, W)]
            c = confusion_from_arrays(pred[sl], gt[sl], pred_is_prob=pred_is_prob, thr=thr, ignore_index=ignore_index)
            total.update(c)
    return total


def metrics_from_confusion(c: Confusion) -> dict:
    TP, FP, FN, TN = c.TP, c.FP, c.FN, c.TN
    iou = _safe_div(TP, TP + FP + FN)
    dice = _safe_div(2 * TP, 2 * TP + FP + FN)
    precision = _safe_div(TP, TP + FP)
    recall = _safe_div(TP, TP + FN)
    specificity = _safe_div(TN, TN + FP)
    accuracy = _safe_div(TP + TN, TP + TN + FP + FN)
    fpr = _safe_div(FP, FP + TN)
    fnr = _safe_div(FN, FN + TP)
    return {
        "IoU": iou,
        "Dice": dice,
        "Precision": precision,
        "Recall": recall,
        "Specificity": specificity,
        "Accuracy": accuracy,
        "FPR": fpr,
        "FNR": fnr,
        "TP": TP,
        "FP": FP,
        "FN": FN,
        "TN": TN,
    }


# ---------- multiclass long-log evaluation ----------
def _resolve_pred_labels(pred: np.ndarray, num_classes: int, pred_is_prob: bool) -> np.ndarray:
    pred = np.asarray(pred)
    if pred_is_prob:
        if pred.ndim != 3:
            raise ValueError("When pred_is_prob=True, pred must be 3D with class dimension")
        if pred.shape[0] == num_classes:
            return np.argmax(pred, axis=0).astype(np.int64)
        if pred.shape[-1] == num_classes:
            return np.argmax(pred, axis=-1).astype(np.int64)
        raise ValueError(f"Cannot infer class axis from pred shape {pred.shape} and num_classes={num_classes}")
    return pred.astype(np.int64)


def _binary_stats_for_class(pred_lbl: np.ndarray, gt_lbl: np.ndarray, cls: int, ignore_index: Optional[int] = None) -> Dict[str, float]:
    if ignore_index is not None:
        valid = gt_lbl != ignore_index
        pred_lbl = pred_lbl[valid]
        gt_lbl = gt_lbl[valid]

    pred_c = pred_lbl == cls
    gt_c = gt_lbl == cls

    tp = int(np.logical_and(pred_c, gt_c).sum())
    fp = int(np.logical_and(pred_c, ~gt_c).sum())
    fn = int(np.logical_and(~pred_c, gt_c).sum())
    tn = int(np.logical_and(~pred_c, ~gt_c).sum())

    iou = _safe_div(tp, tp + fp + fn)
    dice = _safe_div(2 * tp, 2 * tp + fp + fn)
    precision = _safe_div(tp, tp + fp)
    recall = _safe_div(tp, tp + fn)
    specificity = _safe_div(tn, tn + fp)
    accuracy = _safe_div(tp + tn, tp + tn + fp + fn)
    fpr = _safe_div(fp, fp + tn)
    fnr = _safe_div(fn, fn + tp)

    sk_pred = skeletonize_2d(pred_c)
    sk_gt = skeletonize_2d(gt_c)
    sp = float(sk_pred.sum())
    sg = float(sk_gt.sum())
    spg = float((sk_pred & gt_c).sum())
    sgp = float((sk_gt & pred_c).sum())
    if sp == 0.0 and sg == 0.0:
        cldice = float("nan")
    else:
        tprec = spg / sp if sp > 0.0 else 0.0
        tsens = sgp / sg if sg > 0.0 else 0.0
        denom = tprec + tsens
        cldice = 0.0 if denom == 0.0 else (2.0 * tprec * tsens / denom)

    return {
        "TP": tp,
        "FP": fp,
        "FN": fn,
        "TN": tn,
        "IoU": iou,
        "Dice": dice,
        "Precision": precision,
        "Recall": recall,
        "Specificity": specificity,
        "Accuracy": accuracy,
        "FPR": fpr,
        "FNR": fnr,
        "clDice": cldice,
    }


def evaluate_long_log(
    pred: np.ndarray,
    gt: np.ndarray,
    num_classes: int,
    block: Tuple[int, int] = (256, 256),
    *,
    pred_is_prob: bool = False,
    thr: float = 0.5,
    ignore_index: Optional[int] = None,
) -> dict:
    """Evaluate a full long log for multiclass segmentation.

    Returns a dict containing overall means across all classes and per-class lists.
    The block argument is kept for API compatibility but metrics are computed on the
    full arrays, which is fine for a single long log inference output.
    """
    pred_lbl = _resolve_pred_labels(pred, num_classes=num_classes, pred_is_prob=pred_is_prob)
    gt_lbl = np.asarray(gt).astype(np.int64)
    if pred_lbl.shape != gt_lbl.shape:
        raise ValueError(f"pred shape {pred_lbl.shape} != gt shape {gt_lbl.shape}")

    per_class = []
    for c in range(num_classes):
        per_class.append(_binary_stats_for_class(pred_lbl, gt_lbl, c, ignore_index=ignore_index))

    def gather(metric_name: str) -> List[float]:
        return [float(d[metric_name]) for d in per_class]

    out = {
        "mean_iou_all": float(np.mean(gather("IoU"))),
        "mean_dice_all": float(np.mean(gather("Dice"))),
        "mean_cldice_all": float(np.mean(gather("clDice"))),
        "iou_per_class": gather("IoU"),
        "dice_per_class": gather("Dice"),
        "cldice_per_class": gather("clDice"),
        "precision_per_class": gather("Precision"),
        "recall_per_class": gather("Recall"),
        "specificity_per_class": gather("Specificity"),
        "accuracy_per_class": gather("Accuracy"),
        "fpr_per_class": gather("FPR"),
        "fnr_per_class": gather("FNR"),
        "tp_per_class": [int(d["TP"]) for d in per_class],
        "fp_per_class": [int(d["FP"]) for d in per_class],
        "fn_per_class": [int(d["FN"]) for d in per_class],
        "tn_per_class": [int(d["TN"]) for d in per_class],
    }
    return out


# ---------- ramp-up ----------
def sigmoid_rampup(current: int, rampup_length: int):
    if rampup_length == 0:
        return 1.0
    current = max(0, min(current, rampup_length))
    phase = 1.0 - current / rampup_length
    return float(math.exp(-5.0 * phase * phase))


# ---------- visualization ----------
def colorize_mask(mask: np.ndarray) -> np.ndarray:
    palette = np.array(
        [
            [0, 0, 0],
            [255, 0, 0],
            [0, 255, 0],
            [0, 0, 255],
        ],
        dtype=np.uint8,
    )
    return palette[mask]


def save_png(path: str, rgb: np.ndarray):
    plt.figure()
    plt.imshow(rgb)
    plt.axis("off")
    plt.tight_layout(pad=0)
    plt.savefig(path, dpi=200, bbox_inches="tight", pad_inches=0)
    plt.close()


def plot_lines(x, series_dict, title, ylabel, save_path):
    if x is None or len(x) == 0:
        return
    plt.figure(figsize=(8, 5))
    drawn = False
    for name, y in series_dict.items():
        if len(y) == 0:
            continue
        plt.plot(x, y, label=name, linewidth=1.8)
        drawn = True
    if not drawn:
        plt.close()
        return
    plt.xlabel("epoch")
    plt.ylabel(ylabel)
    plt.title(title)
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig(save_path, dpi=200)
    plt.close()


def read_csv_rows(csv_path):
    if not os.path.exists(csv_path) or os.path.getsize(csv_path) == 0:
        return []
    with open(csv_path, "r", newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def col_as_float(rows, col):
    vals = []
    for r in rows:
        try:
            vals.append(float(r[col]))
        except Exception:
            vals.append(float("nan"))
    return vals


def save_all_plots(out_dir, num_classes):
    train_csv = os.path.join(out_dir, "metrics-train.csv")
    val_csv = os.path.join(out_dir, "metrics-valid.csv")
    test_csv = os.path.join(out_dir, "metrics-test.csv")

    train_rows = read_csv_rows(train_csv)
    val_rows = read_csv_rows(val_csv)
    test_rows = read_csv_rows(test_csv)

    if train_rows:
        x_train = col_as_float(train_rows, "epoch")
        plot_lines(
            x_train,
            {
                "train_loss": col_as_float(train_rows, "train_loss")
            },
            title="Training losses",
            ylabel="Loss",
            save_path=os.path.join(out_dir, "losses.png"),
        )
        plot_lines(
            x_train,
            {"lr": col_as_float(train_rows, "lr")},
            title="Learning rate",
            ylabel="Value",
            save_path=os.path.join(out_dir, "learning_rate.png"),
        )

    if train_rows and val_rows and test_rows:
        x = col_as_float(train_rows, "epoch")
        plot_lines(
            x,
            {
                "train_dice": col_as_float(train_rows, "mean_dice"),
                "valid_dice": col_as_float(val_rows, "mean_dice"),
                "test_dice": col_as_float(test_rows, "mean_dice"),
            },
            title="Dice (train vs val)",
            ylabel="Dice",
            save_path=os.path.join(out_dir, "dice_train_vs_val.png"),
        )
        plot_lines(
            x,
            {
                "train_cldice": col_as_float(train_rows, "mean_cldice"),
                "valid_cldice": col_as_float(val_rows, "mean_cldice"),
                "test_cldice": col_as_float(test_rows, "mean_cldice"),
            },
            title="clDice (train vs val)",
            ylabel="clDice",
            save_path=os.path.join(out_dir, "cldice_train_vs_val.png"),
        )

    if val_rows:
        x = col_as_float(val_rows, "epoch")
        dice_series = {f"dice_c{c}": col_as_float(val_rows, f"dice_c{c}") for c in range(num_classes)}
        cldice_series = {f"cldice_c{c}": col_as_float(val_rows, f"cldice_c{c}") for c in range(num_classes)}
        plot_lines(x, dice_series, "Per-class Dice", "Dice", os.path.join(out_dir, "valid_dice_per_class.png"))
        plot_lines(x, cldice_series, "Per-class clDice", "clDice", os.path.join(out_dir, "valid_cldice_per_class.png"))

    if test_rows:
        x = col_as_float(test_rows, "epoch")
        dice_series = {f"dice_c{c}": col_as_float(test_rows, f"dice_c{c}")for c in range(num_classes)}
        cldice_series = {f"cldice_c{c}": col_as_float(test_rows, f"cldice_c{c}") for c in range(num_classes)}
        plot_lines(x, dice_series, "Per-class Dice", "Dice", os.path.join(out_dir, "test_dice_per_class.png"))
        plot_lines(x, cldice_series, "Per-class clDice", "clDice", os.path.join(out_dir, "test_cldice_per_class.png"))


def append_jsonl(path, obj):
    import json
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(obj, ensure_ascii=False) + "\n")


def append_metrics_csv(csv_path, row):
    need_header = (not os.path.exists(csv_path)) or os.path.getsize(csv_path) == 0
    with open(csv_path, "a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(row.keys()))
        if need_header:
            writer.writeheader()
        writer.writerow(row)


# ---------- AP / mAP ----------
def ap_from_prob_gt(prob: np.ndarray, gt: np.ndarray, num_classes: int):
    """单样本各类别 Average Precision 及前景 mAP.

    Parameters
    ----------
    prob : np.ndarray, shape [num_classes, H, W]
        单个样本的 softmax 概率图（float32）
    gt   : np.ndarray, shape [H, W]
        单个样本的 GT 标签（int，取值 0..num_classes-1）
    num_classes : int

    Returns
    -------
    ap_per_cls : list[float], 长度 num_classes
        每个类别的 AP；该类别在 GT 中完全不存在时为 nan
    mAP_fg : float
        前景类（c >= 1）AP 的 nanmean；所有前景类均为 nan 时返回 nan
    """
    from sklearn.metrics import average_precision_score

    ap_per_cls = []
    for c in range(num_classes):
        prob_c = prob[c].ravel().astype(np.float64)   # [H*W]
        gt_c   = (gt == c).ravel().astype(np.uint8)   # [H*W], 二值

        if gt_c.sum() == 0:
            # 该类别在本样本 GT 中不存在，AP 无定义
            ap_per_cls.append(float("nan"))
        else:
            ap_per_cls.append(float(average_precision_score(gt_c, prob_c)))

    fg_aps = [ap_per_cls[c] for c in range(1, num_classes)
              if not np.isnan(ap_per_cls[c])]
    mAP_fg = float(np.mean(fg_aps)) if fg_aps else float("nan")

    all_aps = [ap_per_cls[c] for c in range(num_classes)
               if not np.isnan(ap_per_cls[c])]
    mAP_all = float(np.mean(all_aps)) if all_aps else float("nan")

    return ap_per_cls, mAP_fg, mAP_all
