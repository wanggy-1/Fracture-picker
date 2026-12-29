import numpy as np
import pandas as pd
import math
from scipy.stats import circmean
from dataclasses import dataclass
from typing import Optional, Tuple, Dict


def true_positive(groundtruth_mask, pred_mask):
    """
    Calculate the number of true positives of binary segmentation.
    """
    # Convert data type.
    groundtruth_mask = groundtruth_mask.astype(np.uint8)
    pred_mask = pred_mask.astype(np.uint8)
    # Correct prediction.
    correct_pred = np.where(groundtruth_mask == pred_mask, 1, 0)
    # Count true positive predictions.
    tp = np.sum(correct_pred * groundtruth_mask)
    return tp


def false_positive(groundtruth_mask, pred_mask):
    """
    Calculate the number of false positives of binary segmentation.
    """
    # Calculate true positive.
    tp = true_positive(groundtruth_mask, pred_mask)
    # Count false positive.
    fp = np.sum(pred_mask) - tp
    return fp


def false_negative(groundtruth_mask, pred_mask):
    """
    Calculate the number of false negatives of binary segmentation.
    """
    # Calculate true positive.
    tp = true_positive(groundtruth_mask, pred_mask)
    # Count false negative.
    fn = np.sum(groundtruth_mask) - tp
    return fn


def true_negative(groundtruth_mask, pred_mask):
    """
    Calculate the number of true negatives of binary segmentation.
    """
    # Convert data type.
    groundtruth_mask = groundtruth_mask.astype(np.uint8)
    pred_mask = pred_mask.astype(np.uint8)
    # Correct prediction.
    correct_pred = np.where(groundtruth_mask == pred_mask, 1, 0)
    # Count true negative.
    tn = np.sum(correct_pred * (1 - groundtruth_mask))
    return tn


def precision(groundtruth_mask, pred_mask):
    """
    Calculate precision score of binary segmentation.
    """
    # True positive.
    tp = true_positive(groundtruth_mask, pred_mask)
    # False positive.
    fp = false_positive(groundtruth_mask, pred_mask)
    # Precision.
    if tp + fp == 0:
        prec = np.nan
    else:
        prec = tp / (tp + fp)
    return prec


def recall(groundtruth_mask, pred_mask):
    """
    Calculate recall score of binary segmentation.
    """
    # True positive.
    tp = true_positive(groundtruth_mask, pred_mask)
    # False negative.
    fn = false_negative(groundtruth_mask, pred_mask)
    # Recall.
    if tp + fn == 0:
        rec = np.nan
    else:
        rec = tp / (tp + fn)
    return rec


def accuracy(groundtruth_mask, pred_mask):
    """
    Calculate accuracy score of binary segmentation.
    """
    # True positive.
    tp = true_positive(groundtruth_mask, pred_mask)
    # True negative.
    tn = true_negative(groundtruth_mask, pred_mask)
    # Total pixel amount.
    np = len(groundtruth_mask.ravel())
    # Accuracy.
    acc = (tp + tn) / np
    return acc


def balanced_accuracy(groundtruth_mask, pred_mask):
    """
    Calculate class-balanced accuracy score of binary segmentation.
    """
    # True positive.
    tp = true_positive(groundtruth_mask, pred_mask)
    # False positive.
    fp = false_positive(groundtruth_mask, pred_mask)
    # True negative.
    tn = true_negative(groundtruth_mask, pred_mask)
    # False negative.
    fn = false_negative(groundtruth_mask, pred_mask)
    # Balanced accuracy.
    if (tp + fn) == 0:  # Ground truth is all-negative.
        bacc = np.nan
    elif (tn + fp) == 0:  # Ground truth is all-positive (equivalent to recall).
        bacc = np.nan
    else:
        bacc = (tp / (tp + fn) + tn / (tn + fp)) * 0.5
    return bacc


def IoU(groundtruth_mask, pred_mask):
    """
    Calculate intersection-over-union score of binary segmentation.
    """
    if (groundtruth_mask == 0).all():
        iou = np.nan
    else:
        # True positive.
        tp = true_positive(groundtruth_mask, pred_mask)
        # False positive.
        fp = false_positive(groundtruth_mask, pred_mask)
        # False negative.
        fn = false_negative(groundtruth_mask, pred_mask)
        # Intersection over union.
        iou = tp / (tp + fp + fn)
    
    return iou


def average_precision(groundtruth_mask, pred_score):
    """
    Calculate average precision score of binary segmentation.
    """
    if (groundtruth_mask == 0).all():
        ap = np.nan
    else:
        pred_score[pred_score < 1e-4] = 0
        # Create empty lists to store precision and recall scores.
        precision_score = []
        recall_score = []
        # Use threshold values to binarize the prediction result.
        thresholds = np.linspace(0, 1, 51)
        # For each threshold value, use it to binarize the prediction result and calculate precision and recall.
        for v_thres in thresholds:
            # Set mask value to one where prediction scores are greater than or equal to the threshold value.
            pred_mask = pred_score.copy()
            pred_mask[pred_score > v_thres] = 1
            pred_mask[pred_score <= v_thres] = 0
            # Calculate precision and recall between predicted and groundtruth mask.
            precision_score.append(precision(groundtruth_mask, pred_mask))
            recall_score.append(recall(groundtruth_mask, pred_mask))
        recall_score = np.array(recall_score)
        precision_score = np.array(precision_score)
        df = pd.DataFrame(data=np.c_[recall_score, precision_score], columns=['Recall', 'Precision'])
        # Drop NaN values.
        df.dropna(inplace=True)
        # Sort precision and recall in an ascending order of recall values.
        df.sort_values(by='Recall', ascending=True, inplace=True)
        recall_score = df['Recall'].values
        precision_score = df['Precision'].values
        # Ensure precision and recall start and end with correct values.
        recall_score = np.hstack(([0], recall_score, [1]))
        precision_score = np.hstack(([1], precision_score, [0]))
        # Calculate area under precision-recall curve.
        ap = np.sum(np.diff(recall_score) * precision_score[1:])
    return ap


def metrics_table(groundtruth_masks, pred_masks):
    """
    Create a table of multiple metrics.
    """
    metrics = {'Precision':[], 'Recall':[], 'Accuracy':[], 'Balanced Accuracy':[], 'IoU':[]}
    for i, (gt_msk, pred_msk) in enumerate(zip(groundtruth_masks, pred_masks)):
        if np.isnan(gt_msk).all() or np.isnan(pred_msk).all():
            metrics['Precision'].append(np.nan)
            metrics['Recall'].append(np.nan)
            metrics['Accuracy'].append(np.nan)
            metrics['Balanced Accuracy'].append(np.nan)
            metrics['IoU'].append(np.nan)
        else:
            metrics['Precision'].append(precision(gt_msk, pred_msk))
            metrics['Recall'].append(recall(gt_msk, pred_msk))
            metrics['Accuracy'].append(accuracy(gt_msk, pred_msk))
            metrics['Balanced Accuracy'].append(balanced_accuracy(gt_msk, pred_msk))
            metrics['IoU'].append(IoU(gt_msk, pred_msk))
    df = pd.DataFrame.from_dict(metrics)
    df.columns = ['Precision', 'Recall', 'Accuracy', 'Balanced Accuracy', 'IoU']
    return df


def angular_diff(x1, x2):
    """
    Calculate angular/circular difference of two azimuths.
    """
    if x1 > 180:
        x1 -= 180
    if x2 > 180:
        x2 -= 180
    y = np.zeros(3, dtype=np.float32)
    y[0] = abs(x1 - x2)
    y[1] = abs(x1 + 180 - x2)
    y[2] = abs(x2 + 180 - x1)
    y = np.min(y)
    
    return y


def breakoutazi_accuracy(fpx, fpy, zmin, zmax, dz):
    """
    Calculate breakout azimuth picking accuracy.
    
    Args:
    fpx (pandas.DataFrame): File path of picked breakout properties in WellCAD standard format. Must include 'Depth' and 'Azimuth' columns.
    fpy (pandas.DataFrame): File path of ground truth breakout properties in WellCAD standard format. Must include 'Depth' and 'Azimuth' columns.
    zmin (float): Minimum measured depth for resampling.
    zmax (float): Maximum measured depth for resampling.
    dz (float): Measured depth interval for resampling.
    
    Returns:
    acc (float): Breakout azimuth picking accuracy.
    """
    # Load breakout parameters.
    dfx = pd.read_csv(fpx, usecols=['Depth', 'Azimuth']).loc[1:]
    dfy = pd.read_csv(fpy, usecols=['Depth', 'Azimuth']).loc[1:]
    dfx = dfx.astype(np.float32)
    dfy = dfy.astype(np.float32)
    zx = dfx['Depth'].values  # Measured depths (same depth value may appear twice or more).
    zy = dfy['Depth'].values  # Measured depths (same depth value may appear twice or more).
    zxq = np.unique(zx)
    zyq = np.unique(zy)

    azix = []
    for i in range(len(zxq)):
        condition = (dfx['Depth'].values == zxq[i])
        dfx_tmp = dfx.loc[condition, :]
        azi_tmp = dfx_tmp['Azimuth'].values
        azi_mean = np.rad2deg(circmean(np.deg2rad(azi_tmp), high=math.pi, nan_policy='omit'))
        azix.append(azi_mean)
    azix = np.array(azix, dtype=np.float32)

    aziy = []
    for i in range(len(zyq)):
        condition = (dfy['Depth'].values == zyq[i])
        dfy_tmp = dfy.loc[condition, :]
        azi_tmp = dfy_tmp['Azimuth'].values
        azi_mean = np.rad2deg(circmean(np.deg2rad(azi_tmp), high=math.pi, nan_policy='omit'))
        aziy.append(azi_mean)
    aziy = np.array(aziy, dtype=np.float32)

    # Resample.
    z = np.arange(zmin, zmax+dz, dz)
    azix_itp = np.full(len(z), fill_value=np.nan)
    aziy_itp = np.full(len(z), fill_value=np.nan)
    for i in range(len(z)):
        condition_x = (zxq > z[i] - dz/2) & (zxq <= z[i] + dz/2)
        condition_y = (zyq > z[i] - dz/2) & (zyq <= z[i] + dz/2)
        idx_x = np.argwhere(condition_x)
        idx_y = np.argwhere(condition_y)
        atmp_x = azix[idx_x]
        atmp_y = aziy[idx_y]
        ztmp_x = zxq[idx_x]
        ztmp_y = zyq[idx_y]
        if len(atmp_x):
            idxnn = np.squeeze(np.argmin(np.abs(ztmp_x - z[i])))
            azix_itp[i] = atmp_x[idxnn]
        if len(atmp_y):
            idxnn = np.squeeze(np.argmin(np.abs(ztmp_y - z[i])))
            aziy_itp[i] = atmp_y[idxnn]
            
    dfxnew = pd.DataFrame(data=np.c_[z, azix_itp], columns=['Depth', 'Azimuth'])
    dfynew = pd.DataFrame(data=np.c_[z, aziy_itp], columns=['Depth', 'Azimuth'])

    # Compute accuracy.
    ns = len(z)
    n_pick = len(azix_itp[~np.isnan(azix_itp)])  # Number of auto-picked breakouts.
    n_gt = len(aziy_itp[~np.isnan(aziy_itp)])  # Number of true breakouts.
    n_truepick = 0  # Number of true breakouts in all the auto-picked breakouts.
    n_miss = 0  # Number of true breakouts that are failed to be picked.
    n_neg = len(aziy_itp[np.isnan(aziy_itp)])
    n_pos = len(aziy_itp[~np.isnan(aziy_itp)])
    score_neg = []
    score_pos = []
    azi_diff = []
    azi_acc = []
    for i in range(ns):
        if math.isnan(azix_itp[i]) and math.isnan(aziy_itp[i]):
            score_neg.append(1)
        if math.isnan(azix_itp[i]) is False and math.isnan(aziy_itp[i]):
            score_neg.append(0)
        if math.isnan(azix_itp[i]) and math.isnan(aziy_itp[i]) is False:
            score_pos.append(0)
            n_miss += 1
        if math.isnan(azix_itp[i]) is False and math.isnan(aziy_itp[i]) is False:
            diff = angular_diff(azix_itp[i], aziy_itp[i])
            score_pos.append(1 - diff / 180)
            n_truepick += 1
            azi_diff.append(diff)
            azi_acc.append(1 - diff / 90)
    score_neg = np.array(score_neg)
    score_pos = np.array(score_pos)
    tnr = np.sum(score_neg) / n_neg  # True negative rate.
    accpos = np.sum(score_pos) / n_pos  # Azimuth accuracy of positives.
    # acc = 0.5 * tnr + 0.5 * accpos 
    acc = np.mean(np.array(azi_acc))  # Average accuracy between picked and ground-truth breakout azimuths.
    error = np.mean(np.array(azi_diff))  # Average error between picked and ground-truth breakout azimuths.
    fpr = 1 - n_truepick / n_pick  # False positive rate.
    fnr = n_miss / n_gt  # False negative rate.
    return acc, error, fpr, fnr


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
    """Compute confusion counts on equally-shaped 2D arrays.
    - pred: mask/prob, shape (H, W)
    - gt:   binary mask, shape (H, W)
    """
    if pred.dtype != np.bool_ and pred.dtype != np.uint8 and pred_is_prob is False:
        # if non-bool/non-uint8 but user says it's already binary, coerce
        pred_bin = pred.astype(np.uint8)
    elif pred_is_prob:
        pred_bin = (pred >= thr).astype(np.uint8)
    else:
        pred_bin = pred.astype(np.uint8)

    gt_bin = (gt.astype(np.uint8) > 0).astype(np.uint8)

    if ignore_index is not None:
        valid = (gt != ignore_index)
        if valid.ndim == 2:
            # mask invalid positions by zeroing both pred & gt and counting TN there
            p = pred_bin[valid]
            g = gt_bin[valid]
            # counts in valid area
            TP = int(np.sum((p == 1) & (g == 1)))
            FP = int(np.sum((p == 1) & (g == 0)))
            FN = int(np.sum((p == 0) & (g == 1)))
            TN = int(np.sum((p == 0) & (g == 0)))
            return Confusion(TP, FP, FN, TN)

    # no ignore mask or none left
    TP = int(np.sum((pred_bin == 1) & (gt_bin == 1)))
    FP = int(np.sum((pred_bin == 1) & (gt_bin == 0)))
    FN = int(np.sum((pred_bin == 0) & (gt_bin == 1)))
    TN = int(np.sum((pred_bin == 0) & (gt_bin == 0)))
    return Confusion(TP, FP, FN, TN)


def confusion_blockwise(
    pred: np.ndarray,
    gt: np.ndarray,
    block: Tuple[int, int] = (256, 256),
    *,
    pred_is_prob: bool = False,
    thr: float = 0.5,
    ignore_index: Optional[int] = None,
) -> Confusion:
    """Accumulate confusion counts over (H, W) by tiling without overlap."""
    assert pred.shape == gt.shape, "pred/gt shapes must match"
    H, W = gt.shape
    bh, bw = block

    total = Confusion()
    for y in range(0, H, bh):
        for x in range(0, W, bw):
            sl = np.s_[y:min(y+bh, H), x:min(x+bw, W)]
            c = confusion_from_arrays(
                pred[sl], gt[sl], pred_is_prob=pred_is_prob, thr=thr, ignore_index=ignore_index
            )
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
        "TP": TP, "FP": FP, "FN": FN, "TN": TN,
    }


def evaluate_long_log(
    pred: np.ndarray,
    gt: np.ndarray,
    block: Tuple[int, int] = (256, 256),
    *,
    pred_is_prob: bool = False,
    thr: float = 0.5,
    ignore_index: Optional[int] = None,
) -> dict:
    """Convenience wrapper: blockwise confusion -> global micro metrics.
    Returns a dict with counts and metrics.
    """
    c = confusion_blockwise(
        pred, gt, block=block, pred_is_prob=pred_is_prob, thr=thr, ignore_index=ignore_index
    )
    m = metrics_from_confusion(c)
    return m
