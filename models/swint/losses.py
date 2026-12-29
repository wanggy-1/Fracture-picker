import torch
import torch.nn as nn
import torch.nn.functional as F


# ---------------------------------------------------------------------------
# Same Class Neighbor Penalization (SCNP)
# Valverde et al., "Towards High-Quality Image Segmentation:
# Improving Topology Accuracy by Penalizing Neighbor Pixels", arXiv 2026.
# ---------------------------------------------------------------------------

def apply_scnp(
    logits: torch.Tensor,
    target_1h: torch.Tensor,
    w: int = 3,
) -> torch.Tensor:
    """Apply Same Class Neighbor Penalization to logits.

    For each pixel, replaces its logit with the *worst*-classified same-class
    neighbor logit in a w×w window, forcing the model to fix bad neighbors
    before it can improve any given pixel.  This discourages topology errors
    (structure breakage, isolated false positives) with negligible overhead.

    Args:
        logits:     [B, C, H, W]  unnormalized model output.
        target_1h:  [B, C, H, W]  one-hot ground truth (float).
        w:          Neighborhood window size (odd integer, default 3).
                    Rule of thumb for tubular/crack structures: set w ≈ crack
                    width in pixels.

    Returns:
        scnp_logits: [B, C, H, W]  penalized logits, same shape as input.
    """
    pad = w // 2
    kappa = 9999.0  # large sentinel to mask out cross-class pixels

    # Foreground pixels take the *minimum* foreground-class logit in the window.
    # Background pixels of each class are masked out with +kappa so they are
    # never chosen by the min-pool.
    t1 = -F.max_pool2d(
        -(logits * target_1h + kappa * (1.0 - target_1h)),
        kernel_size=w, stride=1, padding=pad,
    )

    # Background pixels take the *maximum* background-class logit in the window.
    # Foreground pixels of each class are masked out with -kappa.
    t2 = F.max_pool2d(
        logits * (1.0 - target_1h) - kappa * target_1h,
        kernel_size=w, stride=1, padding=pad,
    )

    return t1 * target_1h + t2 * (1.0 - target_1h)


# ---------------------------------------------------------------------------
# Dice loss
# ---------------------------------------------------------------------------

class SoftDiceLoss(nn.Module):
    def __init__(self, smooth: float = 1.0):
        super().__init__()
        self.smooth = smooth

    def forward(self, logits: torch.Tensor, target: torch.Tensor, num_classes: int):
        # logits: [B,C,H,W], target: [B,H,W] int64
        probs = torch.softmax(logits, dim=1)
        target_1h = F.one_hot(target, num_classes=num_classes).permute(0, 3, 1, 2).float()
        dims = (0, 2, 3)
        inter = (probs * target_1h).sum(dims)
        denom = probs.sum(dims) + target_1h.sum(dims)
        dice = (2 * inter + self.smooth) / (denom + self.smooth)
        loss = 1.0 - dice.mean()
        return loss


# ---------------------------------------------------------------------------
# Supervised CEDice loss  (optionally with SCNP)
# ---------------------------------------------------------------------------

class SupervisedLoss(nn.Module):
    """Cross-Entropy + Dice loss with optional SCNP topology regularisation.

    New arguments compared to the original:
        scnp_w (int):
            Neighborhood window size for SCNP.  Set to 0 (default) to disable
            SCNP entirely (behaviour identical to the original SupervisedLoss).
            Typical starting value: 3.  For crack/fracture datasets, tuning to
            approximately the crack width in pixels can further improve results.
        scnp_joint (bool):
            When True, optimises  L(Z̃) + L(Z)  jointly (SCNP-penalised logits
            plus standard logits).  This slightly reduces the convergence delay
            introduced by SCNP and is recommended when training from scratch on
            a new dataset.  Default: False  (optimise L(Z̃) only).
    """

    def __init__(
        self,
        num_classes: int,
        ce_weight: float = 1.0,
        dice_weight: float = 1.0,
        ignore_index: int = -1,
        scnp_w: int = 0,
        scnp_joint: bool = False,
    ):
        super().__init__()
        self.num_classes = num_classes
        self.ce = nn.CrossEntropyLoss(ignore_index=ignore_index)
        self.dice = SoftDiceLoss()
        self.ce_weight = ce_weight
        self.dice_weight = dice_weight
        self.ignore_index = ignore_index

        # SCNP configuration
        self.scnp_w = scnp_w          # 0 = disabled
        self.scnp_joint = scnp_joint  # True  → L(Z̃) + L(Z)

    # ------------------------------------------------------------------
    def _cedice(self, logits: torch.Tensor, target: torch.Tensor):
        """Compute CEDice on the given logits."""
        ce = self.ce(logits, target)
        dice = self.dice(logits, target, self.num_classes)
        return self.ce_weight * ce + self.dice_weight * dice, ce, dice

    # ------------------------------------------------------------------
    def forward(self, logits: torch.Tensor, target: torch.Tensor):
        """
        Args:
            logits: [B, C, H, W]  unnormalized.
            target: [B, H, W]     int64 class indices.

        Returns:
            (total_loss, detail_dict)
        """
        if self.scnp_w > 0:
            # Build one-hot target for SCNP (ignore_index pixels → all-zero row)
            safe_target = target.clone()
            if self.ignore_index >= 0:
                safe_target = safe_target.clamp(min=0)
            target_1h = (
                F.one_hot(safe_target, num_classes=self.num_classes)
                .permute(0, 3, 1, 2)
                .float()
            )
            if self.ignore_index >= 0:
                # zero out one-hot rows that correspond to ignored pixels
                ignore_mask = (target == self.ignore_index).unsqueeze(1)
                target_1h = target_1h.masked_fill(ignore_mask, 0.0)

            scnp_logits = apply_scnp(logits, target_1h, w=self.scnp_w)

            loss_scnp, ce_scnp, dice_scnp = self._cedice(scnp_logits, target)

            if self.scnp_joint:
                # L(Z̃) + L(Z): reduces convergence delay, recommended for
                # new datasets or when fine-tuning a pretrained model.
                loss_std, ce_std, dice_std = self._cedice(logits, target)
                total = loss_scnp + loss_std
                detail = {
                    "ce_scnp": float(ce_scnp.item()),
                    "dice_scnp": float(dice_scnp.item()),
                    "ce_std": float(ce_std.item()),
                    "dice_std": float(dice_std.item()),
                }
            else:
                total = loss_scnp
                detail = {
                    "ce": float(ce_scnp.item()),
                    "dice": float(dice_scnp.item()),
                }
        else:
            # ---- original behaviour (SCNP disabled) ----
            total, detail = self._cedice_legacy(logits, target)

        return total, detail

    def _cedice_legacy(self, logits, target):
        """Original CEDice without SCNP (kept for backward compatibility)."""
        ce = self.ce(logits, target)
        dice = self.dice(logits, target, self.num_classes)
        loss = self.ce_weight * ce + self.dice_weight * dice
        return loss, {"ce": float(ce.item()), "dice": float(dice.item())}


# ---------------------------------------------------------------------------
# Semi-supervised helpers  (unchanged from original; SCNP-aware variant added)
# ---------------------------------------------------------------------------

def pseudo_label_from_teacher(logits: torch.Tensor):
    # logits [B,C,H,W] -> (pl [B,H,W], conf [B,H,W])
    probs = torch.softmax(logits, dim=1)
    conf, pl = probs.max(dim=1)
    return pl, conf


def unsup_ce_loss(
    student_logits: torch.Tensor,
    pseudo: torch.Tensor,
    conf: torch.Tensor,
    conf_thr: float,
    scnp_w: int = 0,
):
    """Unsupervised CE loss on pseudo-labels, with optional SCNP.

    When scnp_w > 0 the student logits are penalised with SCNP using the
    pseudo-label as the target.  Only confident pixels (conf >= conf_thr)
    contribute to both the SCNP transform and the loss.

    Args:
        student_logits: [B, C, H, W]
        pseudo:         [B, H, W]  int64 pseudo-class indices.
        conf:           [B, H, W]  float confidence in [0, 1].
        conf_thr:       Confidence threshold.
        scnp_w:         SCNP window size; 0 = disabled.
    """
    mask = (conf >= conf_thr).float()  # [B, H, W]
    if mask.sum() < 1.0:
        return student_logits.sum() * 0.0  # zero but keeps graph

    if scnp_w > 0:
        num_classes = student_logits.shape[1]
        target_1h = (
            F.one_hot(pseudo.clamp(min=0), num_classes=num_classes)
            .permute(0, 3, 1, 2)
            .float()
        )
        # Only penalise confident pixels; zero out one-hot for unconfident ones
        target_1h = target_1h * mask.unsqueeze(1)
        student_logits = apply_scnp(student_logits, target_1h, w=scnp_w)

    loss = F.cross_entropy(student_logits, pseudo, reduction="none")  # [B,H,W]
    loss = (loss * mask).sum() / (mask.sum() + 1e-6)
    return loss
