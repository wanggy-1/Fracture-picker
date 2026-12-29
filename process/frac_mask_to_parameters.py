"""
Compute parameters of natural fractures and drilling-induced tensile fractures (DITFs)
from a triclass fracture mask.

Mask definition
---------------
0 : background
1 : natural fracture (NF)
2 : drilling-induced tensile fracture (DITF)

Inputs
------
1. Triclass fracture mask (CSV or NPZ)
2. Borehole diameter (mm)

Outputs
-------
Four CSV files are saved for each mask file:
1. Natural fracture detailed parameters
2. DITF detailed parameters
3. Natural fracture parameters for FracturePicker software
4. DITF parameters for FracturePicker software

Notes
-----
- This script keeps class 1 and class 2 separate. It does NOT merge them.
- Width is an apparent mask width measured on the unwrapped borehole image, not the true
  physical fracture aperture.
- Connected components are treated with azimuth wrap-around, so one fracture crossing the
  0/360° boundary is still considered one instance.
- Natural-fracture confidence is based on:
    (1) azimuth span,
    (2) sine-fit similarity.
- DITF confidence is based on:
    (1) depth span,
    (2) azimuthal symmetry to an opposite DITF (~180° apart).

Performance-optimised version
-----------------------------
- Bounding-box cropping: skeletonize, EDT, and roll operate on small local patches instead
  of full-size H×W arrays.  For 10 000 cracks on a 10 000×720 image this reduces per-crack
  memory from ~7 MB to a few KB.
- Vectorised label remapping (pure NumPy, no Python pixel loop).
- Vectorised DITF pair search (NumPy broadcasting, O(N) instead of O(N²) per component).
- Optional multiprocessing for the per-crack loop.
- Vectorised nearest_col_from_angle.

© Copyright 2026, Guangyu Wang. All rights reserved.
"""

import math
import os
import sys
import time
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from scipy.ndimage import distance_transform_edt, find_objects, label as ndi_label
from skimage.morphology import skeletonize

_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
if _THIS_DIR not in sys.path:
    sys.path.append(_THIS_DIR)

sys.path.append("..")
import utils.imglogio as ilio


# =============================================================================
# User settings
# =============================================================================
# Dataset
borehole = "borehole_a"
# Borehole diameter (mm)
borehole_diam = 96
# Optional minimum NF azimuth span. Set to None to disable hard filtering.
min_nf_azimuth_span_deg = 45
# Optional minimum DITF depth span (metres). Set to None to disable hard filtering.
min_ditf_depth_span_m = 0.1

# Fracture mask file paths.
fp_mask_list = [
    f'base_dir/dataset/outputs/fracpick/{borehole}/unet/mask.npz', 
    f'base_dir/dataset/outputs/fracpick/{borehole}/dinov3/mask.npz',  
    f'base_dir/dataset/outputs/fracpick/{borehole}/yolov8/mask.npz', 
    f'base_dir/dataset/outputs/fracpick/{borehole}/swint/mask.npz'
    ]

if min_nf_azimuth_span_deg is not None:
    nf_file_name = f"NF-min{min_nf_azimuth_span_deg}deg"
else:
    nf_file_name = "NF"

if min_ditf_depth_span_m is not None:
    ditf_file_name = f"DITF-min{min_ditf_depth_span_m}m"
else:
    ditf_file_name = "DITF"
    
# Output CSV file paths.
# FracturePicker software-compatible files (two-row header: names, then units).
fp_nf_software_csv_list = [os.path.dirname(path) + f"/{nf_file_name}.csv" for path in fp_mask_list]
fp_ditf_software_csv_list = [os.path.dirname(path) + f"/{ditf_file_name}.csv" for path in fp_mask_list]

# These existing files retain the full set of detailed parameters.
fp_nf_csv_list = [os.path.dirname(path) + f"/{nf_file_name}-full_param.csv" for path in fp_mask_list]
fp_ditf_csv_list = [os.path.dirname(path) + f"/{ditf_file_name}-full_param.csv" for path in fp_mask_list]

# Borehole diameters (mm).
diam_list = [borehole_diam] * len(fp_mask_list)

# Component filters.
min_pixels_nf = 16
min_pixels_ditf = 16

# Confidence-score settings.
# DITF depth-span hard threshold (metres).
# DITFs with depth_span >= this value receive a depth-span score of 1.0;
# shorter DITFs are scored linearly: score = depth_span / Ditf_depth_span_ref_m.
Ditf_depth_span_ref_m = 1.0

# Parallelism: number of worker processes.  Set to 1 to disable multiprocessing.
n_workers = 1


# =============================================================================
# Helper functions
# =============================================================================


def _as_python_scalar(x):
    if isinstance(x, np.ndarray) and x.ndim == 0:
        return x.item()
    return x



def normalize_unit_string(unit) -> str:
    unit = _as_python_scalar(unit)
    if unit is None:
        return ""
    if isinstance(unit, bytes):
        unit = unit.decode("utf-8", errors="ignore")
    return str(unit).strip()



def depth_to_meter(z: np.ndarray, unit: str) -> Tuple[np.ndarray, float]:
    """
    Convert measured depth to meters.
    Returns:
        z_m : depth in meters
        fac : z_m = z * fac
    """
    u = normalize_unit_string(unit).lower()
    if u in {"m", "meter", "meters", "metre", "metres"}:
        fac = 1.0
    elif u in {"ft", "foot", "feet"}:
        fac = 0.3048
    else:
        # Fall back to meter if unit is unknown.
        fac = 1.0
    return z.astype(np.float64) * fac, fac



def meter_to_depth(z_m: np.ndarray | float, fac: float):
    return np.asarray(z_m) / fac


def software_csv_units(depth_fac: float) -> Tuple[str, str]:
    """Return FracturePicker depth and aperture units for the loaded image."""
    if math.isclose(depth_fac, 0.3048, rel_tol=0.0, abs_tol=1e-12):
        return "ft", "in"
    return "m", "mm"


def ditf_software_geometry(
    depth_span_value: float,
    tilt_deg: float,
    depth_fac: float,
    diam_m: float,
) -> Tuple[float, float]:
    """Return centreline length (depth unit) and azimuth span (degrees)."""
    tilt_rad = math.radians(abs(float(tilt_deg)))
    cos_tilt = math.cos(tilt_rad)
    if not np.isfinite(cos_tilt) or cos_tilt <= 1e-12:
        return np.nan, np.nan

    depth_span_m = abs(float(depth_span_value)) * depth_fac
    length_m = depth_span_m / cos_tilt
    radius_m = 0.5 * diam_m
    azimuth_span_deg = math.degrees(length_m * math.sin(tilt_rad) / radius_m)
    return float(length_m / depth_fac), float(azimuth_span_deg)






def load_imglog(path: str):
    if path is None:
        raise ValueError("Input path is None.")

    if path.endswith(".npz"):
        xzip = ilio.read_npz(path)
        data = np.asarray(xzip["data"])
        z = np.asarray(xzip["depth"]) if "depth" in xzip else None
        p = np.asarray(xzip["azimuth"]) if "azimuth" in xzip else None
        depth_unit = normalize_unit_string(xzip.get("depth_unit", ""))
    elif path.endswith(".csv"):
        data, z, p, units = ilio.read_csv(path)
        depth_unit = normalize_unit_string(units.get("z", ""))
    else:
        raise ValueError(f"Unsupported file format: {path}")

    if z is None or p is None:
        raise ValueError(f"File must contain depth and azimuth arrays: {path}")

    return np.asarray(data), np.asarray(z), np.asarray(p), depth_unit



def unwrap_angles_deg(angles_deg: np.ndarray, center_deg: float) -> np.ndarray:
    """Map angles to a continuous interval centered on center_deg."""
    delta = (angles_deg - center_deg + 180.0) % 360.0 - 180.0
    return center_deg + delta



def nearest_col_from_angle(azimuth: np.ndarray, angle_deg: float) -> int:
    # Vectorised version — avoids Python-level loop over azimuth array.
    diff = np.abs((azimuth - angle_deg) % 360.0)
    diff = np.minimum(diff, 360.0 - diff)
    return int(np.argmin(diff))



def circular_cover_from_cols(cols: np.ndarray, azimuth: np.ndarray) -> Dict[str, float]:
    """
    Minimal circular arc that covers all azimuth samples in the component.
    Returns start/end/center/span in degrees.
    """
    cols = np.unique(cols.astype(int))
    ang = np.mod(azimuth[cols].astype(np.float64), 360.0)
    ang.sort()

    if len(ang) == 0:
        return {
            "start_deg": np.nan,
            "end_deg": np.nan,
            "center_deg": np.nan,
            "span_deg": np.nan,
        }
    if len(ang) == 1:
        a = float(ang[0])
        return {
            "start_deg": a,
            "end_deg": a,
            "center_deg": a,
            "span_deg": 0.0,
        }

    diffs = np.diff(ang)
    wrap_gap = (ang[0] + 360.0) - ang[-1]
    gaps = np.r_[diffs, wrap_gap]
    idx_gap = int(np.argmax(gaps))

    start = float(ang[(idx_gap + 1) % len(ang)])
    end = float(ang[idx_gap])
    span = float(360.0 - gaps[idx_gap])
    center = (start + 0.5 * span) % 360.0

    return {
        "start_deg": start,
        "end_deg": end,
        "center_deg": center,
        "span_deg": span,
    }


class UnionFind:
    def __init__(self, n: int):
        self.parent = np.arange(n + 1, dtype=int)

    def find(self, x: int) -> int:
        p = self.parent[x]
        while p != self.parent[p]:
            self.parent[p] = self.parent[self.parent[p]]
            p = self.parent[p]
        self.parent[x] = p
        return p

    def union(self, a: int, b: int):
        ra = self.find(a)
        rb = self.find(b)
        if ra != rb:
            self.parent[rb] = ra



def label_wrap(binary: np.ndarray) -> Tuple[np.ndarray, int]:
    """
    8-connected component labeling with wrap-around only along azimuth (width) axis.
    Optimised: vectorised remap replaces the per-pixel Python loop.
    """
    structure = np.ones((3, 3), dtype=np.uint8)
    labels, nlab = ndi_label(binary.astype(np.uint8), structure=structure)
    if nlab == 0:
        return labels.astype(np.int32), 0

    uf = UnionFind(nlab)
    H, W = binary.shape

    if W > 1:
        for r in range(H):
            if not binary[r, 0]:
                continue
            for rr in (r - 1, r, r + 1):
                if 0 <= rr < H and binary[rr, W - 1]:
                    a = int(labels[r, 0])
                    b = int(labels[rr, W - 1])
                    if a > 0 and b > 0:
                        uf.union(a, b)

    # --- Vectorised remap (replaces per-pixel Python loop) ---
    # Build a lookup table: old_label -> root
    roots = np.empty(nlab + 1, dtype=np.int32)
    roots[0] = 0
    for i in range(1, nlab + 1):
        roots[i] = uf.find(i)

    # Map roots to consecutive IDs
    unique_roots, inverse = np.unique(roots[1:], return_inverse=True)
    # inverse is 0-based; shift to 1-based
    remap_table = np.zeros(nlab + 1, dtype=np.int32)
    remap_table[1:] = inverse + 1

    # Apply lookup in one vectorised operation
    out = remap_table[labels]
    n_out = int(len(unique_roots))

    return out, n_out



def _handle_wrap_component(labels: np.ndarray, cid: int, H: int, W: int):
    """
    For a component that wraps around the azimuth boundary, extract its mask
    by rolling the labels array so that the component is contiguous, then return
    the local bbox mask together with the roll shift and bbox slice.

    Returns (local_mask, row_slice_in_original, col_offset_original, shift, local_W)
    where col_offset_original lets us map local columns back to original columns.
    """
    comp_full = (labels == cid)
    cols_present = np.where(comp_full.any(axis=0))[0]
    if len(cols_present) == 0:
        return None

    # Find the largest gap in column indices to determine optimal roll
    cols_sorted = np.sort(cols_present)
    diffs = np.diff(cols_sorted)
    # Include the wrap-around gap
    wrap_gap = (cols_sorted[0] + W) - cols_sorted[-1]
    all_gaps = np.r_[diffs, wrap_gap]
    max_gap_idx = int(np.argmax(all_gaps))

    if max_gap_idx < len(diffs):
        # The largest gap is internal — roll to make component contiguous
        gap_right_col = cols_sorted[max_gap_idx + 1]
        shift = W // 2 - gap_right_col
    else:
        # Largest gap is the wrap-around gap — component is already contiguous
        shift = 0

    if shift != 0:
        rolled = np.roll(comp_full, shift=shift, axis=1)
    else:
        rolled = comp_full

    rows_any = np.where(rolled.any(axis=1))[0]
    cols_any = np.where(rolled.any(axis=0))[0]
    r0, r1 = int(rows_any[0]), int(rows_any[-1]) + 1
    c0, c1 = int(cols_any[0]), int(cols_any[-1]) + 1
    # Pad by 1 for EDT boundary
    r0p = max(r0 - 1, 0)
    r1p = min(r1 + 1, H)
    c0p = max(c0 - 1, 0)
    c1p = min(c1 + 1, W)

    local_mask = rolled[r0p:r1p, c0p:c1p]
    return local_mask, slice(r0p, r1p), c0p, shift



def get_skeleton(mask: np.ndarray) -> np.ndarray:
    if not mask.any():
        return np.zeros_like(mask, dtype=bool)
    skel = skeletonize(mask.astype(bool))
    if not skel.any():
        skel = mask.astype(bool)
    return skel



def robust_width_mm(component_mask: np.ndarray, skeleton: np.ndarray, dz_m: float, arc_step_m: float) -> float:
    """
    Apparent mask width on the unwrapped cylinder image.
    Width = 2 * median(distance-to-boundary along skeleton), in mm.
    Operates on a local (bbox-cropped) mask — much faster than full-size.
    """
    if not component_mask.any():
        return np.nan
    dist = distance_transform_edt(component_mask.astype(bool), sampling=(dz_m, arc_step_m))
    vals = dist[skeleton.astype(bool)]
    if vals.size == 0:
        vals = dist[component_mask.astype(bool)]
    if vals.size == 0:
        return np.nan
    return float(2.0 * np.nanmedian(vals) * 1000.0)



def line_dip_from_points(z_m: np.ndarray, s_m: np.ndarray, center_azimuth_deg: float = 0.0, diam_m: float = 1.0) -> Dict[str, float]:
    """
    Tilt of a DITF trace on the unwrapped cylinder image.

    Parameters
    ----------
    z_m : depth coordinates of skeleton points (metres)
    s_m : arc-length coordinates of skeleton points (metres), centred on the component
    center_azimuth_deg : azimuthal centre of the DITF (degrees, unused but kept for
                         API compatibility)
    diam_m : borehole diameter (metres, unused but kept for API compatibility)

    Returns
    -------
    dict with 'tilt_deg':
        Angle from vertical (0° = perfectly vertical).
        Positive  → DITF leans left  (azimuth decreases with depth, ds < 0).
        Negative  → DITF leans right (azimuth increases with depth, ds > 0).
        The sign is determined from the arc-length component of the principal
        eigenvector after orienting it so that dz > 0 (pointing downward).
        Arc-length s_m is defined along increasing azimuth, so ds > 0 means
        rightward lean. Wrap-around is handled implicitly because s_m is a
        continuous coordinate computed from rolled (contiguous) columns.
    """
    out = {"tilt_deg": np.nan}
    if len(z_m) < 2:
        return out
    pts = np.c_[s_m, z_m].astype(np.float64)
    pts -= pts.mean(axis=0, keepdims=True)
    cov = np.cov(pts.T)
    vals, vecs = np.linalg.eigh(cov)
    v = vecs[:, np.argmax(vals)]  # principal direction: (ds, dz)

    # Orient so that dz > 0 (downward along depth axis)
    if v[1] < 0:
        v = -v

    # Tilt magnitude: angle between the trace and the vertical (dz) axis
    tilt_magnitude = math.degrees(math.atan2(abs(v[0]), abs(v[1]) + 1e-12))

    # Sign convention: ds > 0 → azimuth increases with depth → leans right → negative tilt
    #                  ds < 0 → azimuth decreases with depth → leans left  → positive tilt
    tilt_deg = math.copysign(tilt_magnitude, -v[0])

    out["tilt_deg"] = float(tilt_deg)
    return out


def sine_fit_orientation(xs_rad: np.ndarray, zs_m: np.ndarray, diam_m: float) -> Dict[str, float]:
    """
    Fit z = a*sin(x) + b*cos(x) + D = A*sin(x + C) + D.
    Returns NF orientation and sine-fit diagnostics.
    """
    out = {
        "depth_m": np.nan,
        "dip_deg": np.nan,
        "dip_azimuth_deg": np.nan,
        "amplitude_m": np.nan,
        "phase_rad": np.nan,
        "rmse_m": np.nan,
        "fit_similarity": 0.0,
    }

    if len(xs_rad) < 3:
        return out

    G = np.c_[np.sin(xs_rad), np.cos(xs_rad), np.ones_like(xs_rad)]
    try:
        coef, _, _, _ = np.linalg.lstsq(G, zs_m, rcond=None)
    except Exception:
        return out

    a, b, d0 = coef
    amp = float(np.hypot(a, b))
    phase = float(np.arctan2(b, a))
    z_pred = G @ coef
    rmse = float(np.sqrt(np.mean((zs_m - z_pred) ** 2)))
    z_span = float(np.ptp(zs_m)) if len(zs_m) > 1 else 0.0
    scale = max(0.25 * z_span, 2e-3)
    fit_similarity = float(np.exp(- (rmse / scale) ** 2))

    dip = math.degrees(math.atan(2.0 * abs(amp) / diam_m))
    dip_azi = math.degrees((math.pi / 2.0 - phase) % (2.0 * math.pi))

    out.update({
        "depth_m": float(d0),
        "dip_deg": float(dip),
        "dip_azimuth_deg": float(dip_azi),
        "amplitude_m": amp,
        "phase_rad": phase,
        "rmse_m": rmse,
        "fit_similarity": fit_similarity,
    })
    return out


@dataclass
class NFRecord:
    component_id: int
    depth_value: float
    depth_start_value: float
    depth_end_value: float
    dip_deg: float
    dip_azimuth_deg: float
    azimuth_start_deg: float
    azimuth_end_deg: float
    azimuth_span_deg: float
    depth_span_value: float
    width_mm: float
    n_pixels: int
    n_skeleton_pixels: int
    sine_fit_similarity: float
    azimuth_span_score: float
    confidence: float



@dataclass
class DITFRecord:
    component_id: int
    center_depth_value: float
    depth_start_value: float
    depth_end_value: float
    center_azimuth_deg: float
    azimuth_start_deg: float
    azimuth_end_deg: float
    azimuth_span_deg: float
    tilt_deg: float
    depth_span_value: float
    width_mm: float
    n_pixels: int
    n_skeleton_pixels: int
    pair_component_id: int
    pair_center_azimuth_deg: float
    opposite_azimuth_error_deg: float
    pair_depth_overlap_ratio: float
    symmetry_score: float
    depth_span_score: float
    confidence: float



def score_natural_fractures(rows: List[Dict]) -> List[NFRecord]:
    if len(rows) == 0:
        return []

    out = []
    for r in rows:
        span_score = float(np.clip(r["azimuth_span_deg"] / 360.0, 0.0, 1.0))
        fit_score = float(np.clip(r["sine_fit_similarity"], 0.0, 1.0))
        conf = 0.70 * span_score + 0.30 * fit_score
        out.append(
            NFRecord(
                component_id=r["component_id"],
                depth_value=r["depth_value"],
                depth_start_value=r["zmin_value"],
                depth_end_value=r["zmax_value"],
                dip_deg=r["dip_deg"],
                dip_azimuth_deg=r["dip_azimuth_deg"],
                azimuth_start_deg=r["azimuth_start_deg"],
                azimuth_end_deg=r["azimuth_end_deg"],
                azimuth_span_deg=r["azimuth_span_deg"],
                depth_span_value=r["depth_span_value"],
                width_mm=r["width_mm"],
                n_pixels=r["n_pixels"],
                n_skeleton_pixels=r["n_skeleton_pixels"],
                sine_fit_similarity=fit_score,
                azimuth_span_score=span_score,
                confidence=float(np.clip(conf, 0.0, 1.0)),
            )
        )
    return out



def _azimuth_symmetry_score(opp_err: np.ndarray) -> np.ndarray:
    """
    Piecewise-linear azimuth symmetry score.

    opp_err = |180° - azimuth_difference|, i.e. deviation from perfect opposition.
        0°  -> 1.0  (perfect 180° symmetry)
       30°  -> 0.9
       90°  -> 0.0
      >90°  -> 0.0

    Two segments:
        [0, 30]:  score = 1.0 - 0.1/30 * opp_err  =  1.0 - opp_err/300
        [30, 90]: score = 0.9 - 0.9/60 * (opp_err - 30)  =  0.9 - (opp_err - 30) * 0.015
    """
    score = np.where(
        opp_err <= 30.0,
        1.0 - opp_err / 300.0,
        0.9 - (opp_err - 30.0) * 0.015,
    )
    return np.clip(score, 0.0, 1.0)



def score_ditfs(rows: List[Dict]) -> List[DITFRecord]:
    """
    Vectorised DITF pair search and scoring.

    Symmetry scoring logic:
      1. A candidate pair must have depth overlap > 0 (i.e. they coexist in the
         same depth interval).  If no such pair exists, symmetry_score = 0.
      2. If a depth-overlapping pair exists, symmetry_score is computed as:
            0.50 * azimuth_symmetry  +  0.50 * depth_overlap_ratio
         where azimuth_symmetry uses a piecewise-linear curve:
            0° deviation  -> 1.0
           30° deviation  -> 0.9
           90° deviation  -> 0.0
    """
    if len(rows) == 0:
        return []

    depth_ref = max(float(Ditf_depth_span_ref_m), 1e-12)

    n = len(rows)
    centers = np.array([r["center_azimuth_deg"] for r in rows], dtype=np.float64)
    zmins = np.array([r["zmin_value"] for r in rows], dtype=np.float64)
    zmaxs = np.array([r["zmax_value"] for r in rows], dtype=np.float64)
    cids = np.array([r["component_id"] for r in rows], dtype=np.int32)

    # Azimuth difference matrix (N×N) — vectorised
    diff = np.abs((centers[:, None] - centers[None, :]) % 360.0)
    diff = np.minimum(diff, 360.0 - diff)
    opp_err = np.abs(180.0 - diff)
    azi_sym = _azimuth_symmetry_score(opp_err)

    # Depth overlap matrix (N×N) — vectorised
    lo = np.maximum(zmins[:, None], zmins[None, :])
    hi = np.minimum(zmaxs[:, None], zmaxs[None, :])
    inter = np.clip(hi - lo, 0.0, None)
    span_i = zmaxs[:, None] - zmins[:, None]
    span_j = zmaxs[None, :] - zmins[None, :]
    base = np.maximum(np.abs(span_i), np.abs(span_j))
    base = np.maximum(base, 1e-12)
    dep_overlap = inter / base

    # Requirement: pair must have depth overlap > 0 to be considered.
    has_depth_overlap = (inter > 0)

    # Combined symmetry score (N×N): 50% azimuth symmetry + 50% depth overlap
    sym = 0.50 * azi_sym + 0.50 * dep_overlap
    # Zero out pairs with no depth overlap — they are not in the same depth interval
    sym = np.where(has_depth_overlap, sym, 0.0)
    # Exclude self-pairing
    np.fill_diagonal(sym, -1.0)

    # Best pair for each component
    best_j = np.argmax(sym, axis=1)
    best_sym = sym[np.arange(n), best_j]

    out = []
    for i, r in enumerate(rows):
        j = int(best_j[i])
        s = float(best_sym[i])
        if s <= 0:
            p = {
                "pair_component_id": -1,
                "pair_center_azimuth_deg": np.nan,
                "opposite_azimuth_error_deg": 180.0,
                "pair_depth_overlap_ratio": 0.0,
                "symmetry_score": 0.0,
            }
        else:
            p = {
                "pair_component_id": int(cids[j]),
                "pair_center_azimuth_deg": float(centers[j]),
                "opposite_azimuth_error_deg": float(opp_err[i, j]),
                "pair_depth_overlap_ratio": float(dep_overlap[i, j]),
                "symmetry_score": s,
            }

        depth_score = float(np.clip(r["depth_span_value"] / depth_ref, 0.0, 1.0))
        sym_score = float(np.clip(p["symmetry_score"], 0.0, 1.0))
        conf = 0.30 * depth_score + 0.70 * sym_score
        out.append(
            DITFRecord(
                component_id=r["component_id"],
                center_depth_value=r["center_depth_value"],
                depth_start_value=r["zmin_value"],
                depth_end_value=r["zmax_value"],
                center_azimuth_deg=r["center_azimuth_deg"],
                azimuth_start_deg=r["azimuth_start_deg"],
                azimuth_end_deg=r["azimuth_end_deg"],
                azimuth_span_deg=r["azimuth_span_deg"],
                tilt_deg=r["tilt_deg"],
                depth_span_value=r["depth_span_value"],
                width_mm=r["width_mm"],
                n_pixels=r["n_pixels"],
                n_skeleton_pixels=r["n_skeleton_pixels"],
                pair_component_id=int(p["pair_component_id"]),
                pair_center_azimuth_deg=float(p["pair_center_azimuth_deg"]),
                opposite_azimuth_error_deg=float(p["opposite_azimuth_error_deg"]),
                pair_depth_overlap_ratio=float(p["pair_depth_overlap_ratio"]),
                symmetry_score=sym_score,
                depth_span_score=depth_score,
                confidence=float(np.clip(conf, 0.0, 1.0)),
            )
        )
    return out


# =============================================================================
# Per-component processing (bbox-optimised)
# =============================================================================


def _process_nf_component(
    cid: int,
    labels: np.ndarray,
    z: np.ndarray,
    z_m: np.ndarray,
    azimuth: np.ndarray,
    depth_fac: float,
    dz_m: float,
    arc_step_m: float,
    diam_m: float,
    W: int,
    H: int,
    sl: Tuple[slice, slice],
) -> Optional[Dict]:
    """
    Process a single NF component using bbox-cropped arrays.
    """
    local_mask_full = (labels[sl] == cid)
    n_pix = int(local_mask_full.sum())
    if n_pix < min_pixels_nf:
        return None

    # Row/col indices in the original image coordinate system
    local_idx = np.argwhere(local_mask_full)
    rows_orig = local_idx[:, 0] + sl[0].start
    cols_orig = local_idx[:, 1] + sl[1].start

    cover = circular_cover_from_cols(cols_orig, azimuth)
    if min_nf_azimuth_span_deg is not None and cover["span_deg"] < min_nf_azimuth_span_deg:
        return None

    # Check if the component wraps around the azimuth boundary.
    # If so, we need the full-width approach for this component.
    wraps = (sl[1].start == 0 and sl[1].stop == W) or \
            (int(cols_orig.min()) == 0 and int(cols_orig.max()) == W - 1)

    if wraps:
        # Component wraps around — need roll on a local-rolled mask
        result = _handle_wrap_component(labels, cid, H, W)
        if result is None:
            return None
        local_mask_rolled, row_sl, col_offset, shift = result
    else:
        # Non-wrapping: roll within local bbox
        center_col = nearest_col_from_angle(azimuth, cover["center_deg"])
        # For non-wrapping components, center_col is within the bbox col range
        local_center_col = center_col - sl[1].start
        local_W = sl[1].stop - sl[1].start
        local_shift = int(local_W // 2 - local_center_col)
        local_mask_rolled = np.roll(local_mask_full, shift=local_shift, axis=1)
        row_sl = sl[0]
        col_offset = sl[1].start
        shift = local_shift  # in local coordinates

    skel_rolled = get_skeleton(local_mask_rolled)

    skel_idx = np.argwhere(skel_rolled)
    n_skel = int(len(skel_idx))
    if n_skel == 0:
        skel_idx = np.argwhere(local_mask_rolled)
        n_skel = int(len(skel_idx))

    # Map skeleton rows back to original image rows
    sk_rows_orig = skel_idx[:, 0] + row_sl.start
    sk_cols_local_rolled = skel_idx[:, 1]

    if wraps:
        # For wrapped components, shift is in full-image coordinates
        sk_cols_orig = (sk_cols_local_rolled + col_offset - shift) % W
    else:
        # For non-wrapping, undo local roll then add bbox offset
        sk_cols_in_bbox = (sk_cols_local_rolled - shift) % (sl[1].stop - sl[1].start)
        sk_cols_orig = sk_cols_in_bbox + sl[1].start

    center_deg = cover["center_deg"]
    x_deg = unwrap_angles_deg(azimuth[sk_cols_orig], center_deg)
    x_rad = np.deg2rad(x_deg)
    z_fit_m = z_m[sk_rows_orig]
    fit = sine_fit_orientation(x_rad, z_fit_m, diam_m=diam_m)

    depth_value = float(meter_to_depth(fit["depth_m"], depth_fac)) if np.isfinite(fit["depth_m"]) else float(np.mean(z[rows_orig]))

    # Width computation on local bbox (the key optimisation)
    width_mm = robust_width_mm(local_mask_rolled, skel_rolled, dz_m=dz_m, arc_step_m=arc_step_m)

    depth_span_value = float(np.ptp(z[rows_orig])) if len(rows_orig) > 1 else 0.0
    zmin_val = float(np.min(z[rows_orig]))
    zmax_val = float(np.max(z[rows_orig]))

    return {
        "component_id": cid,
        "depth_value": depth_value,
        "zmin_value": zmin_val,
        "zmax_value": zmax_val,
        "dip_deg": fit["dip_deg"],
        "dip_azimuth_deg": fit["dip_azimuth_deg"],
        "azimuth_start_deg": cover["start_deg"],
        "azimuth_end_deg": cover["end_deg"],
        "azimuth_span_deg": cover["span_deg"],
        "depth_span_value": depth_span_value,
        "width_mm": width_mm,
        "n_pixels": n_pix,
        "n_skeleton_pixels": n_skel,
        "sine_fit_similarity": fit["fit_similarity"],
    }



def _process_ditf_component(
    cid: int,
    labels: np.ndarray,
    z: np.ndarray,
    z_m: np.ndarray,
    azimuth: np.ndarray,
    dz_m: float,
    arc_step_m: float,
    diam_m: float,
    W: int,
    H: int,
    sl: Tuple[slice, slice],
) -> Optional[Dict]:
    """
    Process a single DITF component using bbox-cropped arrays.
    """
    local_mask_full = (labels[sl] == cid)
    n_pix = int(local_mask_full.sum())
    if n_pix < min_pixels_ditf:
        return None

    local_idx = np.argwhere(local_mask_full)
    rows_orig = local_idx[:, 0] + sl[0].start
    cols_orig = local_idx[:, 1] + sl[1].start

    depth_span_m = float(np.ptp(z_m[rows_orig])) if len(rows_orig) > 1 else 0.0
    if min_ditf_depth_span_m is not None and depth_span_m < min_ditf_depth_span_m:
        return None

    cover = circular_cover_from_cols(cols_orig, azimuth)

    # Check wrap-around
    wraps = (sl[1].start == 0 and sl[1].stop == W) or \
            (int(cols_orig.min()) == 0 and int(cols_orig.max()) == W - 1)

    if wraps:
        result = _handle_wrap_component(labels, cid, H, W)
        if result is None:
            return None
        local_mask_rolled, row_sl, col_offset, shift = result
    else:
        center_col = nearest_col_from_angle(azimuth, cover["center_deg"])
        local_center_col = center_col - sl[1].start
        local_W = sl[1].stop - sl[1].start
        local_shift = int(local_W // 2 - local_center_col)
        local_mask_rolled = np.roll(local_mask_full, shift=local_shift, axis=1)
        row_sl = sl[0]
        col_offset = sl[1].start
        shift = local_shift

    skel_rolled = get_skeleton(local_mask_rolled)

    skel_idx = np.argwhere(skel_rolled)
    if len(skel_idx) == 0:
        skel_idx = np.argwhere(local_mask_rolled)
    n_skel = int(len(skel_idx))

    sk_rows_orig = skel_idx[:, 0] + row_sl.start
    sk_cols_rolled = skel_idx[:, 1]

    # Arc coordinates — use rolled columns directly (centred on component)
    s_m = (sk_cols_rolled.astype(np.float64) - np.mean(sk_cols_rolled)) * arc_step_m
    z_pts_m = z_m[sk_rows_orig]
    dip_result = line_dip_from_points(z_pts_m, s_m, center_azimuth_deg=cover["center_deg"], diam_m=diam_m)

    zmin_val = float(np.min(z[rows_orig]))
    zmax_val = float(np.max(z[rows_orig]))
    center_depth_value = 0.5 * (zmin_val + zmax_val)
    depth_span_value = float(zmax_val - zmin_val)

    width_mm = robust_width_mm(local_mask_rolled, skel_rolled, dz_m=dz_m, arc_step_m=arc_step_m)

    return {
        "component_id": cid,
        "center_depth_value": center_depth_value,
        "center_azimuth_deg": cover["center_deg"],
        "azimuth_start_deg": cover["start_deg"],
        "azimuth_end_deg": cover["end_deg"],
        "azimuth_span_deg": cover["span_deg"],
        "tilt_deg": dip_result["tilt_deg"],
        "depth_span_value": depth_span_value,
        "width_mm": width_mm,
        "n_pixels": n_pix,
        "n_skeleton_pixels": n_skel,
        "zmin_value": zmin_val,
        "zmax_value": zmax_val,
    }


# =============================================================================
# Main processing
# =============================================================================


def process_one_file(
    fp_mask: str,
    fp_nf_csv: str,
    fp_ditf_csv: str,
    diam_mm: float,
    fp_nf_software_csv: Optional[str] = None,
    fp_ditf_software_csv: Optional[str] = None,
):
    print(f"Fracture mask file path: {fp_mask}")

    if fp_nf_software_csv is None:
        fp_nf_software_csv = os.path.splitext(fp_nf_csv)[0] + "_software.csv"
    if fp_ditf_software_csv is None:
        fp_ditf_software_csv = os.path.splitext(fp_ditf_csv)[0] + "_software.csv"

    mask, z, azimuth, depth_unit = load_imglog(fp_mask)

    mask = np.asarray(mask).astype(np.uint8)

    if mask.ndim != 2:
        raise ValueError("Mask must be a 2D array.")
    if np.any((mask < 0) | (mask > 2)):
        raise ValueError("Mask labels must be 0, 1, or 2.")

    z = np.asarray(z).astype(np.float64)
    azimuth = np.asarray(azimuth).astype(np.float64)
    z_m, depth_fac = depth_to_meter(z, depth_unit)

    if len(z_m) > 1:
        dz_m = float(np.nanmedian(np.abs(np.diff(z_m))))
    else:
        dz_m = 1e-3
    dz_m = max(dz_m, 1e-6)

    diam_m = float(diam_mm) * 0.001
    H, W = mask.shape
    arc_step_m = math.pi * diam_m / W
    software_depth_unit, software_aperture_unit = software_csv_units(depth_fac)

    # -------------------------------------------------------------------------
    # Natural fractures
    # -------------------------------------------------------------------------
    t0 = time.time()
    nf_binary = (mask == 1)
    labels_nf, n_nf = label_wrap(nf_binary)
    print(f"Number of NF instances before filtering: {n_nf}")

    # Use find_objects to get bounding boxes — O(n_labels) memory, not O(n_labels × H × W)
    slices_nf = find_objects(labels_nf)

    nf_rows = []
    for i, sl in enumerate(slices_nf):
        cid = i + 1
        if sl is None:
            continue
        result = _process_nf_component(
            cid=cid,
            labels=labels_nf,
            z=z,
            z_m=z_m,
            azimuth=azimuth,
            depth_fac=depth_fac,
            dz_m=dz_m,
            arc_step_m=arc_step_m,
            diam_m=diam_m,
            W=W,
            H=H,
            sl=sl,
        )
        if result is not None:
            nf_rows.append(result)

    nf_records = score_natural_fractures(nf_rows)
    nf_df = pd.DataFrame([
        {
            "Component ID": r.component_id, 
            f"Depth ({depth_unit if depth_unit else 'm'})": r.depth_value,
            "Dip azimuth (deg)": r.dip_azimuth_deg, 
            "Dip (deg)": r.dip_deg, 
            "Width (mm)": r.width_mm, 
            "Confidence": r.confidence,
            f"Depth start ({depth_unit if depth_unit else 'm'})": r.depth_start_value,
            f"Depth end ({depth_unit if depth_unit else 'm'})": r.depth_end_value,
            "Azimuth start (deg)": r.azimuth_start_deg,
            "Azimuth end (deg)": r.azimuth_end_deg,
            "Azimuth span (deg)": r.azimuth_span_deg,
            f"Depth span ({depth_unit if depth_unit else 'm'})": r.depth_span_value,
            "Pixel count": r.n_pixels,
            "Skeleton pixel count": r.n_skeleton_pixels,
            "Sine-fit similarity": r.sine_fit_similarity,
            "Azimuth-span score": r.azimuth_span_score
        }
        for r in nf_records
    ])
    nf_software_columns = [
        "Depth", "Azimuth", "Dip", "Aperture", "Type", "Confidence",
    ]
    nf_software_rows = [{
        "Depth": software_depth_unit,
        "Azimuth": "deg",
        "Dip": "deg",
        "Aperture": software_aperture_unit,
        "Type": "",
        "Confidence": "",
    }]
    nf_software_rows.extend({
        "Depth": r.depth_value,
        "Azimuth": r.dip_azimuth_deg,
        "Dip": r.dip_deg,
        "Aperture": r.width_mm if software_aperture_unit == "mm" else r.width_mm / 25.4,
        "Type": "",
        "Confidence": r.confidence,
    } for r in nf_records)
    nf_software_df = pd.DataFrame(nf_software_rows, columns=nf_software_columns)
    t1 = time.time()
    print(f"NF processing time: {t1 - t0:.2f} s  ({len(nf_rows)} components)")

    # -------------------------------------------------------------------------
    # DITFs
    # -------------------------------------------------------------------------
    t0 = time.time()
    ditf_binary = (mask == 2)
    labels_ditf, n_ditf = label_wrap(ditf_binary)
    print(f"Number of DITF instances before filtering: {n_ditf}")

    slices_ditf = find_objects(labels_ditf)

    ditf_rows = []
    for i, sl in enumerate(slices_ditf):
        cid = i + 1
        if sl is None:
            continue
        result = _process_ditf_component(
            cid=cid,
            labels=labels_ditf,
            z=z,
            z_m=z_m,
            azimuth=azimuth,
            dz_m=dz_m,
            arc_step_m=arc_step_m,
            diam_m=diam_m,
            W=W,
            H=H,
            sl=sl,
        )
        if result is not None:
            ditf_rows.append(result)

    ditf_records = score_ditfs(ditf_rows)
    ditf_df = pd.DataFrame([
        {
            "Component ID": r.component_id, 
            f"Center depth ({depth_unit if depth_unit else 'm'})": r.center_depth_value,
            "Center azimuth (deg)": r.center_azimuth_deg, 
            "Tilt (deg)": r.tilt_deg, 
            "Width (mm)": r.width_mm, 
            "Confidence": r.confidence,
            f"Depth start ({depth_unit if depth_unit else 'm'})": r.depth_start_value,
            f"Depth end ({depth_unit if depth_unit else 'm'})": r.depth_end_value, 
            f"Depth span ({depth_unit if depth_unit else 'm'})": r.depth_span_value,
            f"Length ({depth_unit if depth_unit else 'm'})": ditf_software_geometry(
                depth_span_value=r.depth_span_value,
                tilt_deg=r.tilt_deg,
                depth_fac=depth_fac,
                diam_m=diam_m,
            )[0],
            "Azimuth start (deg)": r.azimuth_start_deg,
            "Azimuth end (deg)": r.azimuth_end_deg,
            "Azimuth span (deg)": r.azimuth_span_deg,
            "Pixel count": r.n_pixels,
            "Skeleton pixel count": r.n_skeleton_pixels,
            "Paired component ID": r.pair_component_id,
            "Paired center azimuth (deg)": r.pair_center_azimuth_deg,
            "Opposite-azimuth error (deg)": r.opposite_azimuth_error_deg,
            "Pair depth-overlap ratio": r.pair_depth_overlap_ratio,
            "Symmetry score": r.symmetry_score,
            "Depth-span score": r.depth_span_score
        }
        for r in ditf_records
    ])
    ditf_software_columns = [
        "Depth", "Azimuth", "Tilt", "Length", "Opening",
        "Azimuth span", "Depth span", "Type", "Confidence",
    ]
    ditf_software_rows = [{
        "Depth": software_depth_unit,
        "Azimuth": "deg",
        "Tilt": "deg",
        "Length": software_depth_unit,
        "Opening": "deg",
        "Azimuth span": "deg",
        "Depth span": software_depth_unit,
        "Type": "",
        "Confidence": "",
    }]
    for r in ditf_records:
        length, centerline_azimuth_span = ditf_software_geometry(
            depth_span_value=r.depth_span_value,
            tilt_deg=r.tilt_deg,
            depth_fac=depth_fac,
            diam_m=diam_m,
        )
        opening_deg = math.degrees((r.width_mm * 0.001) / (0.5 * diam_m))
        ditf_software_rows.append({
            "Depth": r.center_depth_value,
            "Azimuth": r.center_azimuth_deg,
            "Tilt": r.tilt_deg,
            "Length": length,
            "Opening": opening_deg,
            "Azimuth span": centerline_azimuth_span,
            "Depth span": r.depth_span_value,
            "Type": "",
            "Confidence": r.confidence,
        })
    ditf_software_df = pd.DataFrame(ditf_software_rows, columns=ditf_software_columns)
    t1 = time.time()
    print(f"DITF processing time: {t1 - t0:.2f} s  ({len(ditf_rows)} components)")

    nf_df.to_csv(fp_nf_csv, index=False)
    ditf_df.to_csv(fp_ditf_csv, index=False)
    nf_software_df.to_csv(fp_nf_software_csv, index=False)
    ditf_software_df.to_csv(fp_ditf_software_csv, index=False)
    print(f"Saved NF detailed parameters to: {fp_nf_csv}")
    print(f"Saved DITF detailed parameters to: {fp_ditf_csv}")
    print(f"Saved NF FracturePicker parameters to: {fp_nf_software_csv}")
    print(f"Saved DITF FracturePicker parameters to: {fp_ditf_software_csv}\n")


# =============================================================================
# Main
# =============================================================================

if __name__ == "__main__":
    if not (
        len(fp_mask_list)
        == len(fp_nf_csv_list)
        == len(fp_ditf_csv_list)
        == len(fp_nf_software_csv_list)
        == len(fp_ditf_software_csv_list)
        == len(diam_list)
    ):
        raise ValueError("All input/output path lists and the diameter list must have the same length.")

    for k, (fp_mask, fp_nf_csv, fp_ditf_csv, fp_nf_software_csv,
            fp_ditf_software_csv, diam_mm) in enumerate(
        zip(fp_mask_list, fp_nf_csv_list, fp_ditf_csv_list,
            fp_nf_software_csv_list, fp_ditf_software_csv_list, diam_list),
        start=1,
    ):
        print(f"Processing file [{k}/{len(fp_mask_list)}]")
        process_one_file(
            fp_mask=fp_mask,
            fp_nf_csv=fp_nf_csv,
            fp_ditf_csv=fp_ditf_csv,
            diam_mm=diam_mm,
            fp_nf_software_csv=fp_nf_software_csv,
            fp_ditf_software_csv=fp_ditf_software_csv,
        )

    print("All done!")
