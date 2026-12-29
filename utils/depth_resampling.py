"""Depth-axis validation and resampling helpers for image-log inference."""

import numpy as np
from scipy.interpolate import interp1d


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
