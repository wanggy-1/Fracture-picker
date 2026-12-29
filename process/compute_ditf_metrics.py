"""
Compute DITF matching and window statistics
"""

from __future__ import annotations

from pathlib import Path
from typing import Optional, Sequence

import numpy as np
import pandas as pd


# =====================================================================
# Input settings
# =====================================================================

borehole = 'borehole_d'

# None uses the corresponding image-log limit. If fp_img is also None, the
# minimum/maximum depth across the parameter CSVs is used.
zmin: Optional[float] = 2142
zmax: Optional[float] = None
fp_img: Optional[str] = (
    f'base_dir/dataset/atv/{borehole}.npz')

diam_mm = 215.9
match_depth_overlap_ratio = 0.80
match_center_azimuth_tolerance_deg = 30.0
stats_window_length_m = 5.0
stats_window_count: Optional[int] = None

model_names = ['UNet', 'YOLOv3', 'SwinT', 'DINOv3']
_model_root = (
    f'base_dir/outputs/fracpick/{borehole}')
_model_dirs = [
    'unet',
    'yolov8',
    'swint',
    'dinov3',
]
fp_ditfs = [
    f'{_model_root}/{model_dir}/DITF-min0.1m.csv'
    for model_dir in _model_dirs
]
fp_manual_ditf_csv = f'{_model_root}/DITF-manual.csv'

output_dir = Path(
    f'{_model_root}/metrics-ditf-'
    f'{stats_window_length_m:g}m_win-'
    f'depth_overlap_{match_depth_overlap_ratio:g}-'
    f'azimuth_tol_{match_center_azimuth_tolerance_deg:g}deg')
save_match_csv = True
save_window_statistics_csv = True


# =====================================================================
# Data helpers
# =====================================================================

def _find_col(dataframe: pd.DataFrame, keywords: Sequence[str]) -> str:
    for keyword in keywords:
        for column in dataframe.columns:
            if keyword.lower() in column.lower():
                return column
    raise KeyError(
        f'Cannot find column matching any of {list(keywords)} in '
        f'{list(dataframe.columns)}')


def _find_col_optional(
    dataframe: pd.DataFrame,
    keywords: Sequence[str],
) -> Optional[str]:
    try:
        return _find_col(dataframe, keywords)
    except KeyError:
        return None


def _image_depth_bounds(path: str | Path) -> tuple[float, float]:
    path = str(path)
    if path.lower().endswith('.npz'):
        with np.load(path, allow_pickle=True) as archive:
            depth = np.asarray(archive['depth'], dtype=float)
    elif path.lower().endswith('.csv'):
        image_table = pd.read_csv(
            path, skipinitialspace=True, dtype=object)
        depth = pd.to_numeric(
            image_table.iloc[1:, 0], errors='coerce').to_numpy(dtype=float)
    else:
        raise ValueError(f'Unsupported image-log type: {path}')
    return float(np.nanmin(depth)), float(np.nanmax(depth))


def _azimuth_span_from_geometry(depth_span_m, tilt_deg, diameter_m):
    radius_m = diameter_m / 2.0
    return np.rad2deg(
        np.abs(depth_span_m)
        * np.tan(np.deg2rad(np.abs(tilt_deg))) / radius_m)


def _load_ai_ditf_params(
    path: str | Path,
    diameter_m: float,
) -> pd.DataFrame:
    dataframe = pd.read_csv(path)
    length_col = _find_col_optional(dataframe, ['Length'])
    azimuth_span_col = _find_col_optional(
        dataframe, ['Azimuth span', 'azimuth_span'])
    result = pd.DataFrame({
        'center_depth_m': pd.to_numeric(
            dataframe[_find_col(
                dataframe, ['Center depth', 'center_depth', 'Depth'])],
            errors='coerce'),
        'center_azimuth_deg': pd.to_numeric(
            dataframe[_find_col(
                dataframe,
                ['Center azimuth', 'center_azimuth', 'Azimuth'])],
            errors='coerce'),
        'tilt_deg': pd.to_numeric(
            dataframe[_find_col(
                dataframe, ['Tilt (deg)', 'tilt_deg', 'Tilt'])],
            errors='coerce'),
        'depth_span_m': pd.to_numeric(
            dataframe[_find_col(dataframe, ['Depth span', 'depth_span'])],
            errors='coerce'),
        'confidence': pd.to_numeric(
            dataframe[_find_col(dataframe, ['Confidence', 'confidence'])],
            errors='coerce'),
    })
    if azimuth_span_col is not None:
        result['azimuth_span_deg'] = pd.to_numeric(
            dataframe[azimuth_span_col], errors='coerce')
    else:
        result['azimuth_span_deg'] = _azimuth_span_from_geometry(
            result.depth_span_m, result.tilt_deg, diameter_m)
    if length_col is not None:
        result['length_m'] = pd.to_numeric(
            dataframe[length_col], errors='coerce')
    else:
        result['length_m'] = (
            result.depth_span_m
            / np.cos(np.deg2rad(np.abs(result.tilt_deg))))
    component_col = next(
        (column for column in dataframe.columns
         if column.lower() == 'component id'),
        None,
    )
    if component_col is not None:
        result['source_component_id'] = dataframe[component_col].values
    result = result.dropna(subset=[
        'center_depth_m', 'center_azimuth_deg', 'tilt_deg',
        'depth_span_m', 'azimuth_span_deg',
    ]).reset_index(drop=True)
    result.insert(0, 'nf_id', np.arange(1, len(result) + 1))
    return result


def _load_manual_ditf_params(
    path: str | Path,
    diameter_m: float,
) -> pd.DataFrame:
    dataframe = pd.read_csv(path)
    depth_span_col = _find_col_optional(
        dataframe, ['Depth span', 'depth_span'])
    azimuth_span_col = _find_col_optional(
        dataframe, ['Azimuth span', 'azimuth_span'])
    result = pd.DataFrame({
        'center_depth_m': pd.to_numeric(
            dataframe[_find_col(
                dataframe, ['Center depth', 'center_depth', 'Depth'])],
            errors='coerce'),
        'center_azimuth_deg': pd.to_numeric(
            dataframe[_find_col(
                dataframe,
                ['Center azimuth', 'center_azimuth', 'Azimuth'])],
            errors='coerce'),
        'tilt_deg': pd.to_numeric(
            dataframe[_find_col(
                dataframe, ['Tilt (deg)', 'tilt_deg', 'Tilt'])],
            errors='coerce'),
        'length_m': pd.to_numeric(
            dataframe[_find_col(dataframe, ['Length'])], errors='coerce'),
    })
    if depth_span_col is not None:
        result['depth_span_m'] = pd.to_numeric(
            dataframe[depth_span_col], errors='coerce')
    else:
        result['depth_span_m'] = (
            result.length_m * np.cos(np.deg2rad(np.abs(result.tilt_deg))))
    if azimuth_span_col is not None:
        result['azimuth_span_deg'] = pd.to_numeric(
            dataframe[azimuth_span_col], errors='coerce')
    else:
        result['azimuth_span_deg'] = _azimuth_span_from_geometry(
            result.depth_span_m, result.tilt_deg, diameter_m)
    result = result.dropna(subset=[
        'center_depth_m', 'center_azimuth_deg', 'tilt_deg', 'length_m',
        'depth_span_m', 'azimuth_span_deg',
    ]).reset_index(drop=True)
    result.insert(0, 'nf_id', np.arange(1, len(result) + 1))
    return result


def _resolve_depth_interval(
    ai_frames: Sequence[pd.DataFrame],
    manual_frame: pd.DataFrame,
    depth_min: Optional[float],
    depth_max: Optional[float],
    image_path: Optional[str | Path],
) -> tuple[float, float]:
    if image_path is not None:
        automatic_min, automatic_max = _image_depth_bounds(image_path)
    else:
        depth_arrays = [
            frame.center_depth_m.to_numpy(dtype=float)
            for frame in [*ai_frames, manual_frame]
            if not frame.empty
        ]
        if not depth_arrays:
            raise ValueError('No valid DITF depths were loaded.')
        all_depths = np.concatenate(depth_arrays)
        automatic_min = float(np.nanmin(all_depths))
        automatic_max = float(np.nanmax(all_depths))

    resolved_min = automatic_min if depth_min is None else max(
        float(depth_min), automatic_min)
    resolved_max = automatic_max if depth_max is None else min(
        float(depth_max), automatic_max)
    if resolved_min >= resolved_max:
        raise ValueError(
            f'Invalid analysis interval [{resolved_min}, {resolved_max}].')
    return resolved_min, resolved_max


def _axial_mean_deg(values) -> float:
    values = np.asarray(values, dtype=float)
    values = values[np.isfinite(values)]
    if values.size == 0:
        return np.nan
    doubled = np.deg2rad(2.0 * values)
    mean_angle = 0.5 * np.rad2deg(np.arctan2(
        np.mean(np.sin(doubled)), np.mean(np.cos(doubled))))
    return float(np.mod(mean_angle, 180.0))


def _signed_axial_difference_deg(manual_value, ai_value) -> float:
    if not np.isfinite(ai_value) or not np.isfinite(manual_value):
        return np.nan
    return float((manual_value - ai_value + 90.0) % 180.0 - 90.0)


def _wrapped_azimuth_difference_deg(value1, value2) -> float:
    return float(abs((value1 - value2 + 180.0) % 360.0 - 180.0))


def _build_statistics_windows(
    depth_min: float,
    depth_max: float,
    window_length: float,
    window_count: Optional[int] = None,
) -> list[tuple[float, float]]:
    if window_length <= 0 or depth_max <= depth_min:
        raise ValueError('Invalid statistics depth interval or window length.')
    count = (
        int(np.ceil((depth_max - depth_min) / window_length))
        if window_count is None else int(window_count)
    )
    if count <= 0:
        raise ValueError('stats_window_count must be positive or None.')
    windows = []
    for index in range(count):
        start = depth_min + index * window_length
        if start >= depth_max:
            break
        end = (
            depth_max if index == count - 1
            else min(start + window_length, depth_max)
        )
        windows.append((start, end))
        if end >= depth_max:
            break
    if not windows:
        windows = [(depth_min, depth_max)]
    elif windows[-1][1] < depth_max:
        windows[-1] = (windows[-1][0], depth_max)
    return windows


def _build_window_statistics(
    ai_frame: pd.DataFrame,
    manual_frame: pd.DataFrame,
    windows: Sequence[tuple[float, float]],
) -> pd.DataFrame:
    rows = []
    for index, (start, end) in enumerate(windows):
        if index == len(windows) - 1:
            ai_window = ai_frame[
                (ai_frame.center_depth_m >= start)
                & (ai_frame.center_depth_m <= end)]
            manual_window = manual_frame[
                (manual_frame.center_depth_m >= start)
                & (manual_frame.center_depth_m <= end)]
        else:
            ai_window = ai_frame[
                (ai_frame.center_depth_m >= start)
                & (ai_frame.center_depth_m < end)]
            manual_window = manual_frame[
                (manual_frame.center_depth_m >= start)
                & (manual_frame.center_depth_m < end)]

        has_manual = not manual_window.empty
        has_both = has_manual and not ai_window.empty
        manual_length = manual_window.length_m.sum() if has_manual else np.nan
        ai_length = ai_window.length_m.sum() if has_manual else np.nan
        length_difference = (
            manual_length - ai_length if has_manual else np.nan)
        manual_azimuth = (
            _axial_mean_deg(manual_window.center_azimuth_deg)
            if has_both else np.nan)
        ai_azimuth = (
            _axial_mean_deg(ai_window.center_azimuth_deg)
            if has_both else np.nan)
        azimuth_difference = (
            _signed_axial_difference_deg(manual_azimuth, ai_azimuth)
            if has_both else np.nan)
        manual_abs_tilt = (
            manual_window.tilt_deg.abs().mean() if has_both else np.nan)
        ai_abs_tilt = (
            ai_window.tilt_deg.abs().mean() if has_both else np.nan)
        tilt_difference = (
            manual_abs_tilt - ai_abs_tilt if has_both else np.nan)
        rows.append({
            'window_id': index + 1,
            'depth_start_m': start,
            'depth_end_m': end,
            'manual_ditf_count': len(manual_window),
            'ai_ditf_count': len(ai_window),
            'manual_total_length_m': manual_length,
            'ai_total_length_m': ai_length,
            'manual_minus_ai_total_length_m': length_difference,
            'manual_mean_center_azimuth_0_180_deg': manual_azimuth,
            'ai_mean_center_azimuth_0_180_deg': ai_azimuth,
            'manual_minus_ai_mean_center_azimuth_deg': azimuth_difference,
            'manual_mean_abs_tilt_deg': manual_abs_tilt,
            'ai_mean_abs_tilt_deg': ai_abs_tilt,
            'manual_minus_ai_mean_abs_tilt_deg': tilt_difference,
        })
    return pd.DataFrame(rows)


def _match_ditf_params(
    ai_frame: pd.DataFrame,
    manual_frame: pd.DataFrame,
    depth_overlap_ratio_threshold: float,
    center_azimuth_tolerance_deg: float,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    ai = ai_frame.copy()
    manual = manual_frame.copy()
    metric_columns = [
        'center_depth_difference_m', 'center_azimuth_difference_deg',
        'depth_span_difference_m', 'azimuth_span_difference_deg',
        'depth_overlap_m', 'ai_depth_overlap_ratio',
        'manual_depth_overlap_ratio', 'max_depth_overlap_ratio',
    ]
    ai['match_status'], manual['match_status'] = 'FP', 'FN'
    ai['matched_nf_id'], manual['matched_nf_id'] = pd.NA, pd.NA
    ai['match_criterion'], manual['match_criterion'] = pd.NA, pd.NA
    for column in metric_columns:
        ai[column] = np.nan
        manual[column] = np.nan

    if not ai.empty and not manual.empty:
        shape = (len(manual), len(ai))
        overlap = np.zeros(shape, dtype=float)
        ai_overlap_ratio = np.zeros(shape, dtype=float)
        manual_overlap_ratio = np.zeros(shape, dtype=float)
        maximum_overlap_ratio = np.zeros(shape, dtype=float)
        depth_difference = np.zeros(shape, dtype=float)
        azimuth_difference = np.zeros(shape, dtype=float)

        for manual_position, manual_row in enumerate(
            manual.itertuples(index=False)
        ):
            for ai_position, ai_row in enumerate(ai.itertuples(index=False)):
                depth_difference[manual_position, ai_position] = abs(
                    ai_row.center_depth_m - manual_row.center_depth_m)
                azimuth_difference[manual_position, ai_position] = (
                    _wrapped_azimuth_difference_deg(
                        ai_row.center_azimuth_deg,
                        manual_row.center_azimuth_deg))
                ai_span = max(
                    abs(float(ai_row.depth_span_m)), np.finfo(float).eps)
                manual_span = max(
                    abs(float(manual_row.depth_span_m)), np.finfo(float).eps)
                ai_min = ai_row.center_depth_m - ai_span / 2.0
                ai_max = ai_row.center_depth_m + ai_span / 2.0
                manual_min = manual_row.center_depth_m - manual_span / 2.0
                manual_max = manual_row.center_depth_m + manual_span / 2.0
                pair_overlap = max(
                    0.0, min(ai_max, manual_max) - max(ai_min, manual_min))
                overlap[manual_position, ai_position] = pair_overlap
                ai_overlap_ratio[manual_position, ai_position] = (
                    pair_overlap / ai_span)
                manual_overlap_ratio[manual_position, ai_position] = (
                    pair_overlap / manual_span)
                maximum_overlap_ratio[manual_position, ai_position] = max(
                    ai_overlap_ratio[manual_position, ai_position],
                    manual_overlap_ratio[manual_position, ai_position])

        eligible = (
            (maximum_overlap_ratio > depth_overlap_ratio_threshold)
            & (azimuth_difference < center_azimuth_tolerance_deg)
        )
        normalized_azimuth = (
            azimuth_difference
            / max(center_azimuth_tolerance_deg, np.finfo(float).eps)
        )
        candidate_cost = np.where(
            eligible,
            1.0 - maximum_overlap_ratio + 1.0e-6 * normalized_azimuth,
            np.inf,
        )

        def write_match(
            target,
            target_index,
            counterpart_row,
            counterpart_label,
            manual_position,
            ai_position,
        ):
            manual_row = manual.iloc[manual_position]
            ai_row = ai.iloc[ai_position]
            metrics = [
                depth_difference[manual_position, ai_position],
                azimuth_difference[manual_position, ai_position],
                abs(ai_row.depth_span_m - manual_row.depth_span_m),
                abs(ai_row.azimuth_span_deg - manual_row.azimuth_span_deg),
                overlap[manual_position, ai_position],
                ai_overlap_ratio[manual_position, ai_position],
                manual_overlap_ratio[manual_position, ai_position],
                maximum_overlap_ratio[manual_position, ai_position],
            ]
            target.loc[target_index, 'match_status'] = (
                f'{counterpart_label} #{int(counterpart_row.nf_id)}')
            target.loc[target_index, 'matched_nf_id'] = int(
                counterpart_row.nf_id)
            target.loc[target_index, 'match_criterion'] = (
                'depth_overlap_and_azimuth')
            target.loc[target_index, metric_columns] = metrics

        for ai_position in range(len(ai)):
            candidates = np.flatnonzero(eligible[:, ai_position])
            if candidates.size:
                manual_position = candidates[
                    np.argmin(candidate_cost[candidates, ai_position])]
                write_match(
                    ai, ai.index[ai_position], manual.iloc[manual_position],
                    'Manual', manual_position, ai_position)

        for manual_position in range(len(manual)):
            candidates = np.flatnonzero(eligible[manual_position, :])
            if candidates.size:
                ai_position = candidates[
                    np.argmin(candidate_cost[manual_position, candidates])]
                write_match(
                    manual, manual.index[manual_position], ai.iloc[ai_position],
                    'AI', manual_position, ai_position)

    ai.insert(0, 'entity_type', 'AI')
    manual.insert(0, 'entity_type', 'Manual')
    combined = (
        ai.copy() if manual.empty
        else pd.concat([manual, ai], ignore_index=True)
    )
    return combined, ai, manual


def _build_match_export_frames(
    ai_match_frame: pd.DataFrame,
    manual_match_frame: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    ai_by_id = ai_match_frame.set_index('nf_id')
    manual_by_id = manual_match_frame.set_index('nf_id')

    manual_output = manual_match_frame.copy()
    manual_output['matched_ai_nf_id'] = pd.array(
        manual_output.pop('matched_nf_id'), dtype='Int64')
    for source, target in [
        ('center_depth_m', 'matched_ai_center_depth_m'),
        ('center_azimuth_deg', 'matched_ai_center_azimuth_deg'),
        ('tilt_deg', 'matched_ai_tilt_deg'),
        ('length_m', 'matched_ai_length_m'),
        ('depth_span_m', 'matched_ai_depth_span_m'),
        ('azimuth_span_deg', 'matched_ai_azimuth_span_deg'),
        ('confidence', 'matched_ai_confidence'),
    ]:
        manual_output[target] = (
            manual_output.matched_ai_nf_id.map(ai_by_id[source]))
    manual_columns = [
        'entity_type', 'nf_id', 'center_depth_m', 'center_azimuth_deg',
        'tilt_deg', 'length_m', 'depth_span_m', 'azimuth_span_deg',
        'match_status', 'match_criterion', 'matched_ai_nf_id',
        'matched_ai_center_depth_m', 'matched_ai_center_azimuth_deg',
        'matched_ai_tilt_deg', 'matched_ai_length_m',
        'matched_ai_depth_span_m', 'matched_ai_azimuth_span_deg',
        'matched_ai_confidence', 'center_depth_difference_m',
        'center_azimuth_difference_deg', 'depth_span_difference_m',
        'azimuth_span_difference_deg', 'depth_overlap_m',
        'ai_depth_overlap_ratio', 'manual_depth_overlap_ratio',
        'max_depth_overlap_ratio',
    ]

    ai_output = ai_match_frame.copy()
    ai_output['matched_manual_nf_id'] = pd.array(
        ai_output.pop('matched_nf_id'), dtype='Int64')
    for source, target in [
        ('center_depth_m', 'matched_manual_center_depth_m'),
        ('center_azimuth_deg', 'matched_manual_center_azimuth_deg'),
        ('tilt_deg', 'matched_manual_tilt_deg'),
        ('length_m', 'matched_manual_length_m'),
        ('depth_span_m', 'matched_manual_depth_span_m'),
        ('azimuth_span_deg', 'matched_manual_azimuth_span_deg'),
    ]:
        ai_output[target] = (
            ai_output.matched_manual_nf_id.map(manual_by_id[source]))
    ai_columns = [
        'entity_type', 'nf_id', 'center_depth_m', 'center_azimuth_deg',
        'tilt_deg', 'length_m', 'depth_span_m', 'azimuth_span_deg',
        'confidence', 'match_status', 'match_criterion',
        'matched_manual_nf_id', 'matched_manual_center_depth_m',
        'matched_manual_center_azimuth_deg', 'matched_manual_tilt_deg',
        'matched_manual_length_m', 'matched_manual_depth_span_m',
        'matched_manual_azimuth_span_deg', 'center_depth_difference_m',
        'center_azimuth_difference_deg', 'depth_span_difference_m',
        'azimuth_span_difference_deg', 'depth_overlap_m',
        'ai_depth_overlap_ratio', 'manual_depth_overlap_ratio',
        'max_depth_overlap_ratio',
    ]
    return manual_output[manual_columns], ai_output[ai_columns]


# =====================================================================
# Main calculation
# =====================================================================

def compute_ditf_metrics(
    ai_csv_paths: Sequence[str | Path],
    manual_csv_path: str | Path,
    names: Sequence[str],
    destination_dir: str | Path,
    borehole_diameter_mm: float,
    depth_min: Optional[float] = None,
    depth_max: Optional[float] = None,
    image_path: Optional[str | Path] = None,
    depth_overlap_ratio: float = 0.60,
    center_azimuth_tolerance_deg: float = 45.0,
    window_length_m: float = 5.0,
    window_count: Optional[int] = None,
    export_matches: bool = True,
    export_window_statistics: bool = True,
) -> tuple[pd.DataFrame, dict[str, pd.DataFrame]]:
    """Calculate DITF metrics and export the selected CSV products."""
    if len(ai_csv_paths) != len(names):
        raise ValueError('ai_csv_paths and names must have the same length.')
    if borehole_diameter_mm <= 0:
        raise ValueError('borehole_diameter_mm must be positive.')
    if not 0.0 <= depth_overlap_ratio < 1.0:
        raise ValueError('depth_overlap_ratio must be in [0, 1).')
    if not 0.0 < center_azimuth_tolerance_deg <= 180.0:
        raise ValueError(
            'center_azimuth_tolerance_deg must be in (0, 180].')

    diameter_m = borehole_diameter_mm * 0.001
    ai_frames = [
        _load_ai_ditf_params(path, diameter_m) for path in ai_csv_paths
    ]
    manual_frame = _load_manual_ditf_params(
        manual_csv_path, diameter_m)
    resolved_min, resolved_max = _resolve_depth_interval(
        ai_frames, manual_frame, depth_min, depth_max, image_path)
    windows = _build_statistics_windows(
        resolved_min, resolved_max, window_length_m, window_count)

    ai_frames = [
        frame[(frame.center_depth_m >= resolved_min)
              & (frame.center_depth_m <= resolved_max)]
        .copy().reset_index(drop=True)
        for frame in ai_frames
    ]
    manual_frame = manual_frame[
        (manual_frame.center_depth_m >= resolved_min)
        & (manual_frame.center_depth_m <= resolved_max)
    ].copy().reset_index(drop=True)

    output_path = Path(destination_dir).expanduser()
    if export_matches or export_window_statistics:
        output_path.mkdir(parents=True, exist_ok=True)

    summary_rows = []
    window_frames: dict[str, pd.DataFrame] = {}
    for model_name, ai_frame in zip(names, ai_frames):
        match_frame, ai_match, manual_match = _match_ditf_params(
            ai_frame, manual_frame, depth_overlap_ratio,
            center_azimuth_tolerance_deg)
        fn_count = int((
            match_frame.entity_type.eq('Manual')
            & match_frame.match_status.eq('FN')).sum())
        fp_count = int((
            match_frame.entity_type.eq('AI')
            & match_frame.match_status.eq('FP')).sum())
        tp_count = int(ai_match.match_status.ne('FP').sum())

        statistics = _build_window_statistics(ai_frame, manual_frame, windows)
        window_frames[model_name] = statistics
        length_valid_count = int(
            statistics.manual_minus_ai_total_length_m.notna().sum())
        orientation_valid_count = int(
            statistics.manual_minus_ai_mean_center_azimuth_deg.notna().sum())
        summary_rows.append({
            'model_name': model_name,
            'tp_count': tp_count,
            'fn_count': fn_count,
            'fp_count': fp_count,
            'fnr': (
                fn_count / len(manual_frame) if len(manual_frame) else np.nan),
            'fpr': fp_count / len(ai_frame) if len(ai_frame) else np.nan,
            'zmin_m': resolved_min,
            'zmax_m': resolved_max,
            'window_count': len(statistics),
            'length_valid_window_count': length_valid_count,
            'orientation_valid_window_count': orientation_valid_count,
            'mean_absolute_manual_minus_ai_total_length_m':
                statistics.manual_minus_ai_total_length_m.abs().mean(),
            'mean_absolute_manual_minus_ai_center_azimuth_deg':
                statistics.manual_minus_ai_mean_center_azimuth_deg.abs().mean(),
            'mean_absolute_manual_minus_ai_abs_tilt_deg':
                statistics.manual_minus_ai_mean_abs_tilt_deg.abs().mean(),
        })

        if export_matches:
            manual_output, ai_output = _build_match_export_frames(
                ai_match, manual_match)
            manual_output.to_csv(
                output_path / f'{model_name}_manual_ai_match.csv',
                index=False, encoding='utf-8-sig')
            ai_output.to_csv(
                output_path / f'{model_name}_ai_manual_match.csv',
                index=False, encoding='utf-8-sig')
        if export_window_statistics:
            statistics.to_csv(
                output_path / f'{model_name}_ditf_window_statistics.csv',
                index=False, encoding='utf-8-sig')

        print(
            f'{model_name}: TP={tp_count}, FN={fn_count}, FP={fp_count}, '
            f'FNR={summary_rows[-1]["fnr"]:.6f}, '
            f'FPR={summary_rows[-1]["fpr"]:.6f}')

    summary = pd.DataFrame(summary_rows)
    if export_window_statistics:
        summary.to_csv(
            output_path / 'ditf_model_summary_statistics.csv',
            index=False, encoding='utf-8-sig')
    print(f'Analysis interval: {resolved_min:.3f}–{resolved_max:.3f} m')
    print(f'Statistics windows: {len(windows)}')
    print(f'Output directory: {output_path}')
    return summary, window_frames


def main() -> None:
    compute_ditf_metrics(
        ai_csv_paths=fp_ditfs,
        manual_csv_path=fp_manual_ditf_csv,
        names=model_names,
        destination_dir=output_dir,
        borehole_diameter_mm=diam_mm,
        depth_min=zmin,
        depth_max=zmax,
        image_path=fp_img,
        depth_overlap_ratio=match_depth_overlap_ratio,
        center_azimuth_tolerance_deg=
            match_center_azimuth_tolerance_deg,
        window_length_m=stats_window_length_m,
        window_count=stats_window_count,
        export_matches=save_match_csv,
        export_window_statistics=save_window_statistics_csv,
    )


if __name__ == '__main__':
    main()
