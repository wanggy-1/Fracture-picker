"""
Compute NF matching and window statistics
"""

from __future__ import annotations

import itertools
from pathlib import Path
from typing import Optional, Sequence

import numpy as np
import pandas as pd


# =====================================================================
# Input settings
# =====================================================================

borehole = 'borehole_a'

# None uses the corresponding image-log limit. If fp_img is also None, the
# minimum/maximum depth across the parameter CSVs is used.
zmin: Optional[float] = 11
zmax: Optional[float] = None
fp_img: Optional[str] = (
    f'base_dir/dataset/atv/{borehole}.npz')

match_depth_tolerance_m = 0.1
match_spherical_angle_tolerance_deg = 15.0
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
fp_nfs = [
    f'{_model_root}/{model_dir}/NF-min45deg.csv'
    for model_dir in _model_dirs
]
fp_manual_nf_csv = f'{_model_root}/NF-manual.csv'

output_dir = Path(
    f'{_model_root}/metrics-nf-'
    f'{stats_window_length_m:g}m_win-'
    f'depth_tol_{match_depth_tolerance_m:g}m-'
    f'angle_tol_{match_spherical_angle_tolerance_deg:g}deg')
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


def _load_nf_params(path: str | Path) -> pd.DataFrame:
    dataframe = pd.read_csv(path)
    depth_col = _find_col(dataframe, ['Depth (', 'depth'])
    dip_col = _find_col(dataframe, ['Dip (deg)', 'dip_deg', 'dip'])
    azimuth_col = _find_col(
        dataframe, ['Dip azimuth', 'dip_azimuth', 'azimuth'])
    confidence_col = _find_col(dataframe, ['Confidence', 'confidence'])
    result = pd.DataFrame({
        'depth_m': pd.to_numeric(dataframe[depth_col], errors='coerce'),
        'dip_deg': pd.to_numeric(dataframe[dip_col], errors='coerce'),
        'dip_azimuth_deg': pd.to_numeric(
            dataframe[azimuth_col], errors='coerce'),
        'confidence': pd.to_numeric(
            dataframe[confidence_col], errors='coerce'),
    })
    component_col = next(
        (column for column in dataframe.columns
         if column.lower() == 'component id'),
        None,
    )
    if component_col is not None:
        result['source_component_id'] = dataframe[component_col].values
    result = result.dropna(
        subset=['depth_m', 'dip_deg', 'dip_azimuth_deg']).reset_index(drop=True)
    result.insert(0, 'nf_id', np.arange(1, len(result) + 1))
    return result


def _load_manual_nf_params(path: str | Path) -> pd.DataFrame:
    dataframe = pd.read_csv(path)
    result = pd.DataFrame({
        'depth_m': pd.to_numeric(
            dataframe[_find_col(dataframe, ['Depth (', 'depth'])],
            errors='coerce'),
        'dip_deg': pd.to_numeric(
            dataframe[_find_col(dataframe, ['Dip (deg)', 'dip'])],
            errors='coerce'),
        'dip_azimuth_deg': pd.to_numeric(
            dataframe[_find_col(
                dataframe, ['Dip azimuth', 'dip_azimuth', 'azimuth'])],
            errors='coerce'),
    })
    result = result.dropna(
        subset=['depth_m', 'dip_deg', 'dip_azimuth_deg']).reset_index(drop=True)
    result.insert(0, 'nf_id', np.arange(1, len(result) + 1))
    return result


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
            frame['depth_m'].to_numpy(dtype=float)
            for frame in [*ai_frames, manual_frame]
            if not frame.empty
        ]
        if not depth_arrays:
            raise ValueError('No valid NF depths were loaded.')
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


def _circular_mean_deg(values) -> float:
    values = np.asarray(values, dtype=float)
    values = values[np.isfinite(values)]
    if values.size == 0:
        return np.nan
    angles = np.deg2rad(values)
    sine_mean = np.mean(np.sin(angles))
    cosine_mean = np.mean(np.cos(angles))
    if np.isclose(sine_mean, 0.0) and np.isclose(cosine_mean, 0.0):
        return np.nan
    return float(np.mod(np.rad2deg(np.arctan2(sine_mean, cosine_mean)), 360.0))


def _signed_azimuth_difference_deg(ai_value, manual_value) -> float:
    if not np.isfinite(ai_value) or not np.isfinite(manual_value):
        return np.nan
    return float((ai_value - manual_value + 180.0) % 360.0 - 180.0)


def _spherical_angle_deg(dip1, azimuth1, dip2, azimuth2) -> float:
    dip1, dip2 = np.deg2rad([dip1, dip2])
    azimuth_delta = np.deg2rad(np.mod(azimuth1 - azimuth2, 360.0))
    cosine = (
        np.cos(dip1) * np.cos(dip2)
        + np.sin(dip1) * np.sin(dip2) * np.cos(azimuth_delta)
    )
    return float(np.rad2deg(np.arccos(np.clip(cosine, -1.0, 1.0))))


def _build_statistics_windows(
    depth_min: float,
    depth_max: float,
    window_length: float,
    window_count: Optional[int] = None,
) -> list[tuple[float, float]]:
    if window_length <= 0 or depth_max <= depth_min:
        raise ValueError('Invalid statistics depth interval or window length.')
    count = (
        max(1, int(np.ceil((depth_max - depth_min) / window_length)))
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
                (ai_frame.depth_m >= start) & (ai_frame.depth_m <= end)]
            manual_window = manual_frame[
                (manual_frame.depth_m >= start)
                & (manual_frame.depth_m <= end)]
        else:
            ai_window = ai_frame[
                (ai_frame.depth_m >= start) & (ai_frame.depth_m < end)]
            manual_window = manual_frame[
                (manual_frame.depth_m >= start)
                & (manual_frame.depth_m < end)]

        ai_azimuth = _circular_mean_deg(ai_window.dip_azimuth_deg)
        manual_azimuth = _circular_mean_deg(manual_window.dip_azimuth_deg)
        ai_dip = ai_window.dip_deg.mean()
        manual_dip = manual_window.dip_deg.mean()
        rows.append({
            'window_id': index + 1,
            'depth_start_m': start,
            'depth_end_m': end,
            'ai_nf_count': len(ai_window),
            'manual_nf_count': len(manual_window),
            'ai_mean_dip_azimuth_deg': ai_azimuth,
            'manual_mean_dip_azimuth_deg': manual_azimuth,
            'ai_mean_dip_deg': ai_dip,
            'manual_mean_dip_deg': manual_dip,
            'nf_count_difference': len(ai_window) - len(manual_window),
            'mean_dip_azimuth_difference_deg':
                _signed_azimuth_difference_deg(ai_azimuth, manual_azimuth),
            'mean_dip_difference_deg': ai_dip - manual_dip,
        })
    return pd.DataFrame(rows)


def _match_nf_params(
    ai_frame: pd.DataFrame,
    manual_frame: pd.DataFrame,
    depth_tolerance_m: float,
    angle_tolerance_deg: float,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    ai = ai_frame.copy()
    manual = manual_frame.copy()
    metric_columns = [
        'depth_difference_m', 'dip_difference_deg',
        'dip_azimuth_difference_deg', 'spherical_angle_difference_deg',
    ]
    ai['match_status'] = 'FP'
    manual['match_status'] = 'FN'
    ai['matched_nf_id'] = pd.NA
    manual['matched_nf_id'] = pd.NA
    for column in metric_columns:
        ai[column] = np.nan
        manual[column] = np.nan

    ai_candidates = []
    for manual_index, manual_row in manual.iterrows():
        depth_delta = np.abs(
            ai['depth_m'].to_numpy(dtype=float) - manual_row.depth_m)
        eligible = np.flatnonzero(depth_delta < depth_tolerance_m)
        candidates = []
        for ai_position in eligible:
            ai_row = ai.iloc[ai_position]
            spherical_angle = _spherical_angle_deg(
                ai_row.dip_deg, ai_row.dip_azimuth_deg,
                manual_row.dip_deg, manual_row.dip_azimuth_deg)
            if spherical_angle < angle_tolerance_deg:
                candidates.append(
                    (spherical_angle, depth_delta[ai_position], ai_position))
        if not candidates:
            continue

        spherical_angle, _, ai_position = min(
            candidates, key=lambda item: (item[0], item[1], item[2]))
        ai_row = ai.iloc[ai_position]
        azimuth_difference = abs(
            ai_row.dip_azimuth_deg - manual_row.dip_azimuth_deg)
        metrics = [
            abs(ai_row.depth_m - manual_row.depth_m),
            abs(ai_row.dip_deg - manual_row.dip_deg),
            min(azimuth_difference, 360.0 - azimuth_difference),
            spherical_angle,
        ]
        manual.loc[manual_index, 'match_status'] = f'AI #{int(ai_row.nf_id)}'
        manual.loc[manual_index, 'matched_nf_id'] = int(ai_row.nf_id)
        manual.loc[manual_index, metric_columns] = metrics
        ai_candidates.append((ai_position, manual_index, metrics))

    sorted_candidates = sorted(
        ai_candidates,
        key=lambda item: (item[0], item[2][3], item[2][0], item[1]),
    )
    for ai_position, matches in itertools.groupby(
        sorted_candidates, key=lambda item: item[0]
    ):
        _, manual_index, metrics = next(matches)
        manual_row = manual.iloc[manual_index]
        ai.loc[ai.index[ai_position], 'match_status'] = (
            f'Manual #{int(manual_row.nf_id)}')
        ai.loc[ai.index[ai_position], 'matched_nf_id'] = int(manual_row.nf_id)
        ai.loc[ai.index[ai_position], metric_columns] = metrics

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
    metric_columns = [
        'depth_difference_m', 'dip_difference_deg',
        'dip_azimuth_difference_deg', 'spherical_angle_difference_deg',
    ]
    ai_by_id = ai_match_frame.set_index('nf_id')
    manual_by_id = manual_match_frame.set_index('nf_id')

    manual_output = manual_match_frame.copy()
    manual_output['matched_ai_nf_id'] = pd.array(
        manual_output.pop('matched_nf_id'), dtype='Int64')
    manual_output['matched_ai_depth_m'] = (
        manual_output['matched_ai_nf_id'].map(ai_by_id['depth_m']))
    manual_output['matched_ai_dip_deg'] = (
        manual_output['matched_ai_nf_id'].map(ai_by_id['dip_deg']))
    manual_output['matched_ai_dip_azimuth_deg'] = (
        manual_output['matched_ai_nf_id'].map(ai_by_id['dip_azimuth_deg']))
    manual_output['matched_ai_confidence'] = (
        manual_output['matched_ai_nf_id'].map(ai_by_id['confidence']))
    manual_columns = [
        'entity_type', 'nf_id', 'depth_m', 'dip_deg', 'dip_azimuth_deg',
        'match_status', 'matched_ai_nf_id', 'matched_ai_depth_m',
        'matched_ai_dip_deg', 'matched_ai_dip_azimuth_deg',
        'matched_ai_confidence', *metric_columns,
    ]

    ai_output = ai_match_frame.copy()
    ai_output['matched_manual_nf_id'] = pd.array(
        ai_output.pop('matched_nf_id'), dtype='Int64')
    ai_output['matched_manual_depth_m'] = (
        ai_output['matched_manual_nf_id'].map(manual_by_id['depth_m']))
    ai_output['matched_manual_dip_deg'] = (
        ai_output['matched_manual_nf_id'].map(manual_by_id['dip_deg']))
    ai_output['matched_manual_dip_azimuth_deg'] = (
        ai_output['matched_manual_nf_id'].map(
            manual_by_id['dip_azimuth_deg']))
    ai_columns = [
        'entity_type', 'nf_id', 'depth_m', 'dip_deg', 'dip_azimuth_deg',
        'confidence', 'match_status', 'matched_manual_nf_id',
        'matched_manual_depth_m', 'matched_manual_dip_deg',
        'matched_manual_dip_azimuth_deg', *metric_columns,
    ]
    return manual_output[manual_columns], ai_output[ai_columns]


# =====================================================================
# Main calculation
# =====================================================================

def compute_nf_metrics(
    ai_csv_paths: Sequence[str | Path],
    manual_csv_path: str | Path,
    names: Sequence[str],
    destination_dir: str | Path,
    depth_min: Optional[float] = None,
    depth_max: Optional[float] = None,
    image_path: Optional[str | Path] = None,
    depth_tolerance_m: float = 0.1,
    spherical_angle_tolerance_deg: float = 15.0,
    window_length_m: float = 5.0,
    window_count: Optional[int] = None,
    export_matches: bool = True,
    export_window_statistics: bool = True,
) -> tuple[pd.DataFrame, dict[str, pd.DataFrame]]:
    """Calculate NF metrics and export the selected CSV products."""
    if len(ai_csv_paths) != len(names):
        raise ValueError('ai_csv_paths and names must have the same length.')
    if depth_tolerance_m <= 0 or spherical_angle_tolerance_deg <= 0:
        raise ValueError('NF matching tolerances must be positive.')

    ai_frames = [_load_nf_params(path) for path in ai_csv_paths]
    manual_frame = _load_manual_nf_params(manual_csv_path)
    resolved_min, resolved_max = _resolve_depth_interval(
        ai_frames, manual_frame, depth_min, depth_max, image_path)
    windows = _build_statistics_windows(
        resolved_min, resolved_max, window_length_m, window_count)

    ai_frames = [
        frame[(frame.depth_m >= resolved_min)
              & (frame.depth_m <= resolved_max)].copy().reset_index(drop=True)
        for frame in ai_frames
    ]
    manual_frame = manual_frame[
        (manual_frame.depth_m >= resolved_min)
        & (manual_frame.depth_m <= resolved_max)
    ].copy().reset_index(drop=True)

    output_path = Path(destination_dir).expanduser()
    if export_matches or export_window_statistics:
        output_path.mkdir(parents=True, exist_ok=True)

    summary_rows = []
    window_frames: dict[str, pd.DataFrame] = {}
    for model_name, ai_frame in zip(names, ai_frames):
        match_frame, ai_match, manual_match = _match_nf_params(
            ai_frame, manual_frame, depth_tolerance_m,
            spherical_angle_tolerance_deg)
        fn_count = int((
            match_frame.entity_type.eq('Manual')
            & match_frame.match_status.eq('FN')).sum())
        fp_count = int((
            match_frame.entity_type.eq('AI')
            & match_frame.match_status.eq('FP')).sum())
        tp_count = len(manual_frame) - fn_count

        statistics = _build_window_statistics(ai_frame, manual_frame, windows)
        window_frames[model_name] = statistics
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
            'mean_nf_count_difference':
                statistics.nf_count_difference.abs().mean(),
            'mean_dip_azimuth_difference_deg':
                statistics.mean_dip_azimuth_difference_deg.abs().mean(),
            'mean_dip_difference_deg':
                statistics.mean_dip_difference_deg.abs().mean(),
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
                output_path / f'{model_name}_nf_window_statistics.csv',
                index=False, encoding='utf-8-sig')

        print(
            f'{model_name}: TP={tp_count}, FN={fn_count}, FP={fp_count}, '
            f'FNR={summary_rows[-1]["fnr"]:.6f}, '
            f'FPR={summary_rows[-1]["fpr"]:.6f}')

    summary = pd.DataFrame(summary_rows)
    if export_window_statistics:
        summary.to_csv(
            output_path / 'nf_model_summary_statistics.csv',
            index=False, encoding='utf-8-sig')
    print(f'Analysis interval: {resolved_min:.3f}–{resolved_max:.3f} m')
    print(f'Statistics windows: {len(windows)}')
    print(f'Output directory: {output_path}')
    return summary, window_frames


def main() -> None:
    compute_nf_metrics(
        ai_csv_paths=fp_nfs,
        manual_csv_path=fp_manual_nf_csv,
        names=model_names,
        destination_dir=output_dir,
        depth_min=zmin,
        depth_max=zmax,
        image_path=fp_img,
        depth_tolerance_m=match_depth_tolerance_m,
        spherical_angle_tolerance_deg=
            match_spherical_angle_tolerance_deg,
        window_length_m=stats_window_length_m,
        window_count=stats_window_count,
        export_matches=save_match_csv,
        export_window_statistics=save_window_statistics_csv,
    )


if __name__ == '__main__':
    main()
