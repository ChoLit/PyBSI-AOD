from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from AAC import compact_math as ndimage


@dataclass
class ArraySite:
    site_id: int
    row: int
    col: int
    x: float
    y: float


def detect_bright_peaks(image: np.ndarray, expected_max: int, percentile: float = 99.2):
    if not np.isfinite(image).all() or np.ptp(image) == 0:
        raise ValueError("没有可用的二维信号。")
    smooth = ndimage.gaussian_filter(image.astype(np.float32), 1.0) - ndimage.gaussian_filter(image.astype(np.float32), 5.0)
    local_max = smooth == ndimage.maximum_filter(smooth, size=9)
    base = np.median(smooth)
    threshold = base + max(7.413*np.median(np.abs(smooth-base)), .015*(smooth.max()-base))
    candidates = np.argwhere(local_max & (smooth > threshold))
    if candidates.size == 0:
        raise ValueError("No bright atom peaks were detected.")

    strengths = smooth[candidates[:, 0], candidates[:, 1]]
    keep = np.argsort(strengths)[::-1][:expected_max]
    peaks_yx = candidates[keep]
    return np.column_stack([peaks_yx[:, 1], peaks_yx[:, 0]]).astype(float)


def estimate_spacing_and_axes(points_xy: np.ndarray):
    if len(points_xy) < 4:
        raise ValueError("At least 4 loaded atom peaks are required for 2D array fitting.")
    diffs = points_xy[:, None, :] - points_xy[None, :, :]
    dist = np.linalg.norm(diffs, axis=2)
    dist[dist == 0] = np.inf
    nearest = np.min(dist, axis=1)
    spacing = float(np.median(nearest))
    if not np.isfinite(spacing) or spacing <= 0:
        raise ValueError("Could not estimate array spacing.")

    i, j = np.where((dist > spacing * 0.65) & (dist < spacing * 1.35))
    if len(i) < 4:
        raise ValueError("Not enough nearest-neighbor pairs to estimate array rotation.")
    vectors = diffs[i, j]
    angles = np.arctan2(vectors[:, 1], vectors[:, 0])
    fourfold = np.exp(4j * angles)
    axis_angle = 0.25 * np.angle(np.mean(fourfold))
    e_col = np.array([np.cos(axis_angle), np.sin(axis_angle)])
    e_row = np.array([-np.sin(axis_angle), np.cos(axis_angle)])

    if abs(e_col[0]) < abs(e_row[0]):
        e_col, e_row = e_row, e_col
    if e_col[0] < 0:
        e_col = -e_col
    if e_row[1] < 0:
        e_row = -e_row
    return spacing, e_col, e_row


def fit_axis_grid(values: np.ndarray, count: int, nominal_spacing: float):
    if count <= 0:
        raise ValueError("Array row/column count must be positive.")
    best = None
    for spacing in np.linspace(nominal_spacing * 0.86, nominal_spacing * 1.14, 121):
        start_guess = np.percentile(values, 3)
        for offset in np.linspace(start_guess - 0.55 * spacing, start_guess + 0.55 * spacing, 81):
            q = (values - offset) / spacing
            idx = np.rint(q)
            outside = (idx < 0) | (idx > count - 1)
            err = np.abs(q - idx) * spacing
            score = np.mean(np.minimum(err, spacing) ** 2) + outside.mean() * spacing**2
            if best is None or score < best[0]:
                best = (score, offset, spacing)
    return best[1], best[2]


def fit_rotated_grid(points_xy: np.ndarray, rows: int, cols: int):
    nominal_spacing, e_col, e_row = estimate_spacing_and_axes(points_xy)
    u = points_xy @ e_col
    v = points_xy @ e_row
    col0, col_spacing = fit_axis_grid(u, cols, nominal_spacing)
    row0, row_spacing = fit_axis_grid(v, rows, nominal_spacing)

    grid = []
    for row in range(rows):
        for col in range(cols):
            xy = e_col * (col0 + col * col_spacing) + e_row * (row0 + row * row_spacing)
            grid.append((row, col, float(xy[0]), float(xy[1])))
    fit_info = {
        "angle_deg": float(np.rad2deg(np.arctan2(e_col[1], e_col[0]))),
        "col_spacing": float(col_spacing),
        "row_spacing": float(row_spacing),
        "loaded_peaks": int(len(points_xy)),
    }
    return grid, fit_info


def ordered_indices(rows: int, cols: int, mode: str, row_order: str, col_order: str, major: str):
    row_values = list(range(rows))
    col_values = list(range(cols))
    if row_order == "bottom-to-top":
        row_values.reverse()
    if col_order == "right-to-left":
        col_values.reverse()

    sequence = []
    if major == "columns":
        for col_index, col in enumerate(col_values):
            current_rows = row_values.copy()
            if mode == "snake" and col_index % 2 == 1:
                current_rows.reverse()
            for row in current_rows:
                sequence.append((row, col))
    else:
        for row_index, row in enumerate(row_values):
            current_cols = col_values.copy()
            if mode == "snake" and row_index % 2 == 1:
                current_cols.reverse()
            for col in current_cols:
                sequence.append((row, col))
    return sequence


def assign_site_ids(grid, rows: int, cols: int, mode: str, row_order: str, col_order: str, major: str):
    by_cell = {(row, col): (x, y) for row, col, x, y in grid}
    sites = []
    for site_id, (row, col) in enumerate(ordered_indices(rows, cols, mode, row_order, col_order, major)):
        x, y = by_cell[(row, col)]
        sites.append(ArraySite(site_id, row, col, x, y))
    return sites


def fit_numbered_array(
    image: np.ndarray,
    rows: int,
    cols: int,
    mode: str = "row-major",
    row_order: str = "top-to-bottom",
    col_order: str = "left-to-right",
    major: str = "rows",
):
    points_xy = detect_bright_peaks(image, expected_max=rows * cols)
    if len(points_xy) < max(4, rows * cols // 3):
        raise ValueError("可信峰不足，请增加平均帧数。")
    grid, fit_info = fit_rotated_grid(points_xy, rows, cols)
    distances, ids = ndimage.closest_sites([site[2:] for site in grid],points_xy)
    tolerance = .25 * min(fit_info['col_spacing'], fit_info['row_spacing'])
    if len(set(ids[distances < tolerance])) < len(points_xy)*.85:
        raise ValueError("二维拟合与峰位置不符，请检查阵列尺寸。")
    sites = assign_site_ids(grid, rows, cols, mode, row_order, col_order, major)
    return sites, fit_info
