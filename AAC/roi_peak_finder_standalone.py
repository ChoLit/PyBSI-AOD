from __future__ import annotations

import argparse
import csv
import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scipy import ndimage


@dataclass
class RoiSite:
    site_id: int
    row: int
    col: int
    x: float
    y: float


def natural_key(path: Path):
    parts = re.split(r"(\d+)", path.stem)
    return [int(part) if part.isdigit() else part.lower() for part in parts]


def load_mean_image(path: Path, step: int = 1):
    if path.is_dir():
        files = sorted(path.glob("*.tif"), key=natural_key)
        files += sorted(path.glob("*.tiff"), key=natural_key)
        files = files[0:: max(1, step)]
        if not files:
            raise ValueError(f"No tif/tiff files found in {path}")
        acc = None
        for file in files:
            img = np.asarray(Image.open(file), dtype=np.float64)
            if img.ndim == 3:
                img = img[..., 0]
            if acc is None:
                acc = np.zeros_like(img, dtype=np.float64)
            acc += img
        return acc / len(files), files

    img = np.asarray(Image.open(path), dtype=np.float64)
    if img.ndim == 3:
        img = img[..., 0]
    return img, [path]


def detect_bright_peaks(image: np.ndarray, expected_max: int, percentile: float = 99.2):
    smooth = ndimage.gaussian_filter(image.astype(np.float32), 1.0)
    local_max = smooth == ndimage.maximum_filter(smooth, size=9)
    threshold = np.percentile(smooth, percentile)
    candidates = np.argwhere(local_max & (smooth > threshold))
    if candidates.size == 0:
        raise ValueError("No bright peaks were detected.")

    strengths = smooth[candidates[:, 0], candidates[:, 1]]
    keep = np.argsort(strengths)[::-1][:expected_max]
    peaks_yx = candidates[keep]
    return np.column_stack([peaks_yx[:, 1], peaks_yx[:, 0]]).astype(float)


def estimate_spacing_and_axes(points_xy: np.ndarray):
    if len(points_xy) < 4:
        raise ValueError("At least 4 loaded peaks are required for 2D fitting.")
    diffs = points_xy[:, None, :] - points_xy[None, :, :]
    dist = np.linalg.norm(diffs, axis=2)
    dist[dist == 0] = np.inf
    spacing = float(np.median(np.min(dist, axis=1)))
    if not np.isfinite(spacing) or spacing <= 0:
        raise ValueError("Could not estimate array spacing.")

    i, j = np.where((dist > spacing * 0.65) & (dist < spacing * 1.35))
    if len(i) < 4:
        raise ValueError("Not enough nearest-neighbor pairs to estimate rotation.")
    vectors = diffs[i, j]
    angles = np.arctan2(vectors[:, 1], vectors[:, 0])
    axis_angle = 0.25 * np.angle(np.mean(np.exp(4j * angles)))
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


def ordered_cells(rows: int, cols: int, mode: str, major: str, row_order: str, col_order: str):
    row_values = list(range(rows))
    col_values = list(range(cols))
    if row_order == "bottom-to-top":
        row_values.reverse()
    if col_order == "right-to-left":
        col_values.reverse()

    cells = []
    if major == "columns":
        for col_index, col in enumerate(col_values):
            current_rows = row_values.copy()
            if mode == "snake" and col_index % 2 == 1:
                current_rows.reverse()
            for row in current_rows:
                cells.append((row, col))
    else:
        for row_index, row in enumerate(row_values):
            current_cols = col_values.copy()
            if mode == "snake" and row_index % 2 == 1:
                current_cols.reverse()
            for col in current_cols:
                cells.append((row, col))
    return cells


def number_sites(grid, rows: int, cols: int, mode: str, major: str, row_order: str, col_order: str):
    by_cell = {(row, col): (x, y) for row, col, x, y in grid}
    sites = []
    for site_id, (row, col) in enumerate(ordered_cells(rows, cols, mode, major, row_order, col_order)):
        x, y = by_cell[(row, col)]
        sites.append(RoiSite(site_id, row, col, x, y))
    return sites


def find_2d_rois(
    image: np.ndarray,
    rows: int,
    cols: int,
    mode: str = "row-major",
    major: str = "rows",
    row_order: str = "top-to-bottom",
    col_order: str = "left-to-right",
    percentile: float = 99.2,
):
    peaks = detect_bright_peaks(image, rows * cols, percentile=percentile)
    grid, fit_info = fit_rotated_grid(peaks, rows, cols)
    sites = number_sites(grid, rows, cols, mode, major, row_order, col_order)
    return sites, fit_info, peaks


def save_csv(path: Path, sites: list[RoiSite]):
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["id", "row", "col", "x", "y"])
        for site in sites:
            writer.writerow([site.site_id, site.row, site.col, f"{site.x:.6f}", f"{site.y:.6f}"])


def save_overlay(path: Path, image: np.ndarray, sites: list[RoiSite], fit_info: dict):
    norm = image.astype(np.float32)
    low, high = np.percentile(norm, (1, 99.85))
    norm = np.clip((norm - low) / max(1.0, high - low), 0, 1)
    rgb = np.dstack([norm * 36, norm * 210, norm * 255]).astype(np.uint8)
    canvas = Image.fromarray(rgb, "RGB")
    draw = ImageDraw.Draw(canvas)
    try:
        font = ImageFont.truetype("C:/Windows/Fonts/consolab.ttf", 14)
    except OSError:
        font = ImageFont.load_default()

    for site in sites:
        r = 8
        draw.ellipse((site.x - r, site.y - r, site.x + r, site.y + r), outline=(90, 255, 160), width=2)
        draw.text((site.x + 8, site.y - 10), str(site.site_id), font=font, fill=(120, 245, 255))
    draw.text(
        (16, 16),
        f"angle={fit_info['angle_deg']:.2f} deg  dx={fit_info['col_spacing']:.2f}  dy={fit_info['row_spacing']:.2f}",
        font=font,
        fill=(230, 250, 255),
    )
    canvas.save(path)


def main():
    parser = argparse.ArgumentParser(description="Standalone 2D atom ROI peak finder.")
    parser.add_argument("input", help="A tif image or a folder containing tif/tiff frames.")
    parser.add_argument("--rows", type=int, required=True, help="Number of array rows.")
    parser.add_argument("--cols", type=int, required=True, help="Number of array columns.")
    parser.add_argument("--step", type=int, default=1, help="Use every N frames when input is a folder.")
    parser.add_argument("--mode", choices=["row-major", "snake"], default="row-major")
    parser.add_argument("--major", choices=["rows", "columns"], default="rows")
    parser.add_argument("--row-order", choices=["top-to-bottom", "bottom-to-top"], default="top-to-bottom")
    parser.add_argument("--col-order", choices=["left-to-right", "right-to-left"], default="left-to-right")
    parser.add_argument("--percentile", type=float, default=99.2, help="Peak threshold percentile.")
    parser.add_argument("--out", default="roi_result", help="Output file prefix.")
    args = parser.parse_args()

    image, files = load_mean_image(Path(args.input), step=args.step)
    sites, fit_info, peaks = find_2d_rois(
        image,
        rows=args.rows,
        cols=args.cols,
        mode=args.mode,
        major=args.major,
        row_order=args.row_order,
        col_order=args.col_order,
        percentile=args.percentile,
    )

    out_prefix = Path(args.out)
    save_csv(out_prefix.with_suffix(".csv"), sites)
    Image.fromarray(image.astype(np.float32)).save(out_prefix.with_name(out_prefix.name + "_mean.tif"))
    save_overlay(out_prefix.with_name(out_prefix.name + "_overlay.png"), image, sites, fit_info)

    print(f"Input frames used: {len(files)}")
    print(f"Detected bright peaks: {len(peaks)}")
    print(f"Fit angle: {fit_info['angle_deg']:.3f} deg")
    print(f"Column spacing: {fit_info['col_spacing']:.3f} px")
    print(f"Row spacing: {fit_info['row_spacing']:.3f} px")
    print(f"Saved: {out_prefix.with_suffix('.csv')}")
    print(f"Saved: {out_prefix.with_name(out_prefix.name + '_mean.tif')}")
    print(f"Saved: {out_prefix.with_name(out_prefix.name + '_overlay.png')}")


if __name__ == "__main__":
    main()
