import json
import re
from pathlib import Path
import numpy as np
from PIL import Image
from AAC.atomfind import atomfind
from AAC.array_roi_2d import fit_numbered_array


def solve(folder, step, count, grid, vertical, reverse, calibration_width=0, gaussian=True):
    if not folder.strip() or step < 1:
        raise ValueError("请选择 TIFF 目录并输入正整数周期。")
    files = sorted((f for f in Path(folder).iterdir() if f.suffix.lower() in ('.tif', '.tiff')
                    and f.name.lower() != 'atomroi_mean_image.tif'),
                   key=lambda f: [int(t) if t.isdigit() else t.lower() for t in re.split(r'(\d+)', f.name)])
    if not files:
        raise ValueError("目录中没有 TIFF 图像。")
    selected = files[::step]
    for i, path in enumerate(selected):
        with Image.open(path) as im:
            if im.width * im.height > 16777216:
                raise ValueError("单帧超过 16 MP。")
            frame = np.asarray(im, dtype=np.float64)
        if frame.ndim != 2 or not np.isfinite(frame).all():
            raise ValueError(f"{path.name} 需要有效单通道图像。")
        if not i:
            total = np.zeros_like(frame)
        if frame.shape != total.shape:
            raise ValueError(f"{path.name} 尺寸与首帧不同。")
        total += frame
    mean = (total / len(selected)).astype(np.float32)
    if grid:
        if min(grid['rows'], grid['cols']) < 2 or grid['rows'] * grid['cols'] > 1024:
            raise ValueError("二维阵列行列至少为 2，总数不超过 1024。")
        sites, info = fit_numbered_array(mean, **grid)
        xy = np.array([(s.x, s.y) for s in sites])
        title = f"2D  |  {info['loaded_peaks']} peaks  |  {info['angle_deg']:.2f} deg"
    else:
        x, y = atomfind(mean, count)
        idx = np.lexsort((x, y) if vertical else (y, x))
        xy = np.column_stack((x, y))[idx[::-1] if reverse else idx]
        title = "1D"
    if not np.all((xy >= 2) & (xy < np.array(mean.shape[::-1]) - 2)):
        raise ValueError("峰位置超出可用范围。")
    extra = {}
    if calibration_width:
        from calibration import calibrate
        extra = calibrate(selected,xy,calibration_width,mean.shape,gaussian)
    return dict(mean=mean, xy=xy, **extra, title=f"{title}  |  {len(selected)} frames  |  {len(xy)} sites")


def run(directory):
    root = Path(directory)
    try:
        options = json.loads((root/'input.json').read_text(encoding='utf8'))
        np.savez(root/'result.npz', **solve(**options))
    except Exception as exc:
        (root/'error.txt').write_text(str(exc), encoding='utf8')
