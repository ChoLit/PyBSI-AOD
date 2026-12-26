"""Bounded detection for averaged monochrome camera frames."""
import numpy as np
from AAC import compact_math as ndi


def atomfind(img, array_size, max_iterations=None):
    n = int(array_size)
    a = np.asarray(img, dtype=np.float32)
    if not 1 <= n <= 4096 or a.ndim != 2 or min(a.shape) < 5:
        raise ValueError("请检查灰度图像和阱数（1–4096）。")
    if not np.isfinite(a).all() or np.ptp(a) == 0:
        raise ValueError("图像无对比度或有无效像素。")
    # Local contrast suppresses slow illumination gradients.
    s = ndi.gaussian_filter(a, 1.) - ndi.gaussian_filter(a, 5.)
    base = np.median(s)
    noise = 1.4826 * np.median(np.abs(s - base))
    limit = base + max(5 * noise, 0.015 * (s.max() - base))
    mask = (s > limit) & (s == ndi.maximum_filter(s, size=7))
    mask[:2] = mask[-2:] = False
    mask[:, :2] = mask[:, -2:] = False
    labels, count = ndi.label(mask, np.ones((3, 3)))
    if count > max(10000, n * 20):
        raise ValueError("候选点过多，请检查噪声或缩小相机 ROI。")
    # Collapse a flat maximum to one pixel and reject isolated hot pixels.
    peaks = []
    for ys, xs in ndi.find_objects(labels):
        y, x = (ys.start + ys.stop - 1)//2, (xs.start + xs.stop - 1)//2
        patch = a[y-2:y+3, x-2:x+3]
        weights = np.maximum(patch - np.median(patch), 0)
        if weights.sum() > 1.6 * weights.max():
            peaks.append((s[y, x], x, y))
    peaks.sort(reverse=True)
    if len(peaks) < n:
        raise ValueError(f"只找到 {len(peaks)} 个可信峰，需要 {n} 个。请检查周期、阱数或增加平均帧数。")
    if len(peaks) > n and peaks[n][0] >= .95 * peaks[n-1][0]:
        raise ValueError(f"{len(peaks)} 个候选峰中强度接近，无法可靠选出 {n} 个。")
    return np.asarray([p[1:] for p in peaks[:n]], dtype=float).T
