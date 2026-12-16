"""강의 6 pp. 86–91 및 과제 §2.2. 회전 격자를 사용하는 기본 SIFT 기술자."""

import numpy as np
from .utils import gradient, polar, sample


def histogram(mag, angle, bins):
    """크기와 각도의 각 행을 bins개 방향별 크기 합으로 변환한다."""
    index = np.floor(angle * bins / 360 + 0.5).astype(int) % bins
    # 행마다 빈 번호를 옮겨 한 번의 bincount로 독립 집계한다.
    index += np.arange(len(mag))[:, None] * bins
    return np.bincount(index.ravel(), mag.ravel(), minlength=len(mag) * bins).reshape(
        -1, bins
    )


def _linear_neighbors(position):
    lower = np.floor(position).astype(int)
    frac = position - lower
    return ((lower, 1 - frac), (lower + 1, frac))


def _spatial_votes():
    # Positions in the canonical descriptor grid, independent of octave or scale.
    y, x = (np.indices((16, 16)).reshape(2, -1) + 0.5) / 4 - 0.5
    for row, wy in _linear_neighbors(y):
        for col, wx in _linear_neighbors(x):
            keep = (0 <= row) & (row < 4) & (0 <= col) & (col < 4)
            yield np.flatnonzero(keep), 8 * (4 * row[keep] + col[keep]), (wx * wy)[keep]


_SPATIAL_VOTES = tuple(_spatial_votes())


def trilinear_histogram(mag, angle):
    """Lowe (2004) §6.1. N×256 samples to N×128 bins, without normalization."""
    n = len(mag)
    offsets = 128 * np.arange(n)[:, None]
    out = np.zeros(n * 128)
    for direction, weight in _linear_neighbors(angle / 45.0):
        bins = direction % 8 + offsets
        vote = mag * weight
        for ids, cells, spatial in _SPATIAL_VOTES:
            # Off-grid votes are omitted rather than moved to the edge.
            index = bins[:, ids] + cells
            out += np.bincount(index.ravel(), (vote[:, ids] * spatial).ravel(),
                               minlength=n * 128)
    return out.reshape(n, 128)


def describe(points, pyramid, *, scale_adaptive=False, trilinear=False, return_indices=False):
    """간격과 기술자 빈 보간을 독립적으로 선택한다. 기본값은 고정 격자와 단일 빈이다."""
    desc = np.zeros((len(points), 128), np.float32)
    grid = np.mgrid[:16, :16].reshape(2, -1) - 7.5
    for o, s in np.unique(points[:, 2:4].astype(int), axis=0):
        image = pyramid[o][s]
        h, w = image.shape
        x, y = points[:, :2].T / 2**o
        # SIFT uses S+3 Gaussian images. Level 2 anchors the baseline step.
        # Both orientation and descriptor grids are already in octave pixels.
        step = 2 ** ((int(s) - 2) / (len(pyramid[o]) - 3)) if scale_adaptive else 1
        v, u = grid * step
        margin = int(np.ceil(7.5 * np.sqrt(2) * step))
        # 회전 후에도 네 모서리가 영상 안에 있는 점만 쓴다.
        ids = np.flatnonzero(
            (points[:, 2] == o)
            & (points[:, 3] == s)
            & (x >= margin)
            & (x <= w - 1 - margin)
            & (y >= margin)
            & (y <= h - 1 - margin)
        )
        gx, gy = gradient(image)
        for start in range(0, len(ids), 256):
            idx = ids[start : start + 256]
            cx, cy = x[idx, None], y[idx, None]

            def patch(a, b):
                """격자 위치에서 미분을 보간해 크기와 각도를 구한다."""
                return polar(sample(gx, a, b), sample(gy, a, b))

            mag, angle = patch(cx + u, cy + v)
            peak = histogram(mag, angle, 36).argmax(1)[:, None] * 10
            c, t = np.cos(np.radians(peak)), np.sin(np.radians(peak))
            # 위치만 회전해 원래 축의 미분을 읽고 방향에서는 한 번만 뺀다.
            mag, angle = patch(cx + c * u - t * v, cy + t * u + c * v)

            def cells(a):
                """격자를 셀 행·셀 열 순으로 바꿔 한 행에 16개 표본을 모은다."""
                return (
                    a.reshape(-1, 4, 4, 4, 4).transpose(0, 1, 3, 2, 4).reshape(-1, 16)
                )

            if trilinear:
                desc[idx] = trilinear_histogram(mag, angle - peak)
            else:
                desc[idx] = histogram(cells(mag), cells(angle - peak), 8).reshape(-1, 128)
    norm = np.linalg.norm(desc, axis=1)
    valid = norm > 0
    result = points[valid], desc[valid] / norm[valid, None]
    if return_indices:
        return (*result, np.flatnonzero(valid))
    return result
