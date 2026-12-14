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


def describe(points, pyramid):
    """점과 피라미드에서 유효점 (N,5)과 행이 대응하는 기술자 (N,128)를 구한다."""
    desc = np.zeros((len(points), 128), np.float32)
    v, u = np.mgrid[:16, :16].reshape(2, -1) - 7.5
    for o, s in np.unique(points[:, 2:4].astype(int), axis=0):
        image = pyramid[o][s]
        h, w = image.shape
        x, y = points[:, :2].T / 2**o
        # 회전 후에도 네 모서리가 영상 안에 있는 점만 쓴다.
        ids = np.flatnonzero(
            (points[:, 2] == o)
            & (points[:, 3] == s)
            & (x >= 11)
            & (x <= w - 12)
            & (y >= 11)
            & (y <= h - 12)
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

            desc[idx] = histogram(cells(mag), cells(angle - peak), 8).reshape(-1, 128)
    norm = np.linalg.norm(desc, axis=1)
    valid = norm > 0
    return points[valid], desc[valid] / norm[valid, None]
