"""Lecture 6 p.86~91 및 과제의 공간 회전. E1b 개선은 포함하지 않는다."""

import numpy as np
from .utils import gradient, polar, sample


def histogram(mag, angle, bins):
    """각 행에서 가장 가까운 방향 중심에 크기를 누적한다."""
    index = np.floor(angle * bins / 360 + 0.5).astype(int) % bins
    index += np.arange(len(mag))[:, None] * bins
    return np.bincount(index.ravel(), mag.ravel(), minlength=len(mag) * bins).reshape(
        -1, bins
    )


def describe(points, pyramid):
    """검출 결과를 받아 유효한 점 (N,5)과 같은 순서의 기술자 (N,128)를 반환한다."""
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
                return polar(sample(gx, a, b), sample(gy, a, b))

            mag, angle = patch(cx + u, cy + v)
            peak = histogram(mag, angle, 36).argmax(1)[:, None] * 10
            c, t = np.cos(np.radians(peak)), np.sin(np.radians(peak))
            # 위치만 회전해 원래 축의 미분을 읽고 방향에서는 한 번만 뺀다.
            mag, angle = patch(cx + c * u - t * v, cy + t * u + c * v)

            def cells(a):
                return (
                    a.reshape(-1, 4, 4, 4, 4).transpose(0, 1, 3, 2, 4).reshape(-1, 16)
                )

            desc[idx] = histogram(cells(mag), cells(angle - peak), 8).reshape(-1, 128)
    norm = np.linalg.norm(desc, axis=1)
    valid = norm > 0
    return points[valid], desc[valid] / norm[valid, None]
