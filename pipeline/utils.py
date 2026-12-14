"""강의 3–5. 필터링, 미분 및 보간을 공유한다. 배열 인덱스는 [y, x]다."""

import numpy as np


def correlate(image, kernel):
    """2차원 영상과 홀수 커널의 교차상관을 입력 크기로 반환한다."""
    k = np.asarray(kernel, np.float32)
    h, w = k.shape
    padded = np.pad(image, ((h // 2,) * 2, (w // 2,) * 2), mode="reflect")
    windows = np.lib.stride_tricks.sliding_window_view(padded, k.shape)
    return np.einsum("ijuv,uv->ij", windows, k)


def gaussian(image, sigma, radius=None):
    """입력 영상을 합이 1인 가우시안으로 두 축에 걸쳐 평활화한다."""
    if sigma <= 0:
        raise ValueError("sigma는 양수여야 합니다")
    r = int(np.ceil(3 * sigma)) if radius is None else radius
    k = np.exp(-0.5 * (np.arange(-r, r + 1) / sigma) ** 2)
    k /= k.sum()
    return correlate(correlate(image, k[None, :]), k[:, None])


def gradient(image):
    """회색 영상에서 오른쪽과 아래 방향의 Sobel 미분을 반환한다."""
    k = np.array([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]]) / 8
    return correlate(image, k), correlate(image, k.T)


def polar(x, y):
    """두 미분 성분을 크기와 시계 방향 각도(도)로 변환한다."""
    return np.hypot(x, y), np.degrees(np.arctan2(y, x)) % 360


def neighbors(x, y, method):
    """보간 및 splatting에 공통으로 쓸 (열,행,가중치)를 생성한다."""
    if method == "nearest":
        yield np.floor(x + 0.5).astype(int), np.floor(y + 0.5).astype(
            int
        ), np.ones_like(x)
        return
    if method != "bilinear":
        raise ValueError(method)
    i, j = np.floor(x).astype(int), np.floor(y).astype(int)
    dx, dy = x - i, y - j
    for u, a in enumerate((1 - dx, dx)):
        for v, b in enumerate((1 - dy, dy)):
            yield i + u, j + v, a * b


def sample(image, x, y, method="bilinear"):
    """유효 좌표 배열에서 회색 또는 컬러 값을 읽는다. 끝 픽셀은 복제한다."""
    h, w = image.shape[:2]
    return sum(
        image[j.clip(0, h - 1), i.clip(0, w - 1)]
        * (a if image.ndim == 2 else a[..., None])
        for i, j, a in neighbors(x, y, method)
    )
