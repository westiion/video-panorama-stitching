"""강의 6 pp. 53–60, 75–83. 고정 및 다중 스케일 특징점 검출."""

import numpy as np
from .utils import gaussian, gradient


def extrema(center, layers, radius=1):
    """중심 영상과 이웃 레이어에서 엄격한 최대·최소 마스크를 구한다."""
    h, w = center.shape
    high = np.ones_like(center, bool)
    low = high.copy()
    for layer in layers:
        p = np.pad(layer, radius, mode="edge")
        for i, j in np.ndindex(2 * radius + 1, 2 * radius + 1):
            if layer is center and i == j == radius:
                continue
            other = p[i : i + h, j : j + w]
            high &= center > other
            low &= center < other
    return high, low


def harris_detector(image, alpha=0.04, threshold=0.01, radius=3, sigma=1.5, nms=2):
    """회색 영상에서 Harris 점과 단일 레벨 피라미드를 반환한다."""
    x, y = gradient(image)
    a, b, c = (gaussian(t, sigma, radius) for t in (x * x, x * y, y * y))
    response = a * c - b * b - alpha * (a + c) ** 2
    peak, _ = extrema(response, [response], nms)
    j, i = np.where(peak & (response > max(0, threshold * response.max())))
    return np.column_stack((i, j, np.zeros((len(i), 2)), np.ones(len(i)))), [[image]]


def build_gaussian_pyramid(image, octaves=3, scales=3, sigma=1.6):
    """회색 영상을 옥타브별 Gaussian 레벨 목록으로 변환한다."""
    if octaves < 2 or scales < 1 or min(image.shape) < 3 * 2 ** (octaves - 1):
        raise ValueError("옥타브 수 또는 영상 크기를 확인하세요")
    base = gaussian(image, sigma)
    pyramid = []
    for _ in range(octaves):
        levels = [base]
        for s in range(1, scales + 3):
            # 가우시안 연속 적용 시 분산이 더해진다.
            delta = sigma * np.sqrt(2 ** (2 * s / scales) - 2 ** (2 * (s - 1) / scales))
            levels.append(gaussian(levels[-1], delta))
        pyramid.append(levels)
        base = levels[scales][::2, ::2]
    return pyramid


def sift_detector(image, octaves=3, scales=3, sigma=1.6, contrast=0.01):
    """회색 영상에서 26개 이웃을 비교해 DoG 극점과 피라미드를 반환한다."""
    pyramid = build_gaussian_pyramid(image, octaves, scales, sigma)
    rows = []
    for o, levels in enumerate(pyramid):
        dogs = [b - a for a, b in zip(levels, levels[1:])]
        for s in range(1, len(dogs) - 1):
            d = dogs[s]
            hi, lo = extrema(d, dogs[s - 1 : s + 2])
            y, x = np.where((hi | lo) & (abs(d) > contrast))
            rows.append(
                np.column_stack(
                    (
                        x * 2**o,
                        y * 2**o,
                        np.tile([o, s, sigma * 2 ** (o + s / scales)], (len(x), 1)),
                    )
                )
            )
    return np.vstack(rows), pyramid


def detect(image, method="sift", **params):
    """회색 영상에서 [x, y, 옥타브, 레벨, 원본 단위 σ] 행과 피라미드를 구한다."""
    gray = image.astype(np.float32)
    if image.dtype == np.uint8:
        gray /= 255
    return {"harris": harris_detector, "sift": sift_detector}[method](gray, **params)
