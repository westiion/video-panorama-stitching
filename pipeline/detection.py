"""강의 6. 검출 결과는 [원본 x,y,옥타브,레벨,원본 sigma]와 Gaussian 피라미드."""

import numpy as np
from .utils import gaussian, gradient


def extrema(center, layers, radius=1):
    """중심을 제외한 모든 이웃에 대한 엄격한 최대/최소 여부."""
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
    """고정 스케일 Harris. threshold는 최대 응답의 비율이다."""
    x, y = gradient(image)
    a, b, c = (gaussian(t, sigma, radius) for t in (x * x, x * y, y * y))
    response = a * c - b * b - alpha * (a + c) ** 2
    peak, _ = extrema(response, [response], nms)
    j, i = np.where(peak & (response > max(0, threshold * response.max())))
    return np.column_stack((i, j, np.zeros((len(i), 2)), np.ones(len(i)))), [[image]]


def build_gaussian_pyramid(image, octaves=3, scales=3, sigma=1.6):
    """각 옥타브에서 sigma를 두 배까지 키운 레벨을 다음 옥타브로 넘긴다."""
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
    """과제 조건에 따라 DoG 26개 이웃의 극값을 대비로 선별한다."""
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
    """입력은 uint8 회색 영상 또는 [0,1] 실수 영상."""
    gray = image.astype(np.float32)
    if image.dtype == np.uint8:
        gray /= 255
    return {"harris": harris_detector, "sift": sift_detector}[method](gray, **params)
