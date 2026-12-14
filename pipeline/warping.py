"""강의 3 pp. 20–30, 강의 7 pp. 30–35. 원본 영상을 캔버스에 투영한다."""

import numpy as np
from .utils import sample, neighbors
from .homography import project_points


def mapped(shape, H):
    """격자와 H에서 유효한 평탄 인덱스와 변환된 x, y를 묶음별로 생성한다."""
    h, w = shape[:2]
    for start in range(0, h * w, 65536):
        ids = np.arange(start, min(start + 65536, h * w))
        xy = project_points(H, np.column_stack((ids % w, ids // w)))
        good = np.isfinite(xy).all(1)
        yield ids[good], xy[good, 0], xy[good, 1]


def inverse_warp(image, H, canvas_shape, interpolation="bilinear"):
    """캔버스를 역투영해 보간 영상과 원본 범위 마스크를 반환한다."""
    h, w = image.shape[:2]
    out = np.zeros(canvas_shape + image.shape[2:], np.float32)
    mask = np.zeros(canvas_shape, bool)
    for ids, x, y in mapped(canvas_shape, np.linalg.inv(H)):
        ok = (x >= -1e-7) & (x <= w - 1 + 1e-7) & (y >= -1e-7) & (y <= h - 1 + 1e-7)
        pos = np.unravel_index(ids[ok], canvas_shape)
        out[pos] = sample(image, x[ok], y[ok], interpolation)
        mask[pos] = True
    return out, mask


def forward_warp(image, H, canvas_shape, interpolation="bilinear", return_counts=False):
    """원본을 H로 분배해 영상과 마스크를 반환한다. 선택 시 기여 횟수도 반환한다."""
    h, w = canvas_shape
    out = np.zeros(canvas_shape + image.shape[2:], np.float32)
    weights = np.zeros(canvas_shape, np.float32)
    if return_counts:
        counts = np.zeros(canvas_shape, np.int32)
    for ids, x, y in mapped(image.shape, H):
        values = image[np.unravel_index(ids, image.shape[:2])]
        for i, j, a in neighbors(x, y, interpolation):
            ok = (i >= 0) & (i < w) & (j >= 0) & (j < h) & (a > 0)
            pos = j[ok], i[ok]
            # 같은 출력 위치가 반복되어도 기여를 모두 누적한다.
            np.add.at(weights, pos, a[ok])
            np.add.at(
                out, pos, values[ok] * (a[ok, None] if image.ndim == 3 else a[ok])
            )
            if return_counts:
                np.add.at(counts, pos, 1)
    mask = weights > 0
    divisor = weights[..., None] if image.ndim == 3 else weights
    np.divide(out, divisor, out=out, where=divisor > 0)
    return (out, mask, counts) if return_counts else (out, mask)


def warp(image, H, canvas_shape, method="inverse", interpolation="bilinear"):
    """원본→캔버스 H로 워핑한 실수 영상과 유효 마스크를 반환한다."""
    return {"forward": forward_warp, "inverse": inverse_warp}[method](
        image, H, canvas_shape, interpolation
    )
