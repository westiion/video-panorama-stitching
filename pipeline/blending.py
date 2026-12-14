"""강의 7 p.36. 수평 촬영을 가정한 행별 선형 블렌딩."""

import numpy as np


def create_alpha_map(left, right, band=None):
    """첫 마스크의 가중치. band=None은 전체 겹침, 0은 hard seam."""
    if band is not None and band < 0:
        raise ValueError("음수 밴드 폭")

    def center(mask):
        x = np.flatnonzero(mask.any(0))
        if not len(x):
            raise ValueError("워핑 유효 영역 없음")
        return (x[0] + x[-1]) / 2

    direction = 1 if center(right) >= center(left) else -1
    alpha = left.astype(np.float32)
    for y, row in enumerate(left & right):
        x = np.flatnonzero(row)
        if not len(x):
            continue
        span = x[-1] - x[0]
        offset = direction * (x - (x[0] + x[-1]) / 2)
        width = span if band is None else min(span, band)
        if band == 0:
            alpha[y, x] = offset < 0
        else:
            alpha[y, x] = np.clip(0.5 - offset / max(1, width), 0, 1)
    return alpha


def blend_images(a, b, ma, mb, band=None):
    """입력 순서대로 합성하고 마스크 합집합과 첫 영상의 α를 반환한다."""
    alpha = create_alpha_map(ma, mb, band)
    weight = alpha[..., None] if a.ndim == 3 else alpha
    valid = ma | mb
    out = weight * a + (1 - weight) * b
    out[~valid] = 0
    return out, valid, alpha
