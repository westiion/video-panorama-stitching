"""강의 7의 두 영상 변환을 과제 §2.2의 다중 프레임으로 확장한다."""

import numpy as np
from .homography import project_points


def chain_homographies(pairs, reference="middle"):
    """인접 변환 N−1개를 기준 프레임으로 향하는 변환 N개로 연결한다."""
    n = len(pairs) + 1
    r = {"middle": n // 2, "first": 0}.get(reference, reference)
    if not isinstance(r, int) or not 0 <= r < n:
        raise ValueError("잘못된 기준 프레임")
    G = [np.eye(3) for _ in range(n)]
    for i in range(r - 1, -1, -1):
        G[i] = G[i + 1] @ pairs[i]
    for i in range(r + 1, n):
        # 기준 오른쪽에서는 인접 변환의 방향을 뒤집는다.
        G[i] = G[i - 1] @ np.linalg.inv(pairs[i - 1])
    return G


def compute_canvas_bounds(shapes, G, max_pixels=24000000):
    """영상 크기 목록과 변환에서 캔버스 (높이, 너비)와 이동 행렬 T를 구한다."""
    corners = []
    for shape, H in zip(shapes, G):
        h, w = shape[:2]
        p = np.array([[0, 0], [w - 1, 0], [0, h - 1], [w - 1, h - 1]])
        z = p @ H[2, :2] + H[2, 2]
        if z.min() <= 0 <= z.max():
            raise ValueError("영상 내부에서 투영 분모가 0이 됩니다")
        corners.append(project_points(H, p))
    q = np.vstack(corners)
    # 정수 경계의 계산 오차가 바깥쪽 한 픽셀로 확대되지 않도록 한다.
    q = np.where(abs(q - np.rint(q)) < 1e-8, np.rint(q), q)
    x, y = np.floor(q.min(0))
    w, h = np.ceil(q.max(0)) - [x, y] + 1
    if not np.isfinite(w * h) or w * h > max_pixels:
        raise ValueError(f"캔버스 크기 초과 {w} × {h}")
    return (int(h), int(w)), np.array([[1, 0, -x], [0, 1, -y], [0, 0, 1]])
