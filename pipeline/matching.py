"""강의 6 pp. 93–95. 최근접 이웃과 거리비를 이용한 단방향 매칭."""

import numpy as np


def match_features(a, b, ratio_threshold=0.75):
    """두 기술자 배열에서 (K,2) 인덱스 쌍을 반환한다. None이면 비율 검사를 끈다."""
    if not len(a) or len(b) < (1 if ratio_threshold is None else 2):
        return np.empty((0, 2), int)
    b = b.astype(float)
    squared = (b * b).sum(1)
    matches = []
    for start in range(0, len(a), 256):
        block = a[start : start + 256].astype(float)
        d = (block * block).sum(1)[:, None] + squared - 2 * (block @ b.T)
        best = d.argmin(1)
        rows = np.arange(len(block))
        if ratio_threshold is not None:
            # 열 순서가 바뀌므로 최근접 인덱스는 앞에서 따로 저장한다.
            d.partition(1, axis=1)
            first, second = np.sqrt(d[:, :2].clip(0)).T
            rows = rows[(second > 0) & (first < ratio_threshold * second)]
        matches.append(np.column_stack((rows + start, best[rows])))
    return np.vstack(matches)
