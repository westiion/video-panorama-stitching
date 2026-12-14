"""강의 7 pp. 39–41, 49–59. 인접 프레임의 투영 변환 추정."""

import numpy as np


def project_points(H, points):
    """H로 (N,2) 점을 투영해 좌표를 반환한다. 분모가 작으면 NaN이다."""
    q = np.asarray(points) @ H[:, :2].T + H[:, 2]
    return np.divide(
        q[:, :2],
        q[:, 2:],
        out=np.full((len(q), 2), np.nan),
        where=abs(q[:, 2:]) > 1e-12,
    )


def normalize_points(p):
    """점 배열을 중심화해 평균 거리가 √2인 좌표와 행렬 T를 반환한다."""
    center = p.mean(0)
    distance = np.linalg.norm(p - center, axis=1).mean()
    if distance < 1e-12:
        raise ValueError("중복 좌표")
    s = np.sqrt(2) / distance
    x, y = -s * center
    return (p - center) * s, np.array([[s, 0, x], [0, s, y], [0, 0, 1]])


def compute_dlt(src, dst, normalize=True):
    """대응점 네 쌍 이상에서 DLT로 3×3 H를 구한다."""
    a, b = np.asarray(src, float), np.asarray(dst, float)
    if len(a) < 4 or a.shape != b.shape:
        raise ValueError("대응점 4쌍 이상 필요")
    if normalize:
        a, T = normalize_points(a)
        b, U = normalize_points(b)
    p = np.c_[a, np.ones(len(a))]
    A = np.zeros((2 * len(a), 9))
    A[::2, :3] = A[1::2, 3:6] = p
    # 대응점마다 목표 x, y에 해당하는 두 행을 차례로 쌓는다.
    A[:, 6:] = (-b[:, :, None] * p[:, None, :]).reshape(-1, 3)
    # AᵀA의 최소 고유벡터와 같다. 8×9일 때만 완전한 V가 필요하다.
    _, s, Vt = np.linalg.svd(A, full_matrices=len(a) == 4)
    if s[7] <= s[0] * 1e-12:
        raise ValueError("DLT 독립 제약 부족")
    H = Vt[-1].reshape(3, 3)
    if normalize:
        H = np.linalg.solve(U, H @ T)
    if np.linalg.matrix_rank(H) < 3:
        raise ValueError("특이 호모그래피")
    return H / (H[2, 2] if abs(H[2, 2]) > 1e-12 else np.linalg.norm(H))


def reprojection_error(H, src, dst):
    """H와 두 점 배열에서 픽셀 거리 배열을 구한다. 비유한 값은 무한대로 둔다."""
    e = np.linalg.norm(project_points(H, src) - dst, axis=1)
    return np.where(np.isfinite(e), e, np.inf)


def ransac(src, dst, iterations=500, threshold=3, seed=0, normalize=True, refit=True):
    """두 점 배열에서 최적 표본과 최종 모델의 H, 오차, 마스크 및 최적 회차를 반환한다."""
    src, dst = np.asarray(src, float), np.asarray(dst, float)
    if len(src) < 4 or src.shape != dst.shape:
        raise ValueError("매칭 4쌍 이상 필요")
    rng = np.random.default_rng(seed)
    best = (3, -np.inf)
    result = {}
    for i in range(iterations):
        ids = rng.choice(len(src), 4, replace=False)
        try:
            H = compute_dlt(src[ids], dst[ids], normalize)
        except (ValueError, np.linalg.LinAlgError):
            continue
        errors = reprojection_error(H, src, dst)
        mask = errors < threshold
        if mask.sum() < 4:
            continue
        score = (mask.sum(), -errors[mask].mean())
        if score > best:
            best = score
            result = dict(
                sample_H=H, sample_mask=mask, sample_errors=errors, best_iteration=i + 1
            )
    if not result:
        raise ValueError("RANSAC 유효 모델 없음")
    mask = result["sample_mask"]
    H = compute_dlt(src[mask], dst[mask], normalize) if refit else result["sample_H"]
    errors = reprojection_error(H, src, dst)
    return dict(result, H=H, errors=errors, mask=errors < threshold)
