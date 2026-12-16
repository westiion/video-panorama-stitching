"""E5. 같은 투영과 캔버스에서 블렌딩 전 픽셀 누락을 측정한다."""
import json
from time import perf_counter

import cv2
import numpy as np
from PIL import Image

from pipeline.chaining import chain_homographies, compute_canvas_bounds
from pipeline.homography import ransac, project_points
from pipeline.matching import match_features
from pipeline.warping import warp
from .E1a import ROOT, write_csv
from .E2 import extract

METHODS = dict(A=("forward", "nearest"), B=("forward", "bilinear"),
               C=("inverse", "nearest"), D=("inverse", "bilinear"))
# 0 배경, 1 내부 hole, 2 외부 기여, 3 내부 채움
PALETTE = [16, 28, 43, 255, 64, 106, 255, 193, 48, 79, 201, 184]


def coverage(shape, H, canvas):
    """독립 역투영으로 예상 영역을 표시한다. 1~3은 국소 면적 배율 구간이다."""
    h, w = shape[:2]
    inv = np.linalg.inv(H)
    area = abs(np.linalg.det(inv))
    result = np.zeros(canvas, np.uint8)
    x = np.arange(canvas[1], dtype=float)[None, :]
    for y0 in range(0, canvas[0], 32):
        y = np.arange(y0, min(y0+32, canvas[0]), dtype=float)[:, None]
        u, v, z = (a*x + b*y + c for a, b, c in inv)
        valid = np.isfinite(z) & (abs(z) > 1e-12)
        np.divide(u, z, out=u, where=valid)
        np.divide(v, z, out=v, where=valid)
        valid &= (u >= -1e-7) & (u <= w-1+1e-7) & (v >= -1e-7) & (v <= h-1+1e-7)
        # 원본→목표의 국소 면적 배율은 역투영 야코비안 행렬식 절댓값의 역수다.
        scale = abs(z[valid])**3 / area
        result[y0:y0+32][valid] = 1 + (scale > 1+1e-9).astype(np.uint8) + (scale > 4)
    return result


def classify(expected, filled):
    labels = expected.astype(np.uint8)
    labels[filled] += 2
    return labels


def geometry(images):
    features = [extract(cv2.cvtColor(im, cv2.COLOR_BGR2GRAY)) for im in images]
    pairs = []
    for a, b in zip(features, features[1:]):
        matches = match_features(a.desc, b.desc, 0.6)
        model = ransac(a.xy[matches[:, 0]], b.xy[matches[:, 1]], iterations=500,
                       threshold=10, seed=0, normalize=True, refit=True)
        pairs.append(model["H"])
    transforms = chain_homographies(pairs, reference=1)
    for i, H in enumerate(transforms):
        if not np.isfinite(H).all() or np.linalg.matrix_rank(H) != 3:
            raise ValueError(f"Frame {i} 비정상 변환")
    canvas, T = compute_canvas_bounds([im.shape for im in images], transforms)
    return canvas, [T @ g for g in transforms], pairs


def save_frame(folder, stem, out, labels):
    # float 영상을 작은 행 묶음씩 저장용 8비트로 바꾼다.
    pixels = np.empty(out.shape, np.uint8)
    for i in range(0, len(out), 64):
        block = out[i:i+64]
        if not np.isfinite(block).all():
            raise ValueError(f"{stem} 비유한 색상")
        pixels[i:i+64] = np.rint(block).clip(0, 255)
    if not cv2.imwrite(str(folder / f"{stem}.png"), pixels):
        raise OSError(stem)
    mask = Image.fromarray(labels)
    mask.putpalette(PALETTE)
    mask.save(folder / f"{stem}_mask.png")


def measure(frame, image, H, canvas, folder):
    zones = coverage(image.shape, H, canvas)
    expected = zones != 0
    count = int(expected.sum())
    if not count:
        raise ValueError(f"Frame {frame} 예상 영역 없음")
    for name, (method, interpolation) in METHODS.items():
        start = perf_counter()
        out, filled = warp(image, H, canvas, method, interpolation)
        elapsed = (perf_counter()-start)*1000
        labels = classify(expected, filled)
        _, holes, outside, inside = map(int, np.bincount(labels.ravel(), minlength=4))
        if inside+holes != count or inside+outside != int(filled.sum()):
            raise ValueError("마스크 집계 불일치")
        save_frame(folder, f"f{frame}_{name}", out, labels)
        del out, filled
        row = dict(frame=frame, condition=name, method=method, interpolation=interpolation,
                   expected=count, inside=inside, holes=holes, hole_pct=100*holes/count,
                   outside=outside, warp_ms=elapsed, width=canvas[1], height=canvas[0],
                   H=json.dumps(H.tolist()))
        for k in (1, 2, 3):
            region = zones == k
            row[f"area{k}"] = int(region.sum())
            row[f"holes{k}"] = int(np.count_nonzero((labels == 1) & region))
        del labels, region
        yield row


def summarize(rows):
    for name in METHODS:
        group = [r for r in rows if r["condition"] == name]
        fields = ("expected", "inside", "holes", "outside", "warp_ms",
                  "area1", "holes1", "area2", "holes2", "area3", "holes3")
        totals = {k: sum(r[k] for r in group) for k in fields}
        yield dict(condition=name, **totals, hole_pct=100*totals["holes"]/totals["expected"],
                   mean_ms=totals["warp_ms"]/len(group))


def run():
    from .e5_figures import figures
    start = perf_counter()
    stats, folder = ROOT / "results/statistics", ROOT / "results/figures/E5"
    for path in (stats, folder / "frames"):
        path.mkdir(parents=True, exist_ok=True)
    images = [cv2.imread(str(ROOT / f"data/frames/set1/frame_{i:03d}.jpg")) for i in range(4)]
    if any(im is None or im.shape[:2] != (720, 1280) for im in images):
        raise ValueError("Set 1 입력 확인 필요")
    canvas, transforms, pairs = geometry(images)
    print("canvas (h,w)", canvas, flush=True)
    metadata = dict(reference=1, canvas_hw=canvas, pair_H=[h.tolist() for h in pairs],
                    frame_H=[h.tolist() for h in transforms])
    (stats/"E5_geometry.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    rows = []
    for i, (image, H) in enumerate(zip(images, transforms)):
        for row in measure(i, image, H, canvas, folder/"frames"):
            rows.append(row)
            print(i, row["condition"], row["holes"], flush=True)
    summary = list(summarize(rows))
    write_csv(stats/"E5.csv", rows)
    write_csv(stats/"E5_summary.csv", summary)
    center = project_points(transforms[3], np.array([[929, 270]]))[0]
    figures(folder, summary, tuple(np.rint(center).astype(int)))
    print(f"E5 | 16 warps | {perf_counter()-start:.3f} s")
