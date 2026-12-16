"""E2. Set 1의 동일한 V2 기술자에 거리비 조건만 바꾸어 적용한다."""
import json
import math
from statistics import mean
from time import perf_counter

import cv2
import numpy as np

from pipeline.detection import detect
from pipeline.description import describe
from pipeline.homography import ransac, reprojection_error
from pipeline.matching import match_features
from .E1a import ROOT, Features, write_csv
from .e2_figures import charts, comparison

# 느슨한 조건부터 순서대로 부분집합 여부를 검증한다.
RATIOS = {"Off": None, "0.9": 0.9, "0.75": 0.75, "0.6": 0.6}
CONFIG = dict(iterations=500, threshold=3, seed=0, normalize=True, refit=True)
P = 0.99


def needed(w):
    if w == 0:
        return math.inf
    if w == 1:
        return 1
    return math.ceil(math.log1p(-P) / math.log1p(-(w**4)))


def extract(gray):
    raw, pyramid = detect(gray, "sift")
    points, desc = describe(raw, pyramid, scale_adaptive=True, trilinear=True)
    if desc.shape != (len(points), 128) or not np.isfinite(desc).all():
        raise ValueError("V2 기술자 확인 필요")
    return Features(len(raw), points[:, :2], points[:, 2].astype(int), desc)


def evaluate(src, dst, checks):
    n = len(src)
    row = dict(matches=n, inliers=None, outliers=None, inlier_ratio=None,
               needed_99=None, actual_iterations=0, best_iteration=None,
               cp_mean_px=None, cp_errors_px=None, H=None, status="ok")
    if n < 4:
        row["status"] = "too_few_matches"
        return row, None
    # 기존 ransac은 모든 표본을 시도한다. 퇴화 표본도 한 회로 센다.
    row["actual_iterations"] = CONFIG["iterations"]
    try:
        model = ransac(src, dst, **CONFIG)
    except (ValueError, np.linalg.LinAlgError) as exc:
        row["status"] = f"homography_failed ({exc})"
        return row, None
    mask = model["mask"]
    count = int(mask.sum())
    errors = reprojection_error(model["H"], checks[:, :2], checks[:, 2:])
    row.update(inliers=count, outliers=n-count, inlier_ratio=count/n,
               needed_99=needed(count/n), best_iteration=model["best_iteration"],
               cp_mean_px=float(errors.mean()), cp_errors_px=json.dumps(errors.tolist()),
               H=json.dumps(model["H"].tolist()))
    return row, mask


def summarize(rows):
    for label in RATIOS:
        group = [r for r in rows if r["ratio"] == label]
        valid = [r for r in group if r["status"] == "ok"]
        summary = dict(ratio=label, pairs=len(group), successful=len(valid),
                       matches_all=sum(r["matches"] for r in group),
                       actual_iterations_sum=sum(r["actual_iterations"] for r in group),
                       matches_evaluated=sum(r["matches"] for r in valid),
                       inliers=None, outliers=None, inlier_ratio=None,
                       needed_99_mean=None, needed_99_max=None, cp_mean_px=None)
        if valid:
            ns = [r["needed_99"] for r in valid]
            k = sum(r["inliers"] for r in valid)
            n = summary["matches_evaluated"]
            summary.update(inliers=k, outliers=n-k, inlier_ratio=k/n,
                           needed_99_mean=mean(ns), needed_99_max=max(ns),
                           cp_mean_px=mean(r["cp_mean_px"] for r in valid))
        yield summary


def run():
    start = perf_counter()
    stats, figures = ROOT / "results/statistics", ROOT / "results/figures/E2"
    for folder in (stats, figures):
        folder.mkdir(parents=True, exist_ok=True)
    manual = json.loads((ROOT / "data/check_points/set1.json").read_text(encoding="utf-8-sig"))
    images = []
    for i in range(4):
        image = cv2.imread(str(ROOT / f"data/frames/set1/frame_{i:03d}.jpg"))
        if image is None or image.shape[:2] != (720, 1280):
            raise ValueError(f"Set 1 frame {i}")
        images.append(cv2.cvtColor(image, cv2.COLOR_BGR2GRAY))
    features = [extract(gray) for gray in images]
    rows = []
    for i, (a, b) in enumerate(zip(features, features[1:])):
        pair = f"{i}-{i+1}"
        checks = np.asarray(manual[pair], float)
        if checks.shape != (5, 4) or not np.isfinite(checks).all():
            raise ValueError(f"Check Points {pair}")
        previous = None
        plots = []
        for label, threshold in RATIOS.items():
            matches = match_features(a.desc, b.desc, threshold)
            current = set(map(tuple, matches))
            if previous is not None and not current <= previous:
                raise ValueError("거리비 조건별 최근접 매칭 불일치")
            previous = current
            src, dst = a.xy[matches[:, 0]], b.xy[matches[:, 1]]
            metrics, mask = evaluate(src, dst, checks)
            rows.append(dict(pair=pair, ratio=label, **metrics, detected_a=a.detected,
                             valid_a=len(a.xy), detected_b=b.detected, valid_b=len(b.xy),
                             detector="sift", scale_adaptive=True, trilinear=True,
                             matcher="one-way L2", probability=P, sample_size=4, **CONFIG))
            plots.append((label, src, dst, mask))
        comparison(figures / f"matches_{pair}.jpg", pair, images[i:i+2], plots)
    summary = list(summarize(rows))
    write_csv(stats / "E2.csv", rows)
    write_csv(stats / "E2_summary.csv", summary)
    charts(figures, rows, summary)
    print(f"E2 | {len(rows)} conditions | {perf_counter()-start:.3f} s")
    for row in summary:
        print(row)
