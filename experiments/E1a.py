"""E1a. Set 1의 인접 프레임 및 원본과 축소본에서 검출기를 비교한다."""
import csv
import inspect
import json
from dataclasses import dataclass
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np

from pipeline.detection import detect, harris_detector, sift_detector
from pipeline.description import describe
from pipeline.matching import match_features
from pipeline.homography import ransac, reprojection_error
from test_pairs import FACTORS, downscaled_copy, correct_matches
from .e1a_figures import comparison, charts


ROOT = Path(__file__).resolve().parents[1]
RATIO = 0.75
RANSAC = dict(iterations=500, threshold=3, seed=0, normalize=True, refit=True)
DETECTORS = {"harris": harris_detector, "sift": sift_detector}
TOL = inspect.signature(correct_matches).parameters["tol"].default


def settings(method):
    params = inspect.signature(DETECTORS[method]).parameters
    return {k: p.default for k, p in params.items() if p.default is not p.empty}


@dataclass
class Features:
    detected: int
    xy: np.ndarray
    octave: np.ndarray
    desc: np.ndarray


def features(gray, method):
    raw, pyramid = detect(gray, method)
    points, desc = describe(raw, pyramid)
    # describe applies the same validity mask to both arrays.
    if desc.shape != (len(points), 128) or len(points) > len(raw):
        raise ValueError("유효점과 기술자 행 불일치")
    return Features(len(raw), points[:, :2], points[:, 2].astype(int), desc)


def divide(n, d):
    return n / d if d and n is not None else None


def evaluate(method, a, b, transform, checks):
    matches = match_features(a.desc, b.desc, RATIO)
    for idx, feat in enumerate((a, b)):
        if np.any((matches[:, idx] < 0) | (matches[:, idx] >= len(feat.xy))):
            raise IndexError("유효 특징점 인덱스 범위 초과")
    src, dst = a.xy[matches[:, 0]], b.xy[matches[:, 1]]
    n = len(matches)
    metrics = dict(detected_a=a.detected, valid_a=len(a.xy), detected_b=b.detected,
                   valid_b=len(b.xy), matches=n, correct=None, precision=None,
                   inliers=None, inlier_ratio=None, cp_mean_px=None, cp_errors_px=None,
                   correct_octave_gap=None, status="ok" if n else "no_matches")
    if transform is not None:
        mask = correct_matches(a.xy, b.xy, matches, transform)
        count = int(mask.sum())
        metrics.update(correct=count, precision=divide(count, n))
        if method == "sift":
            # Post-scoring diagnostic only. The gap never filters matches.
            left, right = matches[mask].T
            gaps, counts = np.unique(a.octave[left] - b.octave[right], return_counts=True)
            metrics["correct_octave_gap"] = json.dumps(dict(zip(gaps.tolist(), counts.tolist())))
    else:
        try:
            model = ransac(src, dst, **RANSAC)
        except (ValueError, np.linalg.LinAlgError) as exc:
            metrics["status"] = str(exc)
            mask = None
        else:
            mask = model["mask"]
            # Manual coordinates are used only after fitting the model.
            errors = reprojection_error(model["H"], checks[:, :2], checks[:, 2:])
            count = int(mask.sum())
            metrics.update(inliers=count, inlier_ratio=divide(count, n),
                           cp_mean_px=float(errors.mean()), cp_errors_px=json.dumps(errors.tolist()))
    config = dict(detector=method, detector_params=json.dumps(settings(method)),
                  descriptor="baseline SIFT 16x16,36 bins,4x4x8,L2",
                  matcher="one-way L2", ratio_threshold=RATIO, metric="forward L2",
                  tolerance_lt_px=TOL if transform is not None else RANSAC["threshold"],
                  transform=json.dumps(transform.tolist()) if transform is not None else None,
                  **{k: v if transform is None else None for k, v in RANSAC.items()})
    return {**metrics, **config}, (src, dst, mask)


def summarize(rows):
    for factor in (None, *FACTORS):
        for method in DETECTORS:
            group = [r for r in rows if r["factor"] == factor and r["detector"] == method]
            adjacent = factor is None
            field = "inliers" if adjacent else "correct"
            valid = [r for r in group if r[field] is not None]
            n = sum(r["matches"] for r in valid)
            total = sum(r[field] for r in valid) if valid else None
            yield dict(condition=group[0]["condition"], factor=factor, detector=method,
                       pairs=len(group), evaluated=len(valid), matches_sum=n,
                       inliers_sum=total if adjacent else None,
                       inliers_mean=divide(total, len(valid)) if adjacent else None,
                       inlier_ratio=divide(total, n) if adjacent else None,
                       cp_mean_px=np.mean([r["cp_mean_px"] for r in valid]) if adjacent and valid else None,
                       correct_sum=None if adjacent else total,
                       correct_mean=None if adjacent else divide(total, len(valid)),
                       precision=None if adjacent else divide(total, n))


def write_csv(path, rows):
    with path.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def run():
    start = perf_counter()
    stats = ROOT / "results/statistics"
    figures = ROOT / "results/figures/E1a"
    for folder in (stats, figures):
        folder.mkdir(parents=True, exist_ok=True)
    manual = json.loads((ROOT / "data/check_points/set1.json").read_text(encoding="utf-8-sig"))
    images = []
    for i in range(4):
        path = ROOT / f"data/frames/set1/frame_{i:03d}.jpg"
        image = cv2.imread(str(path))
        if image is None or image.shape[:2] != (720, 1280):
            raise ValueError(f"Set 1 입력 확인 필요 {path}")
        images.append(cv2.cvtColor(image, cv2.COLOR_BGR2GRAY))
    print("E1a | Set 1 | extracting original features", flush=True)
    original = [{m: features(gray, m) for m in DETECTORS} for gray in images]
    rows = []
    for factor in (None, *FACTORS):
        adjacent = factor is None
        for i in range(3 if adjacent else 4):
            a = images[i]
            j = i + 1 if adjacent else i
            if adjacent:
                b, transform = images[j], None
                checks = np.asarray(manual[f"{i}-{j}"], dtype=float)
                if checks.shape != (5, 4) or not np.isfinite(checks).all():
                    raise ValueError(f"검증점 확인 필요 {i}-{j}")
                name = f"adjacent_{i}-{j}"
            else:
                b, transform = downscaled_copy(a, factor)
                checks = None
                name = f"scale_{factor:g}x_f{i}"
            plots = {}
            for m in DETECTORS:
                target = original[j][m] if adjacent else features(b, m)
                metrics, plots[m] = evaluate(m, original[i][m], target, transform, checks)
                rows.append(dict(condition="adjacent" if adjacent else "downscale",
                                 factor=factor, frame_a=i, frame_b=j,
                                 width_a=a.shape[1], height_a=a.shape[0],
                                 width_b=b.shape[1], height_b=b.shape[0], **metrics))
                print(name, m, metrics["matches"], metrics["inliers" if adjacent else "correct"],
                      metrics["status"], flush=True)
            comparison(figures / f"{name}.jpg", a, b, plots, i, factor)
    summary = list(summarize(rows))
    write_csv(stats / "E1a.csv", rows)
    write_csv(stats / "E1a_summary.csv", summary)
    charts(figures, rows, summary)
    print(f"E1a | {len(rows)} rows | {perf_counter()-start:.3f} s | {stats} | {figures}")
