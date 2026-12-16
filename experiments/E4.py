"""E4. 동일한 대응점에서 반복 횟수와 픽셀 임계값에 따른 seed 간 변동을 측정한다."""
import json
from itertools import product
from time import perf_counter

import cv2
import numpy as np

from pipeline.homography import ransac, reprojection_error
from pipeline.matching import match_features
from .E1a import ROOT, write_csv
from .E2 import extract

STEPS = (20, 100, 500)
THRESHOLDS = (1, 3, 10)
PAIRS = ("0-1", "1-2", "2-3")
METRICS = ("initial_inliers", "final_inliers", "inlier_ratio", "cp_mean_px",
           "ransac_ms", "best_iteration", "actual_iterations", "matches")


def trial(pair, src, dst, checks, iterations, threshold, seed):
    row = dict(pair=pair, iterations=iterations, threshold=threshold, seed=seed,
               matches=len(src), initial_inliers=None, final_inliers=None,
               inlier_ratio=None, H=None, best_iteration=None, actual_iterations=0,
               cp_errors_px=None, cp_mean_px=None, ransac_ms=None, success=False,
               status="too_few_matches", normalize=True, refit=True, ratio=0.6,
               descriptor="SIFT V2")
    if len(src) < 4:
        return row
    # pipeline.ransac은 퇴화 표본도 한 회로 세고 조기 종료하지 않는다.
    row["actual_iterations"] = iterations
    start = perf_counter()
    try:
        model = ransac(src, dst, iterations=iterations, threshold=threshold,
                       seed=seed, normalize=True, refit=True)
    except (ValueError, np.linalg.LinAlgError) as exc:
        row["ransac_ms"] = (perf_counter()-start)*1000
        row["status"] = str(exc)
        return row
    row["ransac_ms"] = (perf_counter()-start)*1000
    H = model["H"]
    row.update(initial_inliers=int(model["sample_mask"].sum()),
               best_iteration=model["best_iteration"], H=json.dumps(H.tolist()))
    if not np.isfinite(H).all():
        row["status"] = "nonfinite_H"
        return row
    errors = reprojection_error(H, checks[:, :2], checks[:, 2:])
    row.update(success=True, final_inliers=int(model["mask"].sum()),
               inlier_ratio=float(model["mask"].mean()),
               cp_errors_px=json.dumps(errors.tolist()), cp_mean_px=float(errors.mean()),
               status="ok" if np.isfinite(errors).all() else "nonfinite_projection")
    return row


def measure():
    manual = json.loads((ROOT / "data/check_points/set1.json").read_text(encoding="utf-8-sig"))
    features = []
    for i in range(4):
        image = cv2.imread(str(ROOT / f"data/frames/set1/frame_{i:03d}.jpg"))
        if image is None or image.shape[:2] != (720, 1280):
            raise ValueError(f"Set 1 frame {i}")
        features.append(extract(cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)))
    for pair, a, b in zip(PAIRS, features, features[1:]):
        checks = np.asarray(manual[pair], float)
        if checks.shape != (5, 4) or not np.isfinite(checks).all():
            raise ValueError(f"Check Points {pair}")
        matches = match_features(a.desc, b.desc, 0.6)
        src, dst = a.xy[matches[:, 0]], b.xy[matches[:, 1]]
        for seed, threshold, iterations in product(range(10), THRESHOLDS, STEPS):
            yield trial(pair, src, dst, checks, iterations, threshold, seed)


def summarize(rows):
    for pair, t, n in product(PAIRS, THRESHOLDS, STEPS):
        group = [r for r in rows if (r["pair"], r["threshold"], r["iterations"]) == (pair,t,n)]
        if sorted(r["seed"] for r in group) != list(range(10)):
            raise ValueError("seed 누락 또는 중복")
        ok = sum(r["success"] for r in group)
        result = dict(pair=pair, threshold=t, iterations=n, runs=len(group),
                      successes=ok, success_rate=ok/len(group),
                      nonfinite_cp=sum(r["status"] == "nonfinite_projection" for r in group))
        for key in METRICS:
            x = [r[key] for r in group if r[key] is not None and np.isfinite(r[key])]
            values = dict(count=len(x), mean=np.mean(x) if x else None,
                          std=np.std(x, ddof=1) if len(x)>1 else None,
                          var=np.var(x, ddof=1) if len(x)>1 else None,
                          min=min(x, default=None), max=max(x, default=None))
            result.update({f"{key}_{k}": v for k, v in values.items()})
        yield result


def aggregate(summary):
    # 세 쌍을 동일 가중한다. 분산은 각 쌍 안에서만 계산한다.
    for t, n in product(THRESHOLDS, STEPS):
        group = [r for r in summary if (r["threshold"], r["iterations"]) == (t,n)]
        result = dict(threshold=t, iterations=n, successes=sum(r["successes"] for r in group),
                      runs=sum(r["runs"] for r in group))
        result["success_rate"] = result["successes"]/result["runs"]
        for metric in METRICS:
            for stat in ("mean", "var"):
                key = f"{metric}_{stat}"
                values = [r[key] for r in group]
                result["avg_"+key] = np.mean(values) if None not in values else None
        yield result


def run():
    from .e4_figures import charts
    start = perf_counter()
    stats = ROOT / "results/statistics"
    stats.mkdir(parents=True, exist_ok=True)
    rows = list(measure())
    summary = list(summarize(rows))
    overall = list(aggregate(summary))
    for name, data in (("E4", rows), ("E4_summary", summary), ("E4_overall", overall)):
        write_csv(stats / (name+".csv"), data)
    charts(ROOT / "results/figures/E4", summary)
    print(f"E4 | {len(rows)} runs | {sum(r['success'] for r in rows)} models | "
          f"{perf_counter()-start:.3f} s")
