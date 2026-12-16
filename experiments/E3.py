"""E3. 정규화 여부별로 한 번 추정하고 초기 모델과 재추정 모델을 함께 평가한다."""
import csv
import json
from time import perf_counter

import cv2
import numpy as np

from pipeline.homography import ransac, reprojection_error
from pipeline.matching import match_features
from .E1a import ROOT, write_csv
from .E2 import extract

RATIO = 0.6
CONFIG = dict(iterations=500, threshold=3, seed=0)


def measure(pair, src, dst, checks):
    # 매번 같은 seed로 시작하고, 매 회차에 한 번씩만 추출하므로 표본 순서가 같다.
    models = [ransac(src, dst, normalize=norm, refit=True, **CONFIG)
              for norm in (False, True)]
    different = int(np.count_nonzero(models[0]["sample_mask"] ^ models[1]["sample_mask"]))
    # 기존 함수가 반환하는 최적 회차를 동일한 추출 순서의 매칭 행 번호로 변환한다.
    rng = np.random.default_rng(CONFIG["seed"])
    draws = [rng.choice(len(src), 4, replace=False) for _ in range(CONFIG["iterations"])]
    rows = []
    for name, normalize, refit in (("A", False, False), ("B", True, False),
                                   ("C", False, True), ("D", True, True)):
        model = models[int(normalize)]
        H = model["H" if refit else "sample_H"]
        mask = model["mask" if refit else "sample_mask"]
        initial = model["sample_mask"]
        ids = draws[model["best_iteration"]-1]
        errors = reprojection_error(H, checks[:, :2], checks[:, 2:])
        rows.append(dict(pair=pair, condition=name, normalize=normalize, refit=refit,
                         matches=len(src), initial_inliers=int(initial.sum()),
                         final_inliers=int(mask.sum()), inlier_ratio=float(mask.mean()),
                         cp_mean_px=float(errors.mean()), cp_errors_px=json.dumps(errors.tolist()),
                         H=json.dumps(H.tolist()), best_iteration=model["best_iteration"],
                         sample_ids=json.dumps(ids.tolist()), initial_mask_difference=different,
                         initial_ids=json.dumps(np.flatnonzero(initial).tolist()),
                         final_ids=json.dumps(np.flatnonzero(mask).tolist()),
                         ratio=RATIO, descriptor="SIFT V2", **CONFIG))
    return rows


def summarize(rows):
    for name in "ABCD":
        group = [r for r in rows if r["condition"] == name]
        errors = [v for r in group for v in json.loads(r["cp_errors_px"])]
        matches = sum(r["matches"] for r in group)
        total = sum(r["final_inliers"] for r in group)
        yield dict(condition=name, normalize=group[0]["normalize"], refit=group[0]["refit"],
                   pairs=len(group), check_points=len(errors), cp_mean_px=float(np.mean(errors)),
                   matches=matches, initial_inliers=sum(r["initial_inliers"] for r in group),
                   final_inliers=total, inlier_ratio=total/matches,
                   **{"cp_mean_"+r["pair"]: r["cp_mean_px"] for r in group})


def compare_e2(path, rows):
    if not path.exists():
        print("E2.csv unavailable - cross-check skipped")
        return
    with path.open(encoding="utf-8-sig", newline="") as f:
        previous = {r["pair"]: r for r in csv.DictReader(f) if r["ratio"] == "0.6"}
    for row in rows:
        if row["condition"] != "D":
            continue
        old = previous.get(row["pair"], {})
        differences = [k for k in ("matches", "inlier_ratio", "best_iteration",
                                   "H", "cp_errors_px", "cp_mean_px")
                       if str(row[k]) != old.get(k)]
        if str(row["final_inliers"]) != old.get("inliers"):
            differences.append("inliers")
        print("D vs E2", row["pair"], differences or "identical")


def run():
    from .e3_figures import figures
    start = perf_counter()
    stats = ROOT / "results/statistics"
    stats.mkdir(parents=True, exist_ok=True)
    manual = json.loads((ROOT / "data/check_points/set1.json").read_text(encoding="utf-8-sig"))
    images, features, rows = [], [], []
    for i in range(4):
        image = cv2.imread(str(ROOT / f"data/frames/set1/frame_{i:03d}.jpg"))
        if image is None or image.shape[:2] != (720, 1280):
            raise ValueError(f"Set 1 frame {i}")
        images.append(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
        features.append(extract(cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)))
    for i, (a, b) in enumerate(zip(features, features[1:])):
        pair = f"{i}-{i+1}"
        checks = np.asarray(manual[pair], float)
        if checks.shape != (5, 4) or not np.isfinite(checks).all():
            raise ValueError(f"Check Points {pair}")
        matches = match_features(a.desc, b.desc, RATIO)
        rows.extend(measure(pair, a.xy[matches[:, 0]], b.xy[matches[:, 1]], checks))
    summary = list(summarize(rows))
    write_csv(stats / "E3.csv", rows)
    write_csv(stats / "E3_summary.csv", summary)
    compare_e2(stats / "E2.csv", rows)
    figures(ROOT / "results/figures/E3", images, manual, rows, summary)
    print(f"E3 | {len(rows)} conditions | {perf_counter()-start:.3f} s")
