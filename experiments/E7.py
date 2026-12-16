"""E7. 원본 번호 기준의 고정 간격과 마지막 프레임 누적 오차."""
import json
from time import perf_counter

import cv2
import numpy as np

from pipeline.blending import blend_images
from pipeline.chaining import chain_homographies, compute_canvas_bounds
from pipeline.detection import detect
from pipeline.description import describe
from pipeline.homography import ransac, reprojection_error, project_points
from pipeline.matching import match_features
from pipeline.warping import warp
from tools.select_checkpoints import Store
from .E1a import write_csv
from .e7_frames import FIG, LAST, REF, ROOT, frame_chart, numbers, path, INTERVALS

STATS = ROOT / "results/statistics"
STAGES = ("read", "detect", "describe", "match", "ransac", "chain", "evaluate",
          "canvas", "warp", "blend", "save")


def load_checks(data):
    records = Store(data, "E7").records
    key = f"{REF}-{LAST}"
    if key not in records:
        raise ValueError(f"data/check_points/E7.json에 {key} 대응점 5쌍이 필요합니다.")
    return np.asarray(records[key], float)


def read(i):
    image = cv2.imread(str(path(i)))
    if image is None or image.shape[:2] != (720, 1280):
        raise ValueError(f"원본 번호 {i} 추출 파일 확인 필요")
    return image


def evaluate(H, checks):
    # 원본 463의 검증점을 원본 240 좌표로 투영한다. 캔버스 이동 전이다.
    errors = reprojection_error(H, checks[:, 2:], checks[:, :2])
    return errors, project_points(H, checks[:, 2:])


def panorama(ids, transforms, timer, result, output):
    shape, T = timer("canvas", compute_canvas_bounds, [(720,1280)]*len(ids), transforms)
    result.update(height=shape[0], width=shape[1])
    # 특징 추출 때 읽은 이미지를 유지하지 않고, 현재 워핑 결과만 누적 영상과 합성한다.
    for j, (i, G) in enumerate(zip(ids, transforms)):
        image = timer("read", read, i)
        warped, mask = timer("warp", warp, image, T @ G, shape, "inverse", "bilinear")
        if j == 0:
            accum, valid = warped, mask
        else:
            accum, valid, alpha = timer("blend", blend_images, accum, warped, valid, mask, 50)
            del alpha
        del image, warped, mask

    def save():
        np.rint(accum, out=accum)
        pixels = np.clip(accum, 0, 255, out=accum).astype(np.uint8)
        if not cv2.imwrite(str(output), pixels):
            raise OSError(output)
    timer("save", save)


def condition(step, checks, folder):
    ids = numbers(step)
    ref = ids.index(REF)
    started = perf_counter()
    times = {stage+"_s": 0.0 for stage in STAGES}

    def timed(stage, fn, *args, **kwargs):
        start = perf_counter()
        try:
            return fn(*args, **kwargs)
        finally:
            times[stage+"_s"] += perf_counter()-start

    rows, pairs = [], []
    previous = None
    for j, i in enumerate(ids):
        image = timed("read", read, i)
        gray = timed("read", cv2.cvtColor, image, cv2.COLOR_BGR2GRAY)
        raw, pyr = timed("detect", detect, gray, "sift")
        points, desc = timed("describe", describe, raw, pyr, scale_adaptive=True, trilinear=True)
        del raw, pyr, gray, image
        if previous is not None:
            xy, old = previous
            matches = timed("match", match_features, old, desc, 0.6)
            row = dict(interval=step, src_a=ids[j-1], src_b=i, actual_gap=i-ids[j-1],
                       matches=len(matches), inliers=None, inlier_ratio=None, success=False,
                       H=None, status="ok")
            try:
                model = timed("ransac", ransac, xy[matches[:,0]], points[matches[:,1],:2],
                              iterations=500, threshold=10, seed=0, normalize=True, refit=True)
                H = model["H"]
                if not np.isfinite(H).all():
                    raise ValueError("비유한 H")
                row.update(inliers=int(model["mask"].sum()), inlier_ratio=float(model["mask"].mean()),
                           H=json.dumps(H.tolist()), success=True)
            except (ValueError, np.linalg.LinAlgError) as exc:
                H = None
                row["status"] = str(exc)
            pairs.append(H)
            rows.append(row)
        previous = points[:, :2], desc

    good = [r for r in rows if r["success"]]
    counts = [r["inliers"] for r in good]
    result = dict(interval=step, frames=len(ids), reference=REF, ref_index=ref, last=LAST,
                  last_gap=ids[-1]-ids[-2], links=len(pairs), valid_links=len(good),
                  tail_links=len(pairs)-ref, valid_tail_links=sum(h is not None for h in pairs[ref:]),
                  inliers_mean=np.mean(counts) if counts else None,
                  inliers_var=np.var(counts, ddof=1) if len(counts)>1 else None,
                  ratio_mean=np.mean([r["inlier_ratio"] for r in good]) if good else None,
                  last_to_reference=None, cp_errors_px=None, cp_mean_px=None,
                  width=None, height=None, panorama_success=False, status="ok")
    projected = None
    try:
        if result["valid_tail_links"] != result["tail_links"]:
            raise ValueError("기준~마지막 구간 H 실패")
        full = len(good) == len(pairs)
        G = timed("chain", chain_homographies, pairs if full else pairs[ref:], ref if full else 0)
        if not np.isfinite(G[-1]).all():
            raise ValueError("비유한 누적 H")
        errors, projected = timed("evaluate", evaluate, G[-1], checks)
        result.update(last_to_reference=json.dumps(G[-1].tolist()),
                      cp_errors_px=json.dumps(errors.tolist()), cp_mean_px=float(errors.mean()))
        if not full:
            raise ValueError("기준 이전 H 실패, 누적 오차만 평가")
        panorama(ids, G, timed, result, folder/f"panorama_{step}.png")
        result["panorama_success"] = True
        if not np.isfinite(errors).all():
            result["status"] = "비유한 검증점 투영"
    except (ValueError, np.linalg.LinAlgError, MemoryError, OSError, cv2.error) as exc:
        result["status"] = f"{type(exc).__name__} {exc}"
    result.update(total_s=perf_counter()-started, **times)
    return rows, result, projected


def run():
    try:
        checks = load_checks(ROOT/"data")
    except (ValueError, OSError) as exc:
        raise SystemExit(f"{exc}\n먼저 python tools/select_checkpoints.py --e7 로 직접 지정하세요.") from None
    from .e7_figures import figures
    if not all(path(i).is_file() for i in numbers(5)):
        from .e7_frames import prepare
        prepare()
    frame_chart()
    STATS.mkdir(parents=True, exist_ok=True)
    rows, summary, positions = [], [], []
    for step in INTERVALS:
        print(f"E7 | interval {step} | {len(numbers(step))} frames", flush=True)
        details, result, projected = condition(step, checks, FIG)
        rows.extend(details)
        summary.append(result)
        positions.append(projected)
        write_csv(STATS/"E7.csv", rows)
        write_csv(STATS/"E7_summary.csv", summary)
        print(step, result["status"], result["total_s"], flush=True)
    figures(FIG, summary, checks, positions, path(REF))
    from .e7_review import review
    review()
