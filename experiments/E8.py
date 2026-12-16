"""E8. 같은 인접 변환에서 기준 프레임만 바꿔 투영 영역을 비교한다."""
import csv
import hashlib
import json
from time import perf_counter

import cv2
import numpy as np

from pipeline.chaining import chain_homographies
from pipeline.homography import ransac
from pipeline.matching import match_features
from .E1a import write_csv
from .E2 import extract
from .E7 import STATS, panorama, read
from .e7_frames import ROOT, numbers

FIG = ROOT / "results/figures/E8"
IDS = numbers(60)
LIMIT = 24_000_000
EPS = 1e-12
P = np.array([[0., 0.], [1279., 0.], [1279., 719.], [0., 719.]])


def saved(name):
    with (STATS / name).open(encoding="utf-8-sig") as f:
        return [r for r in csv.DictReader(f) if r["interval"] == "60"]


def shared_pairs():
    try:
        rows = saved("E7.csv")
        edges = [(int(r["src_a"]), int(r["src_b"])) for r in rows if r["success"] == "True"]
        if edges != list(zip(IDS, IDS[1:])) or len(rows) != len(edges):
            raise ValueError("E7 edges")
        pairs = [np.array(json.loads(r["H"]), float) for r in rows]
        if any(h.shape != (3, 3) or not np.isfinite(h).all() or
               np.linalg.matrix_rank(h) != 3 for h in pairs):
            raise ValueError("E7 H")
        return pairs, "E7.csv"
    except (FileNotFoundError, KeyError, TypeError, ValueError, np.linalg.LinAlgError) as exc:
        print("E7 cache unavailable", exc)
    pairs = []
    prev = None
    for i in IDS:
        cur = extract(cv2.cvtColor(read(i), cv2.COLOR_BGR2GRAY))
        if prev is not None:
            m = match_features(prev.desc, cur.desc, 0.6)
            pairs.append(ransac(prev.xy[m[:, 0]], cur.xy[m[:, 1]], iterations=500,
                                threshold=10, seed=0, normalize=True, refit=True)["H"])
        prev = cur
    return pairs, "recomputed"


def area(q):
    x, y = (q - q[0]).T
    return abs(x @ np.roll(y, -1) - y @ np.roll(x, -1)) / 2


def geometry(H):
    z = P @ H[2, :2] + H[2, 2]
    scale = np.max(abs(z))
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        w = z / scale
        q = (P @ H[:2, :2].T + H[:2, 2]) / z[:, None]
    finite = bool(np.isfinite(q).all())
    valid = np.isfinite(w).all()
    cross = bool(w.min() <= 0 <= w.max()) if valid else None
    stretch = area(q) / area(P) if finite and cross is False else None
    if cross:
        status = "unbounded"
    elif stretch is None or not np.isfinite(stretch) or stretch <= 0:
        status, stretch = "invalid", None
    elif min(abs(w)) <= EPS:
        status = "near_zero"
    else:
        status = "ok"
    coords = [[float(x) if np.isfinite(x) else None for x in pt] for pt in q]
    return dict(status=status, stretch=stretch, w_scale=scale,
                w_min=min(w) if valid else None, w_max=max(w) if valid else None,
                crosses_zero=cross, finite_corners=finite, corners=json.dumps(coords),
                H=json.dumps(H.tolist()))


def bounds(rows):
    # 제한을 넘긴 경우에도 배열 할당 없이 필요한 유한 크기를 남긴다.
    if any(r["stretch"] is None for r in rows):
        return None, None
    q = np.vstack([json.loads(r["corners"]) for r in rows])
    q = np.where(abs(q - np.rint(q)) < 1e-8, np.rint(q), q)
    return tuple(int(np.ceil(max(a))) - int(np.floor(min(a))) + 1 for a in q.T)


def condition(label, ref, pairs, source):
    start = perf_counter()
    G = chain_homographies(pairs, ref)
    rows = [dict(condition=label, reference=IDS[ref], index=j, frame=i, **geometry(h))
            for j, (i, h) in enumerate(zip(IDS, G))]
    assert rows[ref]["stretch"] == 1
    values = [r["stretch"] for r in rows]
    a, b = values[0], values[-1]
    width, height = bounds(rows)
    pixels = width * height if width is not None else None
    problems = [f'{r["frame"]}={r["status"]}' for r in rows if r["status"] != "ok"]
    if pixels is not None and pixels > LIMIT:
        problems.append("over_limit")
    result = dict(condition=label, ref_index=ref, reference=IDS[ref], source=source,
                  first=a, last=b, max_ends=max(a,b) if None not in (a,b) else None,
                  max_all=max(values) if None not in values else None,
                  max_finite=max(v for v in values if v is not None),
                  width=width, height=height, pixels=pixels, limit=LIMIT,
                  limit_ratio=pixels/LIMIT if pixels is not None else None,
                  status=", ".join(problems) or "ok", success=False,
                  geometry_s=perf_counter()-start, canvas_s=None, read_s=None,
                  warp_s=None, blend_s=None, save_s=None, total_s=None,
                  E7_last_H_max_abs_diff=None, E7_canvas_equal=None, E7_png_equal=None)

    def timed(stage, fn, *args):
        t = perf_counter()
        out = fn(*args)
        key = stage + "_s"
        result[key] = (result[key] or 0) + perf_counter() - t
        if stage == "canvas" and out[0] != (height, width):
            raise ValueError("canvas mismatch")
        return out

    output = FIG / f"panorama_{label}.png"
    if not problems:
        try:
            panorama(IDS, G, timed, result, output)
            result["success"] = True
        except (ValueError, OSError, MemoryError, cv2.error, np.linalg.LinAlgError) as exc:
            result["status"] = str(exc)
    result["total_s"] = perf_counter() - start
    if ref == 4:
        if (STATS / "E7_summary.csv").exists():
            for old in saved("E7_summary.csv"):
                if old["last_to_reference"]:
                    diff = G[-1] - np.array(json.loads(old["last_to_reference"]))
                    result["E7_last_H_max_abs_diff"] = abs(diff).max()
                result["E7_canvas_equal"] = (str(width), str(height)) == (old["width"], old["height"])
        old_png = FIG.parent / "E7/panorama_60.png"
        if result["success"] and old_png.exists():
            result["E7_png_equal"] = hashlib.sha256(output.read_bytes()).digest() == hashlib.sha256(old_png.read_bytes()).digest()
    return rows, result


def run():
    FIG.mkdir(parents=True, exist_ok=True)
    STATS.mkdir(parents=True, exist_ok=True)
    pairs, source = shared_pairs()
    rows, summary = [], []
    for label, ref in [("A", 0), ("B", 4)]:
        detail, result = condition(label, ref, pairs, source)
        rows.extend(detail)
        summary.append(result)
        print(result, flush=True)
    write_csv(STATS / "E8.csv", rows)
    write_csv(STATS / "E8_summary.csv", summary)
    from .e8_figures import charts
    charts(FIG, rows, summary)
