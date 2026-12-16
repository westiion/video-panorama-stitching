"""Set 1 SIFT baseline. Run with python main.py --experiment E1b --stage baseline."""
import csv
import json
import sys
from dataclasses import dataclass
from time import perf_counter

import cv2
import numpy as np

from pipeline.detection import detect
from pipeline.description import describe, histogram
from pipeline.matching import match_features
from pipeline.homography import project_points
from test_pairs import FACTORS, ANGLES, downscaled_copy, rotated_copy, correct_matches
from .E1a import ROOT, RATIO, TOL, divide, settings, write_csv
from .e1b_figures import plot_matches, plot_scores, plot_failures


CONDITIONS = [("scale", n) for n in FACTORS] + [("rotation", n) for n in ANGLES]
PREFIX = "E1b_baseline"
STATS = ROOT / "results/statistics"
FIG = ROOT / "results/figures/E1b/baseline"


@dataclass
class Features:
    detected: int
    points: np.ndarray
    desc: np.ndarray
    angles: np.ndarray

    @property
    def xy(self):
        return self.points[:, :2]


def baseline(gray):
    raw, pyramid = detect(gray, "sift")
    # Observe the actual per-batch peak after orientation assignment. The baseline
    # API returns no angles. Read only the current thread's describe locals, with
    # explicit alignment checks so a future internal API change cannot shift rows.
    angles = np.full(len(raw), np.nan)
    valid = None

    def observe(frame, event, arg):
        nonlocal valid
        if event == "call" and frame.f_code is histogram.__code__:
            parent = frame.f_back
            if parent.f_code is describe.__code__ and frame.f_locals["bins"] == 8:
                local = parent.f_locals
                angles[local["idx"]] = local["peak"].ravel()
        elif event == "return" and frame.f_code is describe.__code__:
            valid = frame.f_locals.get("valid")

    old = sys.getprofile()
    try:
        sys.setprofile(observe)
        points, desc = describe(raw, pyramid)
    finally:
        sys.setprofile(old)
    if (valid is None or not np.array_equal(raw[valid], points)
            or desc.shape != (len(points), 128) or not np.isfinite(angles[valid]).all()):
        raise ValueError("Baseline peak/valid 행 대응 확인 필요")
    return Features(len(raw), points, desc, angles[valid])


def inside(xy, shape):
    # Pixel footprint: first centre 0, first left edge -0.5.
    return ((xy >= -.5) & (xy < np.array(shape[::-1]) - .5)).all(axis=1)


def nearest_positions(expected, target):
    """Distance to the nearest valid target location, independent of descriptor scores."""
    dist = np.full(len(expected), np.inf)
    if len(target):
        for i in range(0, len(expected), 128):
            block = expected[i:i+128]
            squared = sum((block[:, k, None] - target[None, :, k])**2 for k in (0, 1))
            dist[i:i+len(block)] = np.sqrt(squared.min(axis=1))
    return dist


def padded_pixels(shape, transform):
    # Inverse-map centres, excluding neither real dark pixels nor scoreable matches.
    y, x = np.ogrid[:shape[0], :shape[1]]
    inv = np.linalg.inv(transform)
    outside = np.zeros(shape, bool)
    for (a, b, c), length in zip(inv[:2], shape[::-1]):
        pos = a*x + b*y + c
        outside |= (pos < -.5) | (pos >= length-.5)
    return int(outside.sum())


def distribution(values):
    keys, counts = np.unique(values.astype(int), return_counts=True)
    return json.dumps(dict(zip(keys.tolist(), counts.tolist())))


def evaluate(src, dst, a, b, transform, kind, value, frame):
    pairs = match_features(src.desc, dst.desc, RATIO)
    left, right = pairs.T
    ok = correct_matches(src.xy, dst.xy, pairs, transform)
    expected = project_points(transform, src.xy)
    visible = inside(expected, b.shape)
    near = nearest_positions(expected, dst.xy)
    possible = near < TOL
    in_source = inside(project_points(np.linalg.inv(transform), dst.xy), a.shape)
    angle = value if kind == "rotation" else 0
    # Screen y increases down. A positive test rotation subtracts from polar().
    residual = (dst.angles[right] - src.angles[left] + angle + 180) % 360 - 180
    gap = (src.points[left, 2:4] - dst.points[right, 2:4]).astype(int)
    errors = np.linalg.norm(expected[left] - dst.xy[right], axis=1)
    if not np.array_equal(errors < TOL, ok) or not possible[left[ok]].all():
        raise ValueError("좌표/기술자 인덱스 또는 채점 불일치")

    key = dict(kind=kind, value=value, frame=frame)
    correct = int(ok.sum())
    row = dict(**key, detected_a=src.detected, valid_a=len(src.xy),
               detected_b=dst.detected, valid_b=len(dst.xy),
               matches=len(ok), correct=correct, incorrect=len(ok)-correct,
               precision=divide(correct, len(ok)), outside=int((~visible).sum()),
               visible_no_candidate=int((visible & ~possible).sum()),
               visible_candidate=int((visible & possible).sum()),
               wrong_outside=int((~visible[left] & ~ok).sum()),
               wrong_visible_candidate=int((visible[left] & possible[left] & ~ok).sum()),
               wrong_visible_no_candidate=int((visible[left] & ~possible[left] & ~ok).sum()),
               padded_pixels=padded_pixels(b.shape, transform) if angle else 0,
               target_pixels=b.size, target_outside=int((~in_source).sum()),
               wrong_target_outside=int((~in_source[right] & ~ok).sum()),
               **group_stats(gap, residual, ok),
               width=b.shape[1], height=b.shape[0], transform=json.dumps(transform.tolist()),
               detector="sift", params=json.dumps(settings("sift")), descriptor="baseline",
               ratio=RATIO, tol_lt_px=TOL)
    # One record per original valid descriptor, including rejected and cropped points.
    links = {int(i): k for k, i in enumerate(left)}
    records = []
    for i, (x, y, o, level, sigma) in enumerate(src.points):
        k = links.get(i)
        r = dict(**key, i=i, x=x, y=y, octave=int(o), level=int(level), sigma=sigma,
                 peak=src.angles[i], max_bin=src.desc[i].max(),
                 tx=expected[i, 0], ty=expected[i, 1], visible=bool(visible[i]),
                 nearest_px=near[i], state="unmatched", j=None, u=None, v=None,
                 target_octave=None, target_level=None, target_sigma=None, target_peak=None,
                 target_inside_source=None, delta_octave=None, delta_level=None,
                 residual_deg=None, error_px=None)
        if k is not None:
            j = right[k]
            u, v, oct_b, lev_b, sig_b = dst.points[j]
            r.update(state="correct" if ok[k] else "wrong", j=j, u=u, v=v,
                     target_octave=int(oct_b), target_level=int(lev_b), target_sigma=sig_b,
                     target_peak=dst.angles[j], target_inside_source=bool(in_source[j]),
                     delta_octave=gap[k, 0], delta_level=gap[k, 1],
                     residual_deg=residual[k], error_px=errors[k])
        records.append(r)
    return row, records, (gap, residual, ok)


def group_stats(gap, residual, ok):
    result = {}
    for name, mask in (("correct", ok), ("wrong", ~ok)):
        abs_error = np.abs(residual[mask])
        result[name+"_octave"] = distribution(gap[mask, 0])
        result[name+"_level"] = distribution(gap[mask, 1])
        result[name+"_abs_angle_median"] = np.median(abs_error) if len(abs_error) else None
        result[name+"_within_10deg"] = int((abs_error <= 10).sum())
    return result


def summarize(rows, diagnostics):
    totals = []
    for kind, value in CONDITIONS:
        group = [r for r in rows if (r["kind"], r["value"]) == (kind, value)]
        counts = {col: sum(r[col] for r in group) for col in (
            "matches", "correct", "incorrect", "detected_a", "valid_a", "detected_b",
            "valid_b", "outside", "visible_no_candidate", "visible_candidate",
            "wrong_outside", "wrong_visible_candidate", "wrong_visible_no_candidate",
            "padded_pixels", "target_pixels", "target_outside", "wrong_target_outside")}
        stats = group_stats(*(np.concatenate(v) for v in zip(*diagnostics[kind, value])))
        totals.append(dict(kind=kind, value=value, frames=len(group), **counts,
                           precision=divide(counts["correct"], counts["matches"]), **stats))
    return totals


def check_e1a(rows):
    path = STATS / "E1a.csv"
    if not path.exists():
        print("E1a.csv missing, comparison skipped")
        return
    with path.open(encoding="utf-8-sig") as stream:
        ref = {(float(r["factor"]), int(r["frame_a"])): r for r in csv.DictReader(stream)
               if r["condition"] == "downscale" and r["detector"] == "sift"}
    tested = 0
    for r in rows:
        if r["kind"] != "scale":
            continue
        key = r["value"], r["frame"]
        for col in ("detected_a", "valid_a", "detected_b", "valid_b", "matches",
                    "correct", "precision", "transform"):
            if ref.get(key, {}).get(col) != ("" if r[col] is None else str(r[col])):
                raise ValueError(f"E1a discrepancy {key} {col}")
        tested += 1
    print(f"E1a scale comparison: {tested} / 12 identical")


def run():
    start = perf_counter()
    STATS.mkdir(parents=True, exist_ok=True)
    FIG.mkdir(parents=True, exist_ok=True)
    rows, diagnostics = [], {c: [] for c in CONDITIONS}
    with (STATS / f"{PREFIX}_points.csv").open("w", newline="", encoding="utf-8-sig") as stream:
        writer = None
        for frame in range(4):
            path = ROOT / f"data/frames/set1/frame_{frame:03d}.jpg"
            image = cv2.imread(str(path))
            if image is None or image.shape[:2] != (720, 1280):
                raise ValueError(f"Set 1 입력 확인 필요 {path}")
            a = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
            src = baseline(a)
            for kind, value in CONDITIONS:
                transform_fn = downscaled_copy if kind == "scale" else rotated_copy
                b, transform = transform_fn(a, value)
                dst = baseline(b)
                row, records, diag = evaluate(src, dst, a, b, transform, kind, value, frame)
                if writer is None:
                    writer = csv.DictWriter(stream, fieldnames=list(records[0]))
                    writer.writeheader()
                writer.writerows(records)
                rows.append(row)
                diagnostics[kind, value].append(diag)
                stem = f"{kind}_{value:g}_f{frame}"
                plot_matches(FIG / f"{stem}.jpg", a, b, row, records)
                if frame == 0:
                    plot_failures(FIG / f"failure_{kind}_{value:g}.jpg", a, b, row, records)
                print(stem, row["matches"], row["correct"], flush=True)
    totals = summarize(rows, diagnostics)
    write_csv(STATS / f"{PREFIX}.csv", rows)
    write_csv(STATS / f"{PREFIX}_summary.csv", totals)
    plot_scores(FIG, totals)
    check_e1a(rows)
    print(f"E1b baseline | {len(rows)} rows | {perf_counter()-start:.3f} s")
