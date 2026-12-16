"""E1b step 1 — paired evaluation on the same raw SIFT points, no detector changes."""
import csv
from collections import Counter, defaultdict
from dataclasses import dataclass
from hashlib import sha256
from time import perf_counter

import cv2
import numpy as np

from pipeline.detection import detect
from pipeline.description import describe
from pipeline.matching import match_features
from pipeline.homography import project_points
from test_pairs import correct_matches, downscaled_copy, rotated_copy
from .E1a import ROOT, RATIO, TOL, divide, write_csv
from .E1b import CONDITIONS, STATS, inside, nearest_positions
from .scale_adaptive_figures import charts, examples

PREFIX = "E1b_scale_adaptive"
FIG = ROOT / "results/figures/E1b/scale_adaptive"
MODES = ("base", "adaptive", "common_base", "common_adaptive")


@dataclass
class View:
    ids: np.ndarray
    points: np.ndarray
    desc: np.ndarray

    def restrict(self, indices):
        return View(self.ids[indices], self.points[indices], self.desc[indices])


def extract(gray):
    raw, pyramid = detect(gray, "sift")
    views = []
    for adaptive in (False, True):
        p, d, ids = describe(raw, pyramid, scale_adaptive=adaptive, return_indices=True)
        if not np.array_equal(p, raw[ids]) or len(d) != len(ids):
            raise ValueError("invalid raw index mapping")
        views.append(View(ids, p, d))
    base, imp = views
    common, ia, ib = np.intersect1d(base.ids, imp.ids, return_indices=True)
    mid = raw[common, 3] == 2
    if not np.array_equal(base.desc[ia[mid]], imp.desc[ib[mid]]):
        raise ValueError("reference-level descriptor changed")
    views.extend((base.restrict(ia), imp.restrict(ib)))
    digest = sha256(raw.tobytes()+base.points.tobytes()+base.desc.tobytes()).hexdigest()
    return raw, dict(zip(MODES, views)), digest


def score(a, b, transform):
    pairs = match_features(a.desc, b.desc, RATIO)
    ok = correct_matches(a.points[:, :2], b.points[:, :2], pairs, transform)
    left, right = pairs.T
    levels = a.points[left, 3] != b.points[right, 3]
    metrics = dict(valid_a=len(a.ids), valid_b=len(b.ids), matches=len(pairs),
                   correct=int(ok.sum()), incorrect=int((~ok).sum()),
                   different_level_matches=int(levels.sum()),
                   different_level_correct=int((ok & levels).sum()))
    return metrics, (left, right, ok)


def track(a, b, result, expected, visible, raw_n):
    left, right, ok = result
    ids = a.ids[left]
    state = np.full(raw_n, "invalid", dtype="U9")
    state[a.ids] = "rejected"
    state[ids] = np.where(ok, "correct", "wrong")
    targets = np.full(raw_n, -1)
    targets[ids] = b.ids[right]
    candidate = nearest_positions(expected, b.points[:, :2]) < TOL
    category = np.where(~visible, "cropped", np.where(candidate, "candidate", "absent"))
    if np.any((state == "correct") & (category != "candidate")):
        raise ValueError("inconsistent geometric diagnostic")
    return state, targets, category


def verify_archive(old, points, views, target, result, counts):
    for col in ("matches", "correct", "incorrect", "valid_a", "valid_b"):
        if int(old[col]) != counts["base_"+col]:
            raise ValueError(f"Baseline differs in {col}")
    if (int(old["detected_a"]), int(old["detected_b"])) != (counts["detected_a"], counts["detected_b"]):
        raise ValueError("Detector count changed")
    if len(points) != len(views.ids):
        raise ValueError("Baseline point count changed")
    match = {int(i): (int(j), "correct" if flag else "wrong") for i, j, flag in zip(*result)}
    for i, p in enumerate(points):
        j, state = match.get(i, (None, "unmatched"))
        if (int(p["i"]) != i or p["state"] != state or
                tuple(map(float, (p["x"], p["y"], p["octave"], p["level"], p["sigma"]))) != tuple(views.points[i])):
            raise ValueError(f"Archived source differs at {i}")
        if j is not None and (int(p["j"]) != j or
                tuple(map(float, (p["u"], p["v"], p["target_octave"], p["target_level"]))) != tuple(target.points[j, :4])):
            raise ValueError(f"Archived target differs at {i}")


def compare(key, a, b, trans, shape, old, archive):
    raw, sources, hash_a = a
    dst, targets, hash_b = b
    expected = project_points(trans, raw[:, :2])
    visible = inside(expected, shape)
    counts = dict(detected_a=len(raw), detected_b=len(dst))
    tracks = []
    for mode in MODES:
        src, tgt = sources[mode], targets[mode]
        metrics, result = score(src, tgt, trans)
        counts.update({mode+"_"+k: v for k, v in metrics.items()})
        if mode == "base":
            verify_archive(old, archive, src, tgt, result, counts)
        if mode in ("base", "adaptive"):
            tracks.append(track(src, tgt, result, expected, visible, len(raw)))
    for side, views in (("a", sources), ("b", targets)):
        common = len(views["common_base"].ids)
        counts["added_"+side] = len(views["adaptive"].ids)-common
        counts["lost_"+side] = len(views["base"].ids)-common
    (s0, t0, g0), (s1, t1, g1) = tracks
    for label, states, groups in (("base", s0, g0), ("adaptive", s1, g1)):
        for group in ("candidate", "absent", "cropped"):
            counts[label+"_wrong_"+group] = int(((states == "wrong") & (groups == group)).sum())
    for before in ("correct", "wrong", "rejected", "invalid"):
        for after in ("correct", "wrong", "rejected", "invalid"):
            counts[before+"_to_"+after] = int(((s0 == before) & (s1 == after)).sum())
    old_ids = {rid: i for i, rid in enumerate(sources["base"].ids)}
    records = []
    for rid, (x, y, octave, level, sigma) in enumerate(raw):
        rec = dict(**key, raw_id=rid, baseline_i=old_ids.get(rid), x=x, y=y,
                   octave=int(octave), level=int(level), sigma=sigma,
                   tx=expected[rid, 0], ty=expected[rid, 1])
        for label, (state, target, group) in zip(("base", "adaptive"), tracks):
            j = target[rid]
            q = dst[j] if j >= 0 else None
            fields = dict(state=state[rid], group=group[rid], raw_j=j if j >= 0 else None,
                          u=q[0] if j >= 0 else None, v=q[1] if j >= 0 else None,
                          delta_level=int(level-q[3]) if j >= 0 else None,
                          error_px=np.linalg.norm(expected[rid]-q[:2]) if j >= 0 else None)
            rec.update({label+"_"+k: v for k, v in fields.items()})
        records.append(rec)
    return counts, records, dict(base_sha256_a=hash_a, base_sha256_b=hash_b)


def with_rates(key, counts):
    row = {**key, **counts}
    for prefix in ("", "common_"):
        for version in ("base_", "adaptive_"):
            p = prefix + version
            row[p+"precision"] = divide(row[p+"correct"], row[p+"matches"])
            row[p+"different_level_precision"] = divide(row[p+"different_level_correct"],
                                                         row[p+"different_level_matches"])
        a, b = (row[prefix+v+"_precision"] for v in ("base", "adaptive"))
        row[prefix+"delta_pp"] = (b-a)*100 if None not in (a,b) else None
        row[prefix+"delta_correct"] = row[prefix+"adaptive_correct"]-row[prefix+"base_correct"]
    return row


def run():
    start = perf_counter()
    FIG.mkdir(parents=True, exist_ok=True)
    def key(r):
        return int(r["frame"]), r["kind"], float(r["value"])

    archive = defaultdict(list)
    with (STATS/"E1b_baseline_points.csv").open(encoding="utf-8-sig") as f:
        for r in csv.DictReader(f):
            archive[key(r)].append(r)
    with (STATS/"E1b_baseline.csv").open(encoding="utf-8-sig") as f:
        reference = {key(r): r for r in csv.DictReader(f)}
    rows = []
    sums = {c: Counter() for c in CONDITIONS}
    with (STATS/f"{PREFIX}_points.csv").open("w", newline="", encoding="utf-8-sig") as f:
        writer = None
        for frame in range(4):
            path = ROOT/f"data/frames/set1/frame_{frame:03d}.jpg"
            gray = cv2.cvtColor(cv2.imread(str(path)), cv2.COLOR_BGR2GRAY)
            source = extract(gray)
            for kind, value in CONDITIONS:
                fn = downscaled_copy if kind == "scale" else rotated_copy
                copy, transform = fn(gray, value)
                target = extract(copy)
                idx = frame, kind, value
                info = dict(frame=frame, kind=kind, value=value)
                counts, records, hashes = compare(info, source, target, transform, copy.shape,
                                                   reference[idx], archive.pop(idx))
                if writer is None:
                    writer = csv.DictWriter(f, fieldnames=list(records[0]))
                    writer.writeheader()
                writer.writerows(records)
                sums[kind, value].update(counts)
                rows.append({**with_rates(info, counts), **hashes})
                examples(FIG, gray, copy, info, records)
                print(idx, counts["base_correct"], counts["adaptive_correct"], flush=True)
    summary = [with_rates(dict(kind=k, value=v, frames=4), counts)
               for (k, v), counts in sums.items()]
    write_csv(STATS/f"{PREFIX}.csv", rows)
    write_csv(STATS/f"{PREFIX}_summary.csv", summary)
    charts(FIG, summary)
    print(f"Archived baseline verified for {len(rows)} pairs | {perf_counter()-start:.3f} s")
