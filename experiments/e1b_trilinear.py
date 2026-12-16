"""E1b V2. Only the 128-D descriptor histogram interpolation changes from V1."""
import csv
from collections import Counter, defaultdict
from hashlib import sha256
from time import perf_counter

import cv2
import numpy as np

from pipeline.detection import detect
from pipeline.description import describe
from pipeline.homography import project_points
from test_pairs import downscaled_copy, rotated_copy
from .E1a import ROOT, divide, write_csv
from .E1b import CONDITIONS, STATS, inside
from .e1b_scale_adaptive import View, score, track, verify_archive
from .trilinear_figures import charts, examples

PREFIX = "E1b_trilinear"
FIG = ROOT / "results/figures/E1b/trilinear"
VERSIONS = ("base", "v1", "v2")


def extract(image, name):
    raw, pyramid = detect(image, "sift")
    views = {}
    times = defaultdict(list)
    timing = dict(image=name, detected=len(raw))
    # Warm all three versions once, then rotate which version runs first.
    for repeat in (-1, 0, 1, 2):
        for version in VERSIONS[repeat:] + VERSIONS[:repeat]:
            start = perf_counter()
            p, d, ids = describe(raw, pyramid, scale_adaptive=version != "base",
                                 trilinear=version == "v2", return_indices=True)
            elapsed = (perf_counter()-start)*1000
            if repeat >= 0:
                times[version].append(elapsed)
                if not np.array_equal(d, views[version].desc) or not np.array_equal(ids, views[version].ids):
                    raise ValueError("Non-repeatable descriptors")
                continue
            if (d.shape != (len(p),128) or not np.array_equal(raw[ids],p)
                    or not np.isfinite(d).all()
                    or not np.allclose(np.linalg.norm(d,axis=1), 1, atol=1e-6, rtol=0)):
                raise ValueError("Descriptor validation failed")
            views[version] = View(ids,p,d)
    for v in VERSIONS:
        view = views[v]
        timing[v+"_valid"] = len(view.ids)
        timing[v+"_sha256"] = sha256(raw.tobytes()+view.points.tobytes()+view.desc.tobytes()).hexdigest()
        for i, ms in enumerate(times[v]):
            timing[f"{v}_ms_{i+1}"] = ms
        timing[v+"_ms"] = float(np.median(times[v]))
    timing["same_ids"] = np.array_equal(views["v1"].ids, views["v2"].ids)
    return raw, views, timing


def archive(prefix, suffix):
    with (STATS / f"E1b_{prefix}{suffix}.csv").open(encoding="utf-8-sig") as f:
        for row in csv.DictReader(f):
            yield (int(row["frame"]),row["kind"],float(row["value"])), row


def common(views):
    a,b = views["v1"],views["v2"]
    _, i,j = np.intersect1d(a.ids,b.ids,return_indices=True)
    return a.restrict(i),b.restrict(j)


def evaluate(info, source, target, transform, shape, prior, past_points, old_v1):
    raw, a, ta = source
    dst, b, tb = target
    expected = project_points(transform,raw[:,:2])
    visible = inside(expected, shape)
    counts = dict(detected_a=len(raw),detected_b=len(dst))
    tracks = {}
    for v in VERSIONS:
        metrics, result = score(a[v],b[v],transform)
        counts.update({v+"_"+col: n for col,n in metrics.items()})
        counts[v+"_ms_a"] = ta[v+"_ms"]
        counts[v+"_ms_b"] = tb[v+"_ms"]
        if v == "base":
            verify_archive(prior,past_points,a[v],b[v],result,counts)
        tracks[v] = track(a[v],b[v],result,expected,visible,len(raw))
        state, _, group = tracks[v]
        for g in ("candidate","absent","cropped"):
            counts[f"{v}_wrong_{g}"] = int(((state=="wrong") & (group==g)).sum())
        for level in (1,2,3):
            counts[f"{v}_level{level}_correct"] = int(((state=="correct") & (raw[:,3]==level)).sum())
    same = ta["same_ids"] and tb["same_ids"]
    counts["valid_sets_changed"] = int(not same)
    for v, src, tgt in zip(("v1","v2"),common(a),common(b)):
        if same:
            for field in ("valid_a","valid_b","matches","correct"):
                counts["common_"+v+"_"+field] = counts[v+"_"+field]
        else:
            m,_ = score(src,tgt,transform)
            for field in ("valid_a","valid_b","matches","correct"):
                counts["common_"+v+"_"+field] = m[field]
    base, one, two = [tracks[v][0] for v in VERSIONS]
    for before in ("wrong","correct","rejected","invalid"):
        for after in ("wrong","correct","rejected","invalid"):
            counts[before+"_to_"+after] = int(((one==before)&(two==after)).sum())
    lost = (base=="correct") & (one=="rejected")
    for status in ("correct","wrong","rejected","invalid"):
        counts["lost_to_"+status] = int((lost & (two==status)).sum())
    if len(raw) != len(old_v1):
        raise ValueError("V1 detection count mismatch")
    records = []
    for i, old in enumerate(old_v1):
        x,y,o,s,_ = raw[i]
        if (int(old["raw_id"])!=i or (x,y,o,s)!=tuple(float(old[k]) for k in ("x","y","octave","level"))
                or old["base_state"]!=base[i] or old["adaptive_state"]!=one[i]
                or int(old["adaptive_raw_j"] or -1)!=tracks["v1"][1][i]
                or old["adaptive_group"]!=tracks["v1"][2][i]):
            raise ValueError(f"V1 archive mismatch at {info}, raw {i}")
        row = dict(**info,raw_id=i,x=x,y=y,octave=int(o),level=int(s),tx=expected[i,0],ty=expected[i,1])
        for v in VERSIONS:
            states, targets, groups = tracks[v]
            j = int(targets[i])
            row[v+"_state"] = states[i]
            row[v+"_group"] = groups[i]
            row[v+"_raw_j"] = j if j>=0 else None
            row[v+"_u"] = dst[j,0] if j>=0 else None
            row[v+"_v"] = dst[j,1] if j>=0 else None
            row[v+"_error_px"] = np.linalg.norm(expected[i]-dst[j,:2]) if j>=0 else None
        records.append(row)
    return counts,records


def rates(key, counts):
    row = dict(**key, **counts)
    for v in (*VERSIONS,"common_v1","common_v2"):
        row[v+"_precision"] = divide(row[v+"_correct"],row[v+"_matches"])
    row["delta_correct"] = row["v2_correct"]-row["v1_correct"]
    p,q = row["v1_precision"],row["v2_precision"]
    row["delta_pp"] = (q-p)*100 if None not in (p,q) else None
    return row


def run():
    start = perf_counter()
    FIG.mkdir(parents=True,exist_ok=True)
    reference = dict(archive("baseline",""))
    baseline_points, v1_points = defaultdict(list), defaultdict(list)
    for k,r in archive("baseline","_points"):
        baseline_points[k].append(r)
    for k,r in archive("scale_adaptive","_points"):
        v1_points[k].append(r)
    rows, timing = [], []
    totals = {c:Counter() for c in CONDITIONS}
    with (STATS/f"{PREFIX}_points.csv").open("w",encoding="utf-8-sig",newline="") as f:
        writer = None
        for i in range(4):
            path = ROOT/f"data/frames/set1/frame_{i:03d}.jpg"
            gray = cv2.cvtColor(cv2.imread(str(path)),cv2.COLOR_BGR2GRAY)
            source = extract(gray,f"original_f{i}")
            timing.append(source[2])
            for kind,value in CONDITIONS:
                fn = downscaled_copy if kind=="scale" else rotated_copy
                copy,transform = fn(gray,value)
                stem = f"{kind}_{value:g}_f{i}"
                target = extract(copy,stem)
                timing.append(target[2])
                k = (i,kind,value)
                info = dict(frame=i,kind=kind,value=value)
                counts,records = evaluate(info,source,target,transform,copy.shape,reference[k],
                                          baseline_points.pop(k),v1_points.pop(k))
                if writer is None:
                    writer = csv.DictWriter(f,fieldnames=list(records[0]))
                    writer.writeheader()
                writer.writerows(records)
                rows.append(rates(info,counts))
                totals[kind,value].update(counts)
                examples(FIG,gray,copy,info,records)
                print(stem,counts["v1_correct"],counts["v2_correct"],flush=True)
    summary = [rates(dict(kind=k,value=v,frames=4),n) for (k,v),n in totals.items()]
    write_csv(STATS/f"{PREFIX}.csv",rows)
    write_csv(STATS/f"{PREFIX}_summary.csv",summary)
    write_csv(STATS/f"{PREFIX}_timing.csv",timing)
    charts(FIG,summary,timing)
    print(f"Baseline + V1 archives checked, 24 pairs, {perf_counter()-start:.3f} s")
