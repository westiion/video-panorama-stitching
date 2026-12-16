"""E1b two-factor ablation, with no changes to detection or description."""
import csv
import tempfile
from collections import Counter
from time import perf_counter

import cv2
import numpy as np

from pipeline.detection import detect
from pipeline.description import describe
from pipeline.homography import project_points
from test_pairs import downscaled_copy, rotated_copy
from .E1a import ROOT, divide, write_csv
from .E1b import CONDITIONS, inside
from .e1b_scale_adaptive import View, score, track
from .ablation_figures import charts, examples

# Ordered as s0t0, s1t0, s0t1, s1t1.
OPTIONS = {"base": (False, False), "v1": (True, False),
           "tri": (False, True), "final": (True, True)}
COMMON = ("common_tri", "common_final")
PREFIX = "E1b_ablation"


def extract(image):
    raw, pyramid = detect(image, "sift")
    views = {}
    for version, (scale, interp) in OPTIONS.items():
        p, d, ids = describe(raw, pyramid, scale_adaptive=scale, trilinear=interp,
                             return_indices=True)
        if not np.array_equal(p, raw[ids]) or d.shape != (len(ids),128) or not np.isfinite(d).all():
            raise ValueError("Invalid descriptor or ID alignment")
        views[version] = View(ids, p, d)
    # Intersect raw IDs independently on the source and target. Re-match after filtering.
    _, left, right = np.intersect1d(views["tri"].ids, views["final"].ids, return_indices=True)
    views["common_tri"] = views["tri"].restrict(left)
    views["common_final"] = views["final"].restrict(right)
    return raw, views


def reference_tables(stats):
    refs = {}
    for stage in ("baseline", "scale_adaptive", "trilinear"):
        with (stats/f"E1b_{stage}.csv").open(encoding="utf-8-sig") as stream:
            refs[stage] = {(int(r["frame"]),r["kind"],float(r["value"])):r
                           for r in csv.DictReader(stream)}
    return refs


def verify(refs, key, row):
    for stage, version, prefix in (("baseline","base",""), ("scale_adaptive","v1","adaptive_"),
                                   ("trilinear","final","v2_"), ("trilinear","v1","v1_"),
                                   ("trilinear","base","base_")):
        old = refs[stage][key]
        for col in ("detected_a","detected_b","valid_a","valid_b","matches",
                    "correct","incorrect","precision"):
            shared = col.startswith("detected")
            observed = row[col if shared else version+"_"+col]
            expected = old[col if shared else prefix+col]
            if expected != ("" if observed is None else str(observed)):
                raise ValueError(f"{key} {stage}/{version} {col}: {observed} vs {expected}")


def compare(info, a, b, transform, shape):
    raw, src = a
    target, dst = b
    expected = project_points(transform,raw[:,:2])
    visible = inside(expected,shape)
    counts = dict(detected_a=len(raw), detected_b=len(target))
    records = [dict(**info, raw_id=i, x=p[0], y=p[1], octave=int(p[2]), level=int(p[3]),
                    tx=q[0], ty=q[1]) for i,(p,q) in enumerate(zip(raw,expected))]
    for v in (*OPTIONS,*COMMON):
        metrics, result = score(src[v],dst[v],transform)
        counts.update({v+"_"+k:n for k,n in metrics.items()})
        left, right, ok = result
        levels = src[v].points[left,3]
        for level in (1,2,3):
            counts[f"{v}_level{level}_correct"] = int((ok & (levels==level)).sum())
        if v in COMMON:
            continue
        states, ids, groups = track(src[v],dst[v],result,expected,visible,len(raw))
        for group in ("candidate","absent","cropped"):
            counts[v+"_wrong_"+group] = int(((states=="wrong") & (groups==group)).sum())
        for r, state, j, group, q in zip(records,states,ids,groups,expected):
            r[v+"_state"] = state
            r[v+"_group"] = group
            r[v+"_raw_j"] = j if j>=0 else None
            r[v+"_u"] = target[j,0] if j>=0 else None
            r[v+"_v"] = target[j,1] if j>=0 else None
            r[v+"_error_px"] = np.linalg.norm(target[j,:2]-q) if j>=0 else None
    return counts, records


def rates(info, counts):
    row = {**info, **counts}
    for v in (*OPTIONS,*COMMON):
        row[v+"_precision"] = divide(row[v+"_correct"],row[v+"_matches"])
    return row


def contributions(r):
    data = {k:r[k] for k in ("kind","value","pairs")}
    for field, suffix, multiplier in (("correct","correct",1), ("precision","pp",100)):
        def effect(name, positive, negative):
            a,b = r[positive+"_"+field], r[negative+"_"+field]
            val = None if None in (a,b) else (a-b)*multiplier
            data[name+"_"+suffix] = val
            return val
        scale = effect("scale_only","v1","base")
        effect("trilinear_only","tri","base")
        with_tri = effect("remove_scale","final","tri")
        effect("remove_trilinear","final","v1")
        effect("common_remove_scale","common_final","common_tri")
        effect("final_gain","final","base")
        data["interaction_"+suffix] = None if None in (scale,with_tri) else with_tri-scale
    for name in ("remove_scale", "remove_trilinear", "common_remove_scale"):
        ref = "common_final_correct" if name.startswith("common") else "final_correct"
        data[name+"_pct"] = divide(data[name+"_correct"]*100,r[ref])
    return data


def run(results=None):
    start = perf_counter()
    results = ROOT/"results" if results is None else results
    stats, figures = results/"statistics", results/"figures/E1b/ablation"
    refs = reference_tables(stats)
    figures.mkdir(exist_ok=True,parents=True)
    rows = []
    totals = {c:Counter() for c in CONDITIONS}
    with (stats/f"{PREFIX}_points.csv").open("w",newline="",encoding="utf-8-sig") as f:
        writer = None
        for i in range(4):
            path = ROOT/f"data/frames/set1/frame_{i:03d}.jpg"
            gray = cv2.cvtColor(cv2.imread(str(path)),cv2.COLOR_BGR2GRAY)
            source = extract(gray)
            for kind,value in CONDITIONS:
                fn = downscaled_copy if kind=="scale" else rotated_copy
                copy,transform = fn(gray,value)
                info = dict(frame=i,kind=kind,value=value)
                counts, records = compare(info,source,extract(copy),transform,copy.shape)
                row = rates(info,counts)
                verify(refs,(i,kind,value),row)
                rows.append(row)
                totals[kind,value].update(counts)
                if writer is None:
                    writer = csv.DictWriter(f,fieldnames=list(records[0]))
                    writer.writeheader()
                writer.writerows(records)
                if i==0:
                    examples(figures,gray,copy,info,records)
                print(kind,value,i,[counts[v+"_correct"] for v in OPTIONS],flush=True)
    summary = [rates(dict(kind=k,value=v,pairs=4),n) for (k,v),n in totals.items()]
    for category in ("scale","rotation","all"):
        selected = [n for (k,_),n in totals.items() if category in (k,"all")]
        total = Counter()
        for n in selected:
            total.update(n)
        summary.append(rates(dict(kind=category,value="total",pairs=len(selected)*4),total))
    effects = [contributions(r) for r in summary]
    write_csv(stats/f"{PREFIX}.csv",rows)
    write_csv(stats/f"{PREFIX}_summary.csv",summary)
    write_csv(stats/f"{PREFIX}_contributions.csv",effects)
    charts(figures,summary[:6],effects[:6])
    print(f"Verified 24 pairs against all three archives | {perf_counter()-start:.3f} s")


def run_all():
    """Isolate stage output and inter-stage CSV dependencies in a fresh directory."""
    from . import E1b, e1b_scale_adaptive, e1b_trilinear
    from pathlib import Path
    parent = ROOT/"results/reproductions"
    parent.mkdir(parents=True,exist_ok=True)
    dest = Path(tempfile.mkdtemp(prefix="E1b-",dir=parent))
    print("E1b reproduction",dest,flush=True)
    for stage in (E1b,e1b_scale_adaptive,e1b_trilinear):
        old_stats, old_fig = stage.STATS, stage.FIG
        try:
            stage.STATS = dest/"statistics"
            stage.FIG = dest/"figures/E1b"/old_fig.name
            stage.run()
        finally:
            stage.STATS, stage.FIG = old_stats, old_fig
    run(dest)
