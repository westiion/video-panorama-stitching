"""E9. 고정한 E7 설정으로 측면 이동 영상을 합성하고 중간 결과를 보존한다."""
import json
from time import perf_counter

import cv2
import numpy as np

from extract_frames import downsample
from pipeline.chaining import chain_homographies, compute_canvas_bounds
from pipeline.matching import match_features
from pipeline.homography import ransac
from pipeline.warping import warp
from pipeline.blending import blend_images
from .E1a import write_csv
from .E2 import extract
from .E7 import ROOT, STATS
from .E8 import saved, geometry, LIMIT

FRAMES = ROOT / "data/frames/E9"
FIG = ROOT / "results/figures/E9"
ERRORS = (ValueError, OSError, np.linalg.LinAlgError, MemoryError, cv2.error)


def prepare():
    cap = cv2.VideoCapture(str(ROOT / "data/videos/set2.mov"))
    if not cap.isOpened():
        raise OSError("set2.mov")
    fps = cap.get(cv2.CAP_PROP_FPS)
    reported = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    frames = {}
    count = 0
    try:
        while True:
            ok, im = cap.read()
            if not ok:
                break
            last = im
            if count % 60 == 0:
                frames[count] = im
            count += 1
    finally:
        cap.release()
    if count < 2 or count != reported:
        raise ValueError(f"decoded={count}, reported={reported}")
    frames[count-1] = last
    manifest = []
    prev = None
    for j, (i, im) in enumerate(frames.items()):
        small = downsample(im, 1280)
        if small.shape[:2] != (720, 1280):
            raise ValueError(small.shape)
        file = FRAMES / f"frame_{i:03d}.jpg"
        ok, data = cv2.imencode(".jpg", small, [cv2.IMWRITE_JPEG_QUALITY, 95])
        if not ok or (file.exists() and file.read_bytes() != data.tobytes()):
            raise OSError(file)
        if not file.exists():
            file.write_bytes(data.tobytes())
        manifest.append(dict(interval=60, index=j, src_frame=i, actual_gap=i-prev if j else None,
                             file=file.name, width=1280, height=720, time_s=i/fps,
                             fps=fps, decoded=count, reported=reported, source_width=im.shape[1],
                             source_height=im.shape[0]))
        prev = i
    write_csv(FRAMES / "manifest.csv", manifest)
    return manifest


def estimate(a, b, left, right, row):
    matches = match_features(left.desc, right.desc, 0.6)
    row["matches"] = len(matches)
    src, dst = left.xy[matches[:, 0]], right.xy[matches[:, 1]]
    row["status"] = "ransac"
    model = ransac(src, dst, iterations=500, threshold=10, seed=0, normalize=True, refit=True)
    H, mask = model["H"], model["mask"]
    check(H)
    row.update(inliers=int(mask.sum()), outliers=int((~mask).sum()), inlier_ratio=mask.mean(),
               inlier_mean_px=model["errors"][mask].mean() if mask.any() else None,
               H=json.dumps(H.tolist()), success=True, status="ok")
    return H, (a, b, src, dst, mask, model["errors"])


def check(H):
    if not np.isfinite(H).all() or np.linalg.matrix_rank(H) < 3:
        raise ValueError("invalid H")


def pixels(im):
    return np.clip(np.rint(im), 0, 255).astype(np.uint8)


def save(file, im):
    if not cv2.imwrite(str(FIG / file), im):
        raise OSError(file)


def stitch(ids, images, pairs, info, features, snapshots):
    info["status"] = "chain"
    G = chain_homographies(pairs, len(ids)//2)
    for i, h, row in zip(ids, G, features):
        info["status"] = f"geometry {i}"
        check(h)
        row.update(geometry(h))
    bad = [(r["frame"], r["status"]) for r in features if r["status"] != "ok"]
    if bad:
        raise ValueError(bad)
    info["status"] = "canvas"
    shape, T = compute_canvas_bounds([im.shape[:2] for im in images], G, LIMIT)
    info.update(height=shape[0], width=shape[1], pixels=shape[0]*shape[1])
    for j, (i, im, h) in enumerate(zip(ids, images, G)):
        info["status"] = f"warp {i}"
        new, mask = warp(im, T @ h, shape, "inverse", "bilinear")
        if j == 0:
            acc, valid = new, mask
            continue
        info["status"] = f"blend {i}"
        out, valid, alpha = blend_images(acc, new, valid, mask, 50)
        t = perf_counter()
        # 같은 캔버스 좌표에서 이전 누적 영상, 새 워프, 합성 직후를 비교한다.
        snapshots[i] = (pixels(acc), pixels(new), pixels(out), np.uint8((alpha>0) & (alpha<1)))
        info["diagnostic_s"] += perf_counter()-t
        acc = out
    info["status"] = "save"
    save("panorama_set2.png", pixels(acc))
    info.update(status="ok", panorama_success=True)


def run():
    for folder in (FRAMES, FIG, STATS):
        folder.mkdir(parents=True, exist_ok=True)
    start = perf_counter()
    manifest = prepare()
    ids = [m["src_frame"] for m in manifest]
    ref = len(ids)//2
    t = perf_counter()
    info = dict(dataset="Set 2", frames=len(ids), ref_index=ref, reference=ids[ref],
                links=len(ids)-1, valid_links=0, inliers_mean=None, ratio_mean=None,
                width=None, height=None, pixels=None, panorama_success=False, status="features",
                total_s=None, extraction_s=t-start, diagnostic_s=0.)
    images, fs, features, rows, pairs, matches, snapshots = [], [], [], [], [], [], {}
    for m in manifest:
        im = cv2.imread(str(FRAMES / m["file"]))
        f = extract(cv2.cvtColor(im, cv2.COLOR_BGR2GRAY))
        images.append(im)
        fs.append(f)
        features.append(dict(frame=m["src_frame"], detected=f.detected, descriptors=len(f.desc),
                             status="not_chained", stretch=None, w_scale=None, w_min=None,
                             w_max=None, crosses_zero=None, finite_corners=None, corners=None, H=None))
    for j, (a,b) in enumerate(zip(ids, ids[1:])):
        row = dict(src_a=a, src_b=b, actual_gap=b-a, detected_a=fs[j].detected,
                   descriptors_a=len(fs[j].desc), detected_b=fs[j+1].detected,
                   descriptors_b=len(fs[j+1].desc), matches=None, inliers=None,
                   outliers=None, inlier_ratio=None, inlier_mean_px=None,
                   success=False, status="matching", H=None)
        try:
            H, details = estimate(a, b, fs[j], fs[j+1], row)
            pairs.append(H)
            matches.append(details)
        except ERRORS as exc:
            row["status"] += f" {exc}"
        rows.append(row)
    good = [r for r in rows if r["success"]]
    if good:
        info.update(valid_links=len(good), inliers_mean=np.mean([r["inliers"] for r in good]),
                    ratio_mean=np.mean([r["inlier_ratio"] for r in good]))
    if len(pairs) == len(rows):
        try:
            stitch(ids, images, pairs, info, features, snapshots)
        except ERRORS as exc:
            info["status"] += f" {exc}"
    else:
        info["status"] = "failed pairs " + str([(r["src_a"], r["src_b"]) for r in rows if not r["success"]])
    info["total_s"] = perf_counter()-t-info["diagnostic_s"]
    old = saved("E7_summary.csv")[0]
    baseline = {k: old.get(k) for k in info}
    baseline.update(dataset="Set 1", pixels=int(old["width"])*int(old["height"]))
    write_csv(STATS/"E9.csv", rows)
    regions = []
    for a,b,src,dst,mask,errors in matches:
        for name,sel in [("upper",src[:,1]<300), ("lower",src[:,1]>=500)]:
            regions.append(dict(src_a=a,src_b=b,region=name,matches=int(sel.sum()),
                                inliers=int(mask[sel].sum()),
                                ratio=mask[sel].mean() if sel.any() else None,
                                median_all_px=np.median(errors[sel]) if sel.any() else None))
    if regions:
        write_csv(STATS/"E9_regions.csv",regions)
    write_csv(STATS/"E9_frames.csv", features)
    write_csv(STATS/"E9_summary.csv", [baseline, info])
    print(info, flush=True)
    for i,(before,new,after,band) in snapshots.items():
        for key,im in zip(("before","warp","after","band"), (before,new,after,band*255)):
            save(f"{key}_{i}.png", im)
    from .e9_figures import figures
    figures(FIG, saved("E7.csv"), rows, dict(zip(ids,images)), matches, info)
