"""Cross-check only. Run from the repository with .venv/Scripts/python.exe -B validation/cross_check.py.

Uses the six existing JPGs. Writes only validation/metrics.json, never a panorama.
OpenCV outputs are isolated references, not inputs to the project's pipeline.
"""
import csv
import hashlib
import json
import platform
import sys
from pathlib import Path

import cv2
import numpy as np

sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from pipeline.blending import blend_images
from pipeline.chaining import chain_homographies, compute_canvas_bounds
from pipeline.description import describe, histogram
from pipeline.detection import detect
from pipeline.homography import compute_dlt, project_points, ransac, reprojection_error
from pipeline.matching import match_features
from pipeline.utils import gradient, polar, sample
from pipeline.warping import warp

CORNERS = np.array([[0., 0.], [1279., 0.], [0., 719.], [1279., 719.]])
GRID = np.array([(x, y) for y in np.linspace(0, 719, 7) for x in np.linspace(0, 1279, 9)])
PROBES = np.vstack((CORNERS, GRID))
SHIFT = np.array([[1., 0., 96.], [0., 1., 96.], [0., 0., 1.]])


def cv_project(H, xy):
    pts = np.ascontiguousarray(xy, dtype=np.float64).reshape(-1, 1, 2)
    return cv2.perspectiveTransform(pts, H).reshape(-1, 2)


def norm(v):
    return np.linalg.norm(v, axis=-1)


def rms(x):
    return float(np.sqrt(np.mean(np.square(x, dtype=np.float64))))


def pairs_as_set(m):
    return {tuple(row) for row in m}


def maxima(response):
    kernel = np.ones((5, 5), np.uint8)
    kernel[2, 2] = 0
    other = cv2.dilate(response, kernel, borderType=cv2.BORDER_REPLICATE)
    keep = (response > max(0., response.max() * .01)) & (response > other)
    return np.column_stack(np.where(keep))[:, ::-1]


def near(a, b):
    # A directional coverage diagnostic, not one-to-one correspondences.
    if not len(a) or not len(b):
        return 0
    bf = cv2.BFMatcher(cv2.NORM_L2)
    return sum(m.distance <= 2 for m in bf.match(a.astype('f'), b.astype('f')))


def harris_check(gray):
    ours = detect(gray, "harris")[0][:, :2].astype(int)
    x = gray.astype('f') / 255
    cv = maxima(cv2.cornerHarris(x, 7, 3, .04))
    # Same Gaussian integration as the project instead of cornerHarris's box filter.
    dx, dy = [cv2.Sobel(x, cv2.CV_32F, i, 1-i, ksize=3, scale=1/8) for i in (1, 0)]
    a, b, c = [cv2.GaussianBlur(t, (7, 7), 1.5) for t in (dx*dx, dx*dy, dy*dy)]
    gauss = maxima(a*c - b*b - .04 * (a+c)**2)
    return dict(ours=len(ours), opencv=len(cv), within2=near(ours, cv),
                gaussian_cv=len(gauss), same_gaussian=len(pairs_as_set(ours) & pairs_as_set(gauss)))


def dominant_angles(points, pyramid):
    # describe() does not expose its angle; reconstruct only its input to the CV control.
    u, v = (np.arange(16) - 7.5)[None, :], (np.arange(16) - 7.5)[:, None]
    angles = np.zeros(len(points))
    for o, s in np.unique(points[:, 2:4].astype(int), axis=0):
        ids = np.flatnonzero((points[:, 2] == o) & (points[:, 3] == s))
        gx, gy = gradient(pyramid[o][s])
        x, y = points[ids, :2].T / 2**o
        xx, yy = x[:, None, None]+u, y[:, None, None]+v
        mag, phi = polar(sample(gx, xx, yy), sample(gy, xx, yy))
        angles[ids] = 10 * histogram(mag.reshape(-1, 256), phi.reshape(-1, 256), 36).argmax(1)
    return angles


def descriptor_check(sift, gray, points, desc, pyramid):
    # Sample evenly across the octave/level-sorted valid rows. Keep positions, not CV redetections.
    ix = np.linspace(0, len(points)-1, min(192, len(points)), dtype=int)
    p, a = points[ix], desc[ix]
    angles = dominant_angles(p, pyramid)
    keys = [cv2.KeyPoint(float(x), float(y), float(2*sigma), float(theta), 0.,
                         int(o) + (int(layer) << 8), i)
            for i, ((x, y, o, layer, sigma), theta) in enumerate(zip(p, angles))]
    out, d = sift.compute(gray, keys)
    assert [k.class_id for k in out] == list(range(len(a))) and d.shape == a.shape
    length = norm(d)
    assert np.all(length > 0)
    b = d / length[:, None]
    # OpenCV uses upward-positive dy inside its descriptor. Relabel bins solely for measurement.
    relabeled = b.reshape(-1, 16, 8)[:, :, (-np.arange(8)) % 8].reshape(-1, 128)
    cosine = (a * relabeled).sum(1)
    return dict(rows=len(a), dims=a.shape[1], norm_self=float(norm(a).mean()),
                norm_cv=float(length.mean()), cosine_raw=float((a*b).sum(1).mean()),
                cosine_aligned=float(cosine.mean()), cosine_median=float(np.median(cosine)))


def features(image):
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    raw, pyramid = detect(gray)
    pts, d = describe(raw, pyramid)
    sift = cv2.SIFT_create(nOctaveLayers=3, contrastThreshold=.03, edgeThreshold=10, sigma=1.6)
    keys = sift.detect(gray, None)
    # Restrict to the same three octaves, collapsing multiple orientations at one site.
    sites = sorted({(k.pt[0], k.pt[1], k.octave & 255, (k.octave >> 8) & 255)
                    for k in keys if (k.octave & 255) in (0, 1, 2)})
    cvxy = np.array(sites)[:, :2]
    return pts, d, dict(harris=harris_check(gray),
                        sift=dict(ours=len(raw), valid=len(pts), cv_all=len(keys),
                                  cv_sites=len(sites), within2=near(raw[:, :2], cvxy)),
                        descriptor=descriptor_check(sift, gray, pts, d, pyramid))


def matching_check(a, b, matches):
    bf = cv2.BFMatcher(cv2.NORM_L2, crossCheck=False)
    control = {(m.queryIdx, m.trainIdx) for m, n in bf.knnMatch(a, b, k=2)
               if n.distance > 0 and m.distance < .75 * n.distance}
    direct = pairs_as_set(matches)
    return dict(ours=len(direct), opencv=len(control), common=len(direct & control),
                only_direct=len(direct-control), only_cv=len(control-direct))


def model_check(src, dst):
    model = ransac(src, dst)
    ours = model["H"]
    # These are the rows originally fed into the project's final refit, NOT its post-refit mask.
    fixed = model["sample_mask"]
    x, y = src[fixed], dst[fixed]
    fit, _ = cv2.findHomography(x, y, method=0)
    cv2.setRNGSeed(0)
    robust, mask = cv2.findHomography(src, dst, cv2.RANSAC, 3.0, maxIters=500, confidence=.995)
    if fit is None or robust is None:
        raise RuntimeError('OpenCV homography estimation failed')
    e = reprojection_error(ours, src, dst)
    ce = norm(cv_project(ours, src)-dst)
    re = norm(cv_project(robust, src)-dst)
    # Compare both fits on the *same* support. These are training residuals, not hand labels.
    report = dict(refit_n=int(fixed.sum()), refit_src_min=x.min(0).tolist(),
                  refit_src_max=x.max(0).tolist(), inliers=int(model["mask"].sum()),
                  cv_ransac_inliers=int(mask.sum()), cv_recount=int((re < 3).sum()),
                  cv_common_inliers=int((model["mask"] & (re < 3)).sum()),
                  project_error_max=float(np.max(np.abs(e-ce))),
                  rms_direct=rms(e[fixed]), rms_cv_fixed=rms(norm(cv_project(fit, x)-y)),
                  fixed_point_shift_rms=rms(norm(cv_project(ours,x)-cv_project(fit,x))),
                  fixed_corner_max=float(norm(cv_project(ours,CORNERS)-cv_project(fit,CORNERS)).max()),
                  H_direct=ours.tolist(), H_cv_fixed=fit.tolist(), H_cv_ransac=robust.tolist())
    return (ours, fit, robust), report


def synthetic_dlt():
    known = np.array([[1.03, -.07, 18.], [.05, .99, -9.], [.00017, -.00009, 1.]])
    # Exact 4-point minimal sample; independent grid, without image features or any RANSAC.
    y = cv_project(known, CORNERS)
    direct = compute_dlt(CORNERS, y)
    cv, _ = cv2.findHomography(CORNERS, y, method=0)
    expected = cv_project(known, GRID)
    return dict(direct_max=float(norm(project_points(direct, GRID)-expected).max()),
                cv_max=float(norm(cv_project(cv, GRID)-expected).max()))


def cv_walk(pairs, i, r):
    # No chain_homographies() here: apply each individual link in traversal order.
    q = PROBES.copy()
    total = np.eye(3)
    while i != r:
        if i < r:
            step = pairs[i]
            i += 1
        else:
            ok, step = cv2.invert(pairs[i-1])
            assert ok
            i -= 1
        q = cv_project(step, q)
        total = step @ total
    return q, total


def bounds(corners):
    all_xy = np.vstack(corners)
    lo, hi = np.floor(all_xy.min(0)), np.ceil(all_xy.max(0))
    wh = (hi-lo+1).astype(int)
    return dict(wh=wh.tolist(), pixels=int(wh[0]*wh[1]), shift=(-lo).tolist())


def chaining_check(models, shapes):
    # Use only the logged default N//2, no sweeps over references.
    r = len(shapes)//2
    direct = chain_homographies([row[0] for row in models])
    result = dict(reference=r, max_delta_per_frame=[])
    own_xy = [project_points(g, PROBES) for g in direct]
    result["ours"] = bounds([q[:4] for q in own_xy])
    try:
        hw, T = compute_canvas_bounds(shapes, direct)
        result["guard"] = "ok"
        assert list(hw[::-1]) == result["ours"]["wh"]
        assert list(T[:2, 2]) == result["ours"]["shift"]
    except ValueError as exc:
        result["guard"] = str(exc)
    for k, key in enumerate(("cv_walk_same_H", "cv_fixed", "cv_ransac")):
        links = [row[k] for row in models]
        xy, z_values = [], []
        for i in range(len(shapes)):
            q, H = cv_walk(links, i, r)
            z = CORNERS @ H[2, :2] + H[2, 2]
            xy.append(q[:4])
            z_values.append(z.tolist())
            if k == 0:
                result["max_delta_per_frame"].append(float(norm(q-own_xy[i]).max()))
        # Finite corner coordinates alone are not bounds if a line at infinity crosses a frame.
        crossed = [i for i,z in enumerate(z_values) if min(z) <= 0 <= max(z)]
        # z by itself depends on the arbitrary matrix scale. The centre is the
        # mean of the corners under a linear homogeneous denominator.
        z0 = np.asarray(z_values[0])
        result[key] = dict(corners=[c.tolist() for c in xy], z=z_values, pole_frames=crossed,
                           frame0_z_over_center=(z0/z0.mean()).tolist())
        if not crossed:
            result[key].update(bounds(xy))
    return direct, result


def rotation_diagnostic(folder):
    """Ideal pinhole model using only the supplied script's assumed FoV and measured angles."""
    meta = json.loads((folder/'summary.json').read_text())
    with (folder/'manifest.csv').open(newline="") as f:
        a = [float(row['cum_deg']) for row in csv.DictReader(f) if row['selected']=='True']
    half = meta['hfov_deg_assumed']/2
    delta = abs(a[len(a)//2]-a[0])
    return dict(angles=a, half_fov=half, delta=delta, outer_angle=delta+half,
                signed_depth=float(np.cos(np.deg2rad(delta+half))))


def difference(a, b, mask):
    if not mask.any():
        return None
    d = np.abs(a[mask] - b[mask])
    return dict(pixels=int(mask.sum()), mae=float(d.mean(dtype='d')), max=float(d.max()),
                p99=float(np.percentile(d,99)), over_one=int((d > 1).any(axis=1).sum()))


def warp_check(image, H, hw):
    h,w = hw
    a, ma = warp(image, H, hw)
    # Both read the same uint8 values, but request float output to avoid extra rounding.
    b = cv2.warpPerspective(image.astype('f'), H, (w,h), flags=cv2.INTER_LINEAR,
                             borderMode=cv2.BORDER_CONSTANT, borderValue=0)
    ok, inv = cv2.invert(H)
    assert ok
    strict = np.zeros(hw, bool)
    iy, ix = image.shape[:2]
    for start in range(0,h,80):
        rows = min(80,h-start)
        yy, xx = np.mgrid[start:start+rows, :w]
        x,y = cv_project(inv, np.column_stack((xx.ravel(), yy.ravel()))).T
        strict[start:start+rows] = ((x >= -1e-7) & (x <= ix-1+1e-7) &
                                    (y >= -1e-7) & (y <= iy-1+1e-7)).reshape(rows,w)
    valid = ma & strict
    outside = (~strict) & np.any(b!=0, axis=2)
    # A warped unit image measures how much of a bilinear footprint lies inside
    # the source. The project rejects centres outside even for partial coverage.
    support = cv2.warpPerspective(np.ones((iy,ix), 'f'), H, (w,h), flags=cv2.INTER_LINEAR,
                                  borderMode=cv2.BORDER_CONSTANT, borderValue=0)
    partial = (support > 0) & (support < 1)
    return (a, ma), dict(valid_ours=int(ma.sum()), valid_cv_coords=int(strict.sum()),
                         mask_xor=int((ma^strict).sum()), common=difference(a,b,valid),
                         cv_nonblack_outside=int(outside.sum()),
                         outside_with_partial_support=int((outside & partial).sum()),
                         outside_without_support=int((outside & (support==0)).sum()),
                         full=difference(a,b,np.ones(hw,bool)))


def alpha_control(ma, mb):
    # Independent row-wise endpoints and interpolation, same full-overlap convention.
    def center(mask):
        xs = np.where(mask.any(axis=0))[0]
        return (int(xs[0])+int(xs[-1]))/2
    a = ma.astype('f')
    flip = center(mb) < center(ma)
    for i,row in enumerate(ma & mb):
        x = np.flatnonzero(row)
        if len(x)==1:
            a[i,x] = .5
        elif len(x):
            a[i,x] = np.interp(x, [x[0], x[-1]], [0.,1.] if flip else [1.,0.])
    return a


def pair_image_check(left, right, H):
    # A target-centred window with 96 px padding keeps the seam and real image borders.
    h,w = right.shape[:2]
    hw = h+192, w+192
    (a,ma), measured = warp_check(left, SHIFT @ H, hw)
    b = np.zeros_like(a)
    mb = np.zeros_like(ma)
    b[96:96+h,96:96+w], mb[96:96+h,96:96+w] = right, True
    image, mask, alpha = blend_images(a,b,ma,mb)
    agree = alpha_control(ma, mb)
    valid = ma | mb
    first = alpha * ma
    second = (1-alpha) * mb
    ref = cv2.blendLinear(a,b,first,second)
    joined = dict(coverage=int(valid.sum()), mask_xor=int((mask^valid).sum()),
                  alpha_max=float(np.max(np.abs(alpha-agree))),
                  overlap=difference(image,ref,ma & mb), union=difference(image,ref,valid),
                  outside_max=float(np.abs(ref[~valid]-image[~valid]).max()),
                  epsilon_adjusted_max=float(np.abs(ref*(1+np.float32(1e-5))-image).max()))
    return measured, joined


def run_set(index):
    name = f"set{index}"
    folder = ROOT/'data'/'frames'/name
    s = json.loads((folder/'summary.json').read_text())
    assert s['video']==f'data/videos/{name}.mov'
    frames, saved, pts, des = [], [], [], []
    for rec in s['saved']:
        p = folder/rec['file']
        image = cv2.imread(str(p))
        assert image is not None and image.shape == (720,1280,3)
        a, b, report = features(image)
        frames.append(image)
        saved.append(dict(file=p.name, source_frame=rec['src_frame'],
                          sha256=hashlib.sha256(p.read_bytes()).hexdigest(), **report))
        pts.append(a)
        des.append(b)
        print(name, p.name, "features checked", flush=True)
    models, edges = [], []
    for i in range(len(frames)-1):
        matches = match_features(des[i], des[i+1])
        matching = matching_check(des[i],des[i+1],matches)
        x = pts[i][matches[:,0], :2]
        y = pts[i+1][matches[:,1], :2]
        row, fit = model_check(x,y)
        models.append(row)
        pixels, blend = pair_image_check(frames[i],frames[i+1],row[0])
        edges.append(dict(pair=[i,i+1], matching=matching, homography=fit,
                          warp=pixels, blend=blend))
        print(name, i, "matches, H, warp and blend checked", flush=True)
    G, chain = chaining_check(models, [im.shape for im in frames])
    out = dict(frames=saved, pairs=edges, chain=chain)
    if index==1:
        out['rotation_model'] = rotation_diagnostic(folder)
        # Never allocate the rejected 25452 x 9698 canvas. Inspect a real enlarged corner.
        center = project_points(G[0],CORNERS)[2]
        T = np.eye(3)
        T[:2,2] = [256,192] - np.rint(center)
        out['extreme_roi'] = warp_check(frames[0], T@G[0], (384,512))[1]
        out['extreme_roi']['T'] = T.tolist()
        out['integer_translation'] = warp_check(frames[0], SHIFT,(912,1472))[1]
    return out


def numeric_checks(report):
    """Regression checks for equivalent operations only, not detector counts or RANSAC agreement."""
    sets = [report["set1"], report["set2"]]
    edges = [e for s in sets for e in s["pairs"]]
    warps = [e["warp"] for e in edges] + [sets[0]["extreme_roi"]]
    return {
        "known_H_both_max_under_0.001_px": max(report["exact_dlt"].values()) < .001,
        "same_H_all_points_under_1e-6_px": all(
            max(s["chain"]["max_delta_per_frame"]) < 1e-6 for s in sets),
        "same_H_bounds_equal": all(
            s["chain"]["ours"]["wh"] == s["chain"]["cv_walk_same_H"]["wh"]
            and s["chain"]["ours"]["shift"] == s["chain"]["cv_walk_same_H"]["shift"]
            for s in sets),
        "translation_exact": sets[0]["integer_translation"]["full"]["max"] == 0,
        "mask_centres_equal": all(w["mask_xor"] == 0 for w in warps),
        "valid_warp_mae_under_1_level": all(w["common"]["mae"] < 1 for w in warps),
        "outside_pixels_have_support": all(w["outside_without_support"] == 0 for w in warps),
        "blend_equal_within_0.01_level": all(
            e["blend"]["union"]["max"] < .01 and e["blend"]["mask_xor"] == 0
            and e["blend"]["alpha_max"] < 1e-6 for e in edges),
    }


def main():
    report = dict(python=platform.python_version(), opencv=cv2.__version__, numpy=np.__version__,
                  exact_dlt=synthetic_dlt(), set1=run_set(1), set2=run_set(2))
    report["checks"] = numeric_checks(report)
    dest = Path(__file__).with_name('metrics.json')
    dest.write_text(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False)+'\n',
                    encoding='utf-8')
    print('Saved:', dest)
    failed = [key for key, value in report["checks"].items() if not value]
    if failed:
        raise SystemExit(f"Review numeric checks: {failed}")
    print('All numerical controls passed.')


if __name__ == '__main__':
    main()
