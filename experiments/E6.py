"""E6. E5 D의 저장 영상과 마스크를 고정하고 수평 밴드만 변경한다."""
import json
from time import perf_counter

import numpy as np
from PIL import Image

from pipeline.blending import blend_images
from .E1a import ROOT, write_csv

BANDS = {"A": 0, "B": 10, "C": 50, "D": 200, "E": None}
STATS = ROOT / "results/statistics"
SOURCE = ROOT / "results/figures/E5/frames"
FIG = ROOT / "results/figures/E6"
# E5 워핑 결과에서 선정한 목표 캔버스 좌표. x, y, 폭, 높이, 인접 프레임 시작 번호
REGIONS = {"sky": (1960, 884, 256, 106, 1),
           "lamp": (1960, 1060, 256, 148, 1),
           "rail": (2610, 1230, 256, 192, 2),
           "branches": (2910, 880, 256, 152, 2)}


def load_inputs():
    geometry = json.loads((STATS/"E5_geometry.json").read_text(encoding="utf-8"))
    shape = tuple(geometry["canvas_hw"])
    images, masks = [], []
    for i in range(4):
        with Image.open(SOURCE/f"f{i}_D.png") as im:
            images.append(np.asarray(im.convert("RGB")))
        with Image.open(SOURCE/f"f{i}_D_mask.png") as im:
            if im.mode != "P":
                raise ValueError("E5 팔레트 마스크 필요")
            labels = np.asarray(im)
            if not np.isin(labels, [0, 3]).all():
                raise ValueError("E5 D의 마스크가 기존 결과와 다릅니다")
            masks.append(labels == 3)
        if images[-1].shape != shape+(3,) or masks[-1].shape != shape:
            raise ValueError(f"Frame {i} 캔버스 불일치")
    return images, masks


def sky_jump(image, overlap):
    # Hard seam에서 오른쪽 영상을 선택하는 첫 열. 다섯 최종 영상의 같은 좌표를 쓴다.
    x, y, w, h, _ = REGIONS["sky"]
    yy = np.arange(y, y+h)
    rows = overlap[yy]
    right = rows.shape[1]-1-rows[:, ::-1].argmax(1)
    xx = (rows.argmax(1)+right+1)//2
    if not ((xx > x) & (xx < x+w) & rows[np.arange(h), xx]).all():
        raise ValueError("하늘 비교 영역 확인 필요")
    diff = image[yy, xx].astype(float)-image[yy, xx-1]
    return float(np.mean(np.abs(diff @ [0.299, 0.587, 0.114])))


def compose(images, masks, name, band):
    out, valid = images[0], masks[0]
    rows = []
    for i in range(1, 4):
        overlap = valid & masks[i]
        start = perf_counter()
        out, valid, alpha = blend_images(out, images[i], valid, masks[i], band=band)
        elapsed = (perf_counter()-start)*1000
        if not (0 <= alpha.min() <= alpha.max() <= 1):
            raise ValueError("alpha 범위 오류")
        yy = np.flatnonzero(overlap.any(1))
        span = overlap.shape[1]-1-overlap[:, ::-1].argmax(1)[yy]-overlap.argmax(1)[yy]
        mixed = int(np.count_nonzero((alpha>0) & (alpha<1) & overlap))
        rows.append(dict(condition=name, band_px="whole" if band is None else band,
                         added_frame=i, overlap_px=int(overlap.sum()), mixed_px=mixed,
                         overlap_rows=len(yy), min_span=int(span.min()), max_span=int(span.max()),
                         clipped_rows=int((span<band).sum()) if band is not None else 0,
                         discontinuous_rows=int((span+1 != overlap.sum(1)[yy]).sum()),
                         blend_ms=elapsed))
        if i == 3:
            # 겹침 밖은 0, 겹침 안은 1~255로 인코딩한다.
            thumb = np.zeros(overlap.shape, np.uint8)
            thumb[overlap] = 1 + np.rint(alpha[overlap]*254).astype(np.uint8)
            Image.fromarray(thumb).save(FIG/f"alpha_{name}.png")
            del thumb
        del alpha, overlap
    np.rint(out, out=out)
    pixels = out.clip(0, 255, out=out).astype(np.uint8)
    Image.fromarray(pixels).save(FIG/f"panorama_{name}.png", compress_level=3)
    total = sum(r["overlap_px"] for r in rows)
    mixed = sum(r["mixed_px"] for r in rows)
    return rows, dict(condition=name, band_px=rows[0]["band_px"], valid_px=int(valid.sum()),
                      overlap_step_sum=total, mixed_step_sum=mixed, mixed_pct=100*mixed/total,
                      sky_jump=sky_jump(pixels, masks[1] & masks[2]),
                      blend_ms=sum(r["blend_ms"] for r in rows))


def run():
    from .e6_figures import figures
    start = perf_counter()
    FIG.mkdir(parents=True, exist_ok=True)
    images, masks = load_inputs()
    details, summary = [], []
    for name, band in BANDS.items():
        rows, result = compose(images, masks, name, band)
        details.extend(rows)
        summary.append(result)
        print(result, flush=True)
    write_csv(STATS/"E6.csv", details)
    write_csv(STATS/"E6_summary.csv", summary)
    figures(FIG, images, REGIONS, summary)
    print(f"E6 | 5 panoramas | {perf_counter()-start:.3f} s")
