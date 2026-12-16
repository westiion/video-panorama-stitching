"""E2의 집계 그래프 및 조건별 대응점 표본."""
import math

import numpy as np
from PIL import Image, ImageDraw
from .e1a_figures import font, INK, MUTED, GOOD, BAD

COLORS = ("#225ca3", "#008674", "#cc5923")


def chart(path, title, note, labels, series, mode):
    image = Image.new("RGB", (1440, 800), "white")
    d = ImageDraw.Draw(image)
    d.text((65, 40), title, INK, font(40, True))
    d.text((67, 105), note, MUTED, font(23))
    for i, name in enumerate(series):
        x = 70 + 235*i
        d.rectangle((x, 163, x+19, 182), COLORS[i])
        d.text((x+31, 158), name, INK, font(23, True))
    peak = max([1]+[v for vs in series.values() for v in vs if v and math.isfinite(v)])
    if mode == "log":
        top = max(3, math.ceil(math.log10(peak)))
        ticks = [10**i for i in range(top+1)]
        def height(v):
            return 450*math.log10(v)/top
    else:
        step = 20 if mode == "percent" else max(1, math.ceil(peak/500)*100)
        ticks = [step*i for i in range(6)]
        def height(v):
            return 450*v/ticks[-1]
    for tick in ticks:
        y = 700-height(tick)
        d.line((130, y, 1390, y), "#dce5ed", 2)
        label = f"1e{int(math.log10(tick))}" if tick >= 100000 else f"{tick:,}"
        d.text((115, y), label, MUTED, font(19), anchor="rm")
    if mode == "log":
        y = 700-height(500)
        d.line((130, y, 1390, y), "#9a465c", 2)
        d.text((115, y+6), "500", "#9a465c", font(17, True), anchor="rm")
    for i, label in enumerate(labels):
        center = 288 + 315*i
        d.text((center, 748), label, INK, font(27, True), anchor="mm")
        for j, values in enumerate(series.values()):
            x = center + (j-(len(series)-1)/2)*98
            v = values[i]
            if v is None or not math.isfinite(v):
                d.text((x, 670), "N/A" if v is None else "inf", INK, font(20), anchor="mm")
                continue
            y = 700-height(v)
            if mode == "log":
                d.line((x, 700, x, y), COLORS[j], 5)
                d.ellipse((x-8, y-8, x+8, y+8), COLORS[j])
            elif v:
                d.rectangle((x-39, y, x+39, 700), COLORS[j])
            value = f"{v:.2f}%" if mode == "percent" else f"{v:,}"
            offset = 42 if mode == "log" and abs(y-(700-height(500))+26) < 14 else 26
            d.text((x, y-offset), value, INK, font(19, True), anchor="mm")
    image.save(path)


def charts(folder, rows, summary):
    labels = [r["ratio"] for r in summary]
    chart(folder/"counts.png", "Matches and inliers", "Set 1   /   Totals across three adjacent pairs",
          labels, {"Matches": [r["matches_all"] for r in summary],
                   "Inliers": [r["inliers"] for r in summary]}, "count")
    for key, title, note, mode in [
        ("inlier_ratio", "Inlier ratio (%)", "Refitted H   /   Forward error < 3 px", "percent"),
        ("needed_99", "Theoretical RANSAC iterations", "99% target   /   Log scale   /   Red line: 500 actual trials", "log")
    ]:
        data = {}
        for pair in ("0-1", "1-2", "2-3"):
            values = [r[key] for r in rows if r["pair"] == pair]
            data["Frame " + pair] = [100*v if mode == "percent" and v is not None else v for v in values]
        chart(folder/f"{key}.png", title, note, labels, data, mode)


def comparison(path, pair, images, plots):
    canvas = Image.new("RGB", (1640, 2170), "#101c2b")
    d = ImageDraw.Draw(canvas)
    d.text((24, 18), f"Set 1    /    Frame {pair}    /    Ratio test", "white", font(34, True))
    d.text((24, 66), "Counts use all matches. Lines show a uniform sample of up to 40 matches per condition.",
           "#c3d1e0", font(22))
    for row, (label, src, dst, mask) in enumerate(plots):
        y = 157 + 510*row
        for x, gray in zip((20, 824), images):
            canvas.paste(Image.fromarray(gray).resize((796, 448), Image.Resampling.LANCZOS), (x, y))
        d.text((24, y-43), f"{label}      {len(src):,} matches", "white", font(27, True))
        if mask is None:
            d.text((730, y-43), "No valid model", BAD, font(25))
            continue
        d.text((925, y-43), f"{mask.sum():,} inliers", GOOD, font(25, True))
        d.text((1260, y-43), f"{(~mask).sum():,} outliers", BAD, font(25, True))
        ids = np.random.default_rng(0).choice(len(src), min(40, len(src)), replace=False)
        for idx in sorted(ids, key=lambda k: mask[k]):
            ends = []
            for x, point in zip((20, 824), (src[idx], dst[idx])):
                u, v = (point + .5)*[796/1280, 448/720] - .5
                ends.append((round(x+u), round(y+v)))
            color = GOOD if mask[idx] else BAD
            d.line(ends, "#102132", 4)
            d.line(ends, color, 2)
            for u, v in ends:
                d.ellipse((u-4, v-4, u+4, v+4), color, "#102132")
    canvas.save(path, quality=94)
