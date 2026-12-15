"""E1a 그래프와 대응점 비교 그림. 선의 표본은 시각화에만 사용한다."""
from functools import lru_cache
import numpy as np
from PIL import Image, ImageDraw, ImageFont

INK, MUTED = "#16293d", "#546679"
COLORS = {"harris": "#1766ad", "sift": "#db6525"}
LABEL = {"harris": "Harris", "sift": "SIFT"}
GOOD, BAD = "#50f3bf", "#ff7092"


@lru_cache(None)
def font(size, bold=False):
    for name in (("arialbd.ttf", "DejaVuSans-Bold.ttf") if bold else ("arial.ttf", "DejaVuSans.ttf")):
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            pass
    return ImageFont.load_default(size=size)


def chart(path, title, subtitle, labels, pairs):
    canvas = Image.new("RGB", (1200, 700), "white")
    d = ImageDraw.Draw(canvas)
    d.text((65, 40), title, INK, font(38, True))
    d.text((68, 101), subtitle, MUTED, font(23))
    for i, m in enumerate(COLORS):
        x = 872 + 151*i
        d.rectangle((x, 53, x+20, 73), COLORS[m])
        d.text((x+32, 50), LABEL[m], INK, font(23, True))
    peak = max(v or 0 for p in pairs for v in p)
    step = max(1, int(np.ceil(peak / 50))*10)
    for tick in range(6):
        y = 595 - 80*tick
        d.line((120, y, 1140, y), "#cbd5e1" if tick == 0 else "#e5ebf0", 2)
        d.text((100, y), str(tick*step), MUTED, font(21), anchor="rm")
    for k, (label, values) in enumerate(zip(labels, pairs)):
        x = 290 + k*340
        d.text((x, 636), label, INK, font(25, True), anchor="mm")
        for offset, value, color in zip((-56, 56), values, COLORS.values()):
            xc = x + offset
            y = 595 - round(80*(value or 0)/step)
            if value:
                d.rectangle((xc-48, y, xc+48, 595), color)
            d.text((xc, y-24), str(value) if value is not None else "N/A",
                   INK, font(25, True), anchor="mm")
    canvas.save(path)


def charts(folder, rows, summary):
    adjacent = {(r["frame_a"], r["detector"]): r["inliers"]
                for r in rows if r["condition"] == "adjacent"}
    scale = {(r["factor"], r["detector"]): r["correct_sum"]
             for r in summary if r["condition"] == "downscale"}
    chart(folder / "inliers.png", "Adjacent frames", "Set 1   /   RANSAC inliers per pair   /   error < 3 px",
          [f"Frame {i} to {i+1}" for i in range(3)],
          [[adjacent[i, m] for m in COLORS] for i in range(3)])
    factors = sorted({f for f, m in scale})
    chart(folder / "correct.png", "Downscaled copies",
          "Set 1   /   correct matches summed over 4 frames   /   error < 2 px in copy",
          [f"{f:g}x" for f in factors], [[scale[f, m] for m in COLORS] for f in factors])


def comparison(path, a, b, plots, i, factor):
    adjacent = factor is None
    title = f"Frame {i} to {i+1}" if adjacent else f"Frame {i}   /   {factor:g}x downscale"
    labels = ("Inliers", "Outliers") if adjacent else ("Correct", "Incorrect")
    canvas = Image.new("RGB", (1660, 1230), "#101c2b")
    d = ImageDraw.Draw(canvas)
    d.text((24, 20), "SET 1     /     " + title, "white", font(35, True))
    d.text((24, 75), "Full counts above each pair. Lines show up to 24 positives and 10 negatives per detector.",
           "#c3d1e0", font(22))
    # The copy fills the right panel; use its actual dimensions to place endpoints.
    panels = [Image.fromarray(gray).resize((800, 450), Image.Resampling.LANCZOS)
              for gray in (a, b)]
    for row, (m, (src, dst, mask)) in enumerate(plots.items()):
        y = 177 + 540*row
        for x, panel in zip((24, 836), panels):
            canvas.paste(panel, (x, y))
        d.text((24, y-49), LABEL[m], "white", font(30, True))
        d.text((205, y-45), f"{len(src)} matches", "#c3d1e0", font(24))
        if mask is None:
            d.text((540, y-45), "No valid model", "white", font(24))
            continue
        rng = np.random.default_rng(0)
        for k, (flag, color, limit) in enumerate(((True, GOOD, 24), (False, BAD, 10))):
            ids = np.flatnonzero(mask == flag)
            d.text((1010+320*k, y-46), f"{labels[k]}   {len(ids)}", color, font(26, True))
            for idx in rng.choice(ids, min(len(ids), limit), replace=False):
                ends = []
                for pt, img, x in ((src[idx], a, 24), (dst[idx], b, 836)):
                    u, v = (pt + .5) * [800/img.shape[1], 450/img.shape[0]] - .5
                    ends.append((round(x+u), round(y+v)))
                d.line(ends, "#132233", 4)
                d.line(ends, color, 2)
                for x, cy in ends:
                    d.ellipse((x-4, cy-4, x+4, cy+4), color, "#132233")
    canvas.save(path, quality=93, subsampling=0)
