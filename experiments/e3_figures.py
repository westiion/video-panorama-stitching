"""E3. 원본 픽셀 오차 그래프와 동일 배율로 확대한 수동 검증점."""
import json
import math

import numpy as np
from PIL import Image, ImageDraw
from pipeline.homography import project_points
from .e1a_figures import font, INK, MUTED

COLORS = ["#6997bb", "#21558e", "#44b9a8", "#006a60"]
LABELS = ["A   Raw / 4 points", "B   Norm / 4 points", "C   Raw / Refit", "D   Norm / Refit"]


def chart(path, groups, title):
    canvas = Image.new("RGB", (1440, 760), "white")
    d = ImageDraw.Draw(canvas)
    d.text((60, 36), title, INK, font(39, True))
    d.text((62, 99), "Set 1    /    Mean Euclidean error in target pixels    /    Lower is better",
           MUTED, font(23))
    for i, label in enumerate(LABELS):
        x = 80 + 340*i
        d.rectangle((x, 163, x+18, 181), COLORS[i])
        d.text((x+32, 158), label, INK, font(22, True))
    step = max(1, math.ceil(max(max(values) for values in groups.values())/5))
    for i in range(6):
        y = 655-80*i
        d.line((100, y, 1390, y), "#dce5ed", 2)
        d.text((80, y), str(i*step), MUTED, font(20), anchor="rm")
    width = 1290/len(groups)
    for j, (label, values) in enumerate(groups.items()):
        center = 100 + (j+.5)*width
        d.text((center, 705), label, INK, font(26, True), anchor="mm")
        for i, value in enumerate(values):
            spacing = width/4.6
            x = center + (i-1.5)*spacing
            y = 655-80*value/step
            d.rectangle((x-.4*spacing, y, x+.4*spacing, 655), COLORS[i])
            d.text((x, y-23), f"{'ABCD'[i]}  {value:.2f}", INK, font(20, True), anchor="mm")
    canvas.save(path)


def points(path, pair, image, checks, group):
    # 각 열의 네 조건에 같은 원본 영역을 표시한다. 영상 밖은 검정으로 남긴다.
    target = Image.fromarray(image)
    estimates = [project_points(np.array(json.loads(r["H"])), checks[:, :2]) for r in group]
    radius = max(32, math.ceil(np.max(np.abs(np.array(estimates)-checks[:, 2:])))+6)
    side = 264
    scale = side/(2*radius+1)
    canvas = Image.new("RGB", (1580, 1420), "#102136")
    d = ImageDraw.Draw(canvas)
    d.text((38, 26), f"Set 1    /    Frame {pair}    /    Target image details", "white", font(35, True))
    d.text((40, 88), "O   Manual target", "#55ffdf", font(23, True))
    d.text((290, 88), "+   Projected point", "#ffd054", font(23, True))
    d.text((578, 88), f"Errors in original pixels    /    {scale:.2f}x zoom    /    Black padding outside frame",
           "#c1d3e3", font(21))
    for j, (u, v) in enumerate(checks[:, 2:].astype(int)):
        x = 175+278*j
        crop = target.crop((u-radius, v-radius, u+radius+1, v+radius+1))
        tile = crop.resize((side, side), Image.Resampling.BICUBIC)
        d.text((x+132, 155), f"CP {j+1}    ({u}, {v})", "white", font(21, True), anchor="mm")
        for i, row in enumerate(group):
            y = 182+i*305
            canvas.paste(tile, (x, y))
            if j == 0:
                d.text((36, y+75), row["condition"], "white", font(40, True))
                d.text((36, y+135), "Norm" if row["normalize"] else "Raw", "#c1d3e3", font(22))
                d.text((36, y+166), "Refit" if row["refit"] else "4 points", "#c1d3e3", font(22))
            a, b = x+132, y+132
            p, q = np.rint([a, b]+scale*(estimates[i][j]-[u, v])).astype(int)
            for color, width in (("#102136", 7), ("#55ffdf", 3)):
                d.ellipse((a-14, b-14, a+14, b+14), outline=color, width=width)
            for color, width in (("#102136", 7), ("#ffd054", 3)):
                d.line((p-9, q, p+9, q), color, width)
                d.line((p, q-9, p, q+9), color, width)
            error = json.loads(row["cp_errors_px"])[j]
            d.text((a, y+281), f"{error:.3f} px", "white", font(20, True), anchor="mm")
    canvas.save(path)


def figures(folder, images, manual, rows, summary):
    folder.mkdir(parents=True, exist_ok=True)
    chart(folder/"overall.png", {"All 15 check points": [r["cp_mean_px"] for r in summary]},
          "E3    /    Overall check point error")
    groups = {}
    for i in range(3):
        pair = f"{i}-{i+1}"
        group = [r for r in rows if r["pair"] == pair]
        groups["Frame "+pair] = [r["cp_mean_px"] for r in group]
        points(folder/f"points_{pair}.png", pair, images[i+1], np.array(manual[pair]), group)
    chart(folder/"pairs.png", groups, "E3    /    Five check points per pair")
