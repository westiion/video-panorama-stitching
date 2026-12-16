"""E8 비교 그림. 무한 투영은 수치 축에서 제외한다."""
import json
import numpy as np
from PIL import Image, ImageDraw
from .e1a_figures import font, INK, MUTED

BLUE, RED = "#006993", "#b54325"
COLORS = [RED, BLUE]


def panel(title, note, height):
    im = Image.new("RGB", (1280, height), "white")
    d = ImageDraw.Draw(im)
    d.text((45, 26), title, INK, font(34, True))
    d.text((45, 76), note, MUTED, font(20))
    return im, d


def charts(folder, rows, summary):
    groups = [[r for r in rows if r["condition"] == s["condition"]] for s in summary]
    labels = [f'{s["condition"]}   Frame {s["reference"]}' +
              ("" if s["success"] else "   /   failed") for s in summary]
    for ends in (True, False):
        frames = [0, -1] if ends else range(len(groups[0]))
        im, d = panel("Area stretch   /   " + ("End frames" if ends else "All frames"),
                      "Projected area / original area    •    Linear bars    •    Unbounded projections have no bar",
                      190 + 68 * len(frames))
        peak = max(r["stretch"] or 0 for group in groups for r in (group[i] for i in frames))
        d.text((45, 127), "Source", INK, font(21, True))
        for j, group in enumerate(groups):
            x = 180 + 540*j
            d.text((x, 127), labels[j], COLORS[j], font(21, True))
            for k, i in enumerate(frames):
                y = 184 + 68*k
                if not j:
                    d.text((45, y), str(group[i]["frame"]), INK, font(23, True), anchor="lm")
                v = group[i]["stretch"]
                if v is None:
                    d.text((x, y), group[i]["status"], RED, font(21, True), anchor="lm")
                    continue
                end = x + 365*v/peak
                d.rectangle((x, y-10, end, y+10), COLORS[j])
                d.text((end+12, y), f"{v:.3f}x", INK, font(21), anchor="lm")
        im.save(folder / ("ends.png" if ends else "stretch.png"))

    im, d = panel("Canvas requirements", "Full sequence    /    Pixel budget shown for finite projections", 440)
    for j, s in enumerate(summary):
        y = 135 + 155*j
        d.text((45, y), labels[j], COLORS[j], font(24, True))
        if s["pixels"] is None:
            d.text((365, y), "No finite canvas", RED, font(24, True))
        else:
            d.text((365, y), f'{s["width"]:,} x {s["height"]:,} px      {s["pixels"]:,} / {s["limit"]:,} px      {s["limit_ratio"]:.2%}', INK, font(24))
            d.rectangle((365, y+40, 1195, y+59), "#e4ecf1")
            d.rectangle((365, y+40, 365+830*min(1,s["limit_ratio"]), y+59), COLORS[j])
        if not s["success"]:
            d.text((365, y+66), s["status"], RED, font(20))
    im.save(folder / "canvas.png")

    im, d = panel("Projected frame outlines", "Source frame IDs    /    Independent scales    /    Only bounded frames are drawn", 1050)
    palette = ["#394483","#276fa5","#008c9f","#00845f","#689022","#bd8500","#da5516","#af2755","#863a99"]
    for j, group in enumerate(groups):
        y = 127 + 460*j
        bad = [str(r["frame"]) for r in group if r["stretch"] is None]
        d.text((45, y), labels[j], COLORS[j], font(23, True))
        if bad:
            d.text((400, y), "Excluded   /   " + ", ".join(bad), RED, font(21))
        shapes = [(i, np.array(json.loads(r["corners"]))) for i,r in enumerate(group) if r["stretch"] is not None]
        all_q = np.vstack([q for _,q in shapes])
        size = np.ptp(all_q, axis=0)
        factor = min(1150/size[0], 325/size[1])
        center = all_q.min(0) + size/2
        for i, q in shapes:
            color = palette[i]
            pts = [tuple(p) for p in (q-center)*factor + [640, y+212]]
            d.line(pts+[pts[0]], color, width=3)
            d.text((75+i*130, y+390), str(group[i]["frame"]), color, font(22, True))
    im.save(folder / "outlines.png")
