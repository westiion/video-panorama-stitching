"""Paired E1b score charts and raw-ID evidence."""
import math

from PIL import Image, ImageDraw

from .e1a_figures import font, INK, MUTED, GOOD, BAD
from .e1b_figures import DARK, LIGHT, GOLD, point, condition


def charts(folder, summary):
    for kind in ("scale", "rotation"):
        rows = [r for r in summary if r["kind"] == kind]
        for field in ("correct", "precision"):
            percent = field == "precision"
            canvas = Image.new("RGB", (1260, 675), "white")
            d = ImageDraw.Draw(canvas)
            title = "Precision" if percent else "Correct matches"
            d.text((48, 35), title+"   /   "+kind.capitalize(), INK, font(35, True))
            d.text((50, 94), "E1b   /   Set 1,  four frames   /   Full valid feature sets", MUTED, font(22))
            colors = ("#526781", "#007e73")
            for x, name, color in zip((735, 934), ("Baseline", "Scale-adaptive"), colors):
                d.rectangle((x, 48, x+21, 69), color)
                d.text((x+33, 45), name, INK, font(23, True))
            peak = max(r[v+"_"+field] or 0 for r in rows for v in ("base","adaptive"))
            top = 100 if percent else max(500, math.ceil(peak/500)*500)
            for i in range(6):
                y = 563-75*i
                d.line((113, y, 1212, y), "#dbe2eb", 2)
                d.text((96, y), str(top*i//5)+("%" if percent else ""), MUTED, font(21), anchor="rm")
            for i, r in enumerate(rows):
                x = 300+365*i
                d.text((x, 610), condition(r), INK, font(23, True), anchor="mm")
                for j, mode in enumerate(("base", "adaptive")):
                    v = r[mode+"_"+field]
                    label = "N/A" if v is None else (f"{v:.2%}" if percent else f"{v:,}")
                    cx = x-72+j*144
                    y = 563-round((v or 0)*(100 if percent else 1)*375/top)
                    if v:
                        d.rectangle((cx-60, y, cx+60, 563), colors[j])
                    d.text((cx, y-24), label, INK, font(25, True), anchor="mm")
            canvas.save(folder/f"{kind}_{field}.png")


def examples(folder, a, b, info, rows):
    # One representative per direction for each frame/condition, selected by
    # median wrong-match distance. No example is drawn if no such flip exists.
    cases = []
    for before, after in (("wrong", "correct"), ("correct", "wrong")):
        candidates = [r for r in rows if r["base_state"] == before and r["adaptive_state"] == after]
        if candidates:
            field = "base_error_px" if before == "wrong" else "adaptive_error_px"
            candidates.sort(key=lambda r:r[field])
            cases.append(candidates[len(candidates)//2])
    if not cases:
        return
    img = Image.new("RGB", (1420, 152+350*len(cases)), DARK)
    d = ImageDraw.Draw(img)
    d.text((28, 22), f"Frame {info['frame']}    /    {condition(info)}", "white", font(32, True))
    d.text((29, 75), "Same raw source point    /    Expected location from T    /    Match errors in target pixels",
           LIGHT, font(21))
    for j, r in enumerate(cases):
        y = 122+j*350
        d.text((30, y), f"Raw ID {r['raw_id']}     |     Octave {r['octave']}     |     Level {r['level']}",
               LIGHT, font(19, True))
        for k, (data, title, u, v, color) in enumerate([
            (a, "Original", r["x"], r["y"], "white"),
            (b, "Expected", r["tx"], r["ty"], GOLD),
            (b, "Baseline", r["base_u"], r["base_v"], GOOD if r["base_state"]=="correct" else BAD),
            (b, "Scale-adaptive", r["adaptive_u"], r["adaptive_v"],
             GOOD if r["adaptive_state"]=="correct" else BAD)]):
            x = 28+k*347
            error = r["base_error_px"] if k == 2 else r["adaptive_error_px"]
            caption = title if k < 2 else f"{title}   {error:.2f} px"
            d.text((x, y+40), caption, color, font(21, True))
            w = round(100*data.shape[1]/1280)
            h = round(.68*w)
            cx, cy = round(u), round(v)
            tile = Image.fromarray(data).crop((cx-w, cy-h, cx+w+1, cy+h+1))
            img.paste(tile.resize((319, 217), Image.Resampling.LANCZOS), (x, y+76))
            point(d, x+159, y+184, color, 10)
            d.text((x, y+303), f"({u:.1f}, {v:.1f})", LIGHT, font(18))
    img.save(folder/f"{info['kind']}_{info['value']:g}_f{info['frame']}.jpg",
             quality=94, subsampling=0)
