"""Figures for E1b, drawn only from measured data and input pairs."""
import numpy as np
from PIL import Image, ImageDraw
from .e1a_figures import font, INK, MUTED, GOOD, BAD

DARK, LIGHT, GOLD = "#101c2b", "#cad9e8", "#ffcb61"
FILTER = Image.Resampling.LANCZOS


def condition(row):
    return f"{row['value']:g}x downscale" if row["kind"] == "scale" else f"{row['value']} deg rotation"


def plot_scores(folder, rows):
    for kind in ("scale", "rotation"):
        group = [r for r in rows if r["kind"] == kind]
        img = Image.new("RGB", (1300, 655), "white")
        d = ImageDraw.Draw(img)
        title = "Downscaled copies" if kind == "scale" else "Rotated copies"
        d.text((48, 30), title, INK, font(38, True))
        d.text((48, 91), "E1b   /   Baseline SIFT     +     Set 1, four frames     +     Target error < 2 px",
               MUTED, font(21))
        for side, (label, color) in enumerate([("Correct matches", "#16689d"),
                                                ("Precision", "#007d72")]):
            x = 112 + 640*side
            d.text((x-57, 164), label, INK, font(26, True))
            top = 100 if side else max(400, int(np.ceil(max(r["correct"] for r in group)/400))*400)
            for t in range(5):
                y = 540 - t*74
                d.line((x, y, x+490, y), "#d7e0eb", 2)
                d.text((x-10, y), f"{t*top//4}" + ("%" if side else ""), MUTED, font(17), anchor="rm")
            for j, r in enumerate(group):
                cx = x + 82 + j*163
                v = r["precision"] if side else r["correct"]
                value = (v or 0)*(100 if side else 1)
                text = "N/A" if v is None else (f"{value:.2f}%" if side else f"{v:,}")
                y = 540 - round(296*value/top)
                if value:
                    d.rectangle((cx-46, y, cx+46, 540), color)
                d.text((cx, y-20), text, INK, font(22, True), anchor="mm")
                d.text((cx, 579), f"{r['value']:g}" + ("x" if kind == "scale" else " deg"),
                       INK, font(22, True), anchor="mm")
        img.save(folder / f"{kind}_scores.png")


def point(d, x, y, color, radius=5):
    d.ellipse((x-radius, y-radius, x+radius, y+radius), outline=DARK, width=4)
    d.ellipse((x-radius+1, y-radius+1, x+radius-1, y+radius-1), outline=color, width=2)


def plot_matches(path, a, b, row, records):
    img = Image.new("RGB", (1656, 615), DARK)
    d = ImageDraw.Draw(img)
    d.text((22, 20), f"Frame {row['frame']}    /    {condition(row)}", "white", font(33, True))
    d.text((24, 76), "Original and copy shown at equal width. Up to 20 correct and 10 wrong links sampled.",
           LIGHT, font(21))
    for x, data in [(20, a), (836, b)]:
        img.paste(Image.fromarray(data).resize((800, 450), FILTER), (x, 137))
    rng = np.random.default_rng(0)
    for n, (state, color, limit) in enumerate([("correct", GOOD, 20), ("wrong", BAD, 10)]):
        subset = [r for r in records if r["state"] == state]
        d.text((1070+295*n, 29), f"{state.title()}   {len(subset)}", color, font(26, True))
        for idx in rng.choice(len(subset), min(len(subset), limit), replace=False):
            r = subset[idx]
            ends = []
            for x, data, u, v in [(20, a, r["x"], r["y"]), (836, b, r["u"], r["v"])]:
                ends.append((x+int((u+.5)*800/data.shape[1]), 137+int((v+.5)*450/data.shape[0])))
            d.line(ends, DARK, 4)
            d.line(ends, color, 2)
            for u, v in ends:
                point(d, u, v, color)
    img.save(path, quality=93, subsampling=0)


def plot_failures(path, a, b, row, records):
    # For each group take the median spatial error, avoiding cherry-picked extremes.
    wrong = [r for r in records if r["state"] == "wrong"]
    groups = [("Candidate within 2 px", [r for r in wrong if r["visible"] and r["nearest_px"] < 2]),
              ("No candidate within 2 px", [r for r in wrong if r["visible"] and r["nearest_px"] >= 2]),
              ("Outside image", [r for r in wrong if not r["visible"]])]
    groups = [(label, sorted(rs, key=lambda r:r["error_px"])[len(rs)//2])
              for label, rs in groups if rs]
    img = Image.new("RGB", (1280, 150+254*len(groups)), DARK)
    d = ImageDraw.Draw(img)
    d.text((27, 20), f"Frame 0    /    {condition(row)}    /    Incorrect matches", "white", font(31, True))
    for x, label, color in [(24, "Original", "white"), (316, "Expected", GOLD), (608, "Matched", BAD)]:
        d.text((x, 88), label, color, font(23, True))
    for n, (label, r) in enumerate(groups):
        y = 131 + n*254
        for x, im, u, v, color in [(24, a, r["x"], r["y"], "white"),
                                    (316, b, r["tx"], r["ty"], GOLD),
                                    (608, b, r["u"], r["v"], BAD)]:
            if x == 316 and not r["visible"]:
                d.text((x+134, y+104), "Cropped out", GOLD, font(22), anchor="mm")
                continue
            s = im.shape[1] / 1280
            w, h = round(100*s), round(76*s)
            u, v = round(u), round(v)
            tile = Image.fromarray(im).crop((u-w, v-h, u+w+1, v+h+1))
            img.paste(tile.resize((269, 205), FILTER), (x, y))
            point(d, x+134, y+102, color, 10)
            d.text((x, y+210), f"({u}, {v})", LIGHT, font(17))
        d.text((900, y+5), label, GOLD, font(23, True))
        for k, text in enumerate([f"Source ID    {r['i']}", f"Error    {r['error_px']:.1f} px",
                                  f"Octave / level gap    {r['delta_octave']} / {r['delta_level']}",
                                  f"Angle residual    {r['residual_deg']:.0f} deg"]):
            d.text((900, y+51+36*k), text, LIGHT, font(20))
    if not groups:
        d.text((905, 88), "No errors", GOOD, font(22))
    img.save(path, quality=94, subsampling=0)
