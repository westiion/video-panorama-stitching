"""E5. 워핑 후 저장된 결과만 읽어 비교 그림을 만든다."""
from PIL import Image, ImageDraw
from .e1a_figures import font, INK, MUTED

NAMES = ["A   Forward / Nearest", "B   Forward / Bilinear splat",
         "C   Inverse / Nearest", "D   Inverse / Bilinear"]
COLORS = ["#2464a0", "#559ac7", "#006d62", "#28a794"]


def bars(folder, summary, key, title, note):
    image = Image.new("RGB", (1300, 570), "white")
    d = ImageDraw.Draw(image)
    d.text((45, 33), title, INK, font(40, True))
    d.text((46, 96), note, MUTED, font(23))
    peak = max(r[key] for r in summary) or 1
    for i, row in enumerate(summary):
        y = 202 + 94*i
        d.text((46, y), NAMES[i], INK, font(23, True), anchor="lm")
        value = row[key]
        end = 395+int(656*value/peak)
        d.rectangle((395, y-22, 1051, y+22), "#edf2f6")
        if value:
            d.rectangle((395, y-22, end, y+22), COLORS[i])
        label = {"holes":f"{value:,}", "hole_pct":f"{value:.3f}%",
                 "warp_ms":f"{value:,.1f} ms"}[key]
        d.text((1074, y), label, INK, font(25, True), anchor="lm")
    image.save(folder/(key+".png"))


def sheet(folder, center, kind):
    zoom = kind=="zoom"
    mask = kind=="masks"
    w, h = (800, 480) if zoom else (800, 420)
    canvas = Image.new("RGB", (1680, 2*h+254), "#101c2b")
    d = ImageDraw.Draw(canvas)
    x, y = center
    title = {"zoom":"Detail at 4x", "masks":"Coverage masks", "warps":"Warped images"}[kind]
    d.text((32, 26), "Set 1    /    Frame 3    /    "+title, "white", font(35, True))
    if mask:
        for j, (label, color) in enumerate([("Filled inside","#4fc9b8"), ("Hole","#ff406a"),
                                             ("Filled outside","#ffc130"), ("Background","#101c2b")]):
            a = 34+j*330
            d.rectangle((a, 82, a+20, 102), color, "white")
            d.text((a+32, 78), label, "white", font(23))
    else:
        note = (f"Canvas x = {x-100} ... {x+99}, y = {y-60} ... {y+59}    /    Each pixel displayed as a 4 x 4 block"
                if zoom else "Same canvas and display scale    /    Before blending    /    White box marks the detail view")
        d.text((35, 78), note, "#c1d3e3", font(23))
    for i, name in enumerate(NAMES):
        left, top = 28+(i%2)*824, 167+(i//2)*(h+64)
        d.text((left, top-39), name, "white", font(26, True))
        path = folder/"frames"/("f3_"+name[0]+("_mask" if mask else "")+".png")
        with Image.open(path) as im:
            if zoom:
                tile = im.crop((x-100, y-60, x+100, y+60))
                canvas.paste(tile.resize((w, h), Image.Resampling.NEAREST), (left, top))
            else:
                width, height = im.size
                im.thumbnail((w, h), Image.Resampling.NEAREST if mask else Image.Resampling.BOX)
                u, v = left+(w-im.width)//2, top+(h-im.height)//2
                canvas.paste(im, (u, v))
                if not mask:
                    sx, sy = im.width/width, im.height/height
                    d.rectangle((u+(x-100)*sx, v+(y-60)*sy, u+(x+100)*sx, v+(y+60)*sy),
                                outline="white", width=2)
    canvas.save(folder/(kind+".png"))


def figures(folder, summary, center):
    bars(folder, summary, "holes", "Number of holes", "Sum over four individual warps   /   Before blending")
    bars(folder, summary, "hole_pct", "Hole ratio", "Total holes divided by total expected pixels across four frames")
    bars(folder, summary, "warp_ms", "Warping time", "Sum of four calls   /   No mask analysis, file I/O or blending")
    for kind in ("warps", "masks", "zoom"):
        sheet(folder, center, kind)
