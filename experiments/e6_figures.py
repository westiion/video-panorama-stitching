"""E6 결과 표시는 모든 조건에 동일한 범위와 배율을 쓴다."""
import numpy as np
from PIL import Image, ImageDraw
from .e1a_figures import font, INK, MUTED

LABELS = ["A   0 px", "B   10 px", "C   50 px", "D   200 px", "E   Whole"]
BG = "#102136"


def comparisons(folder, images, regions):
    # 256 px at 2x requires two columns. Each row shares the same scale.
    for file, title, names in [
        ("seam","Sky and lamp", ("sky","lamp")),
        ("ghost","Rail support and branches", ("rail","branches"))
    ]:
        height = max(regions[k][3] for k in names)
        pitch = height*2+16
        sheet = Image.new("RGB",(1240,180+7*pitch),BG)
        d = ImageDraw.Draw(sheet)
        d.text((30,22), title, "white",font(36,True))
        d.text((30,78),"First two rows: E5 inputs    /    A to E: final panoramas    /    2x pixel display",
               "#bdd4eb",font(22))
        for j, key in enumerate(names):
            x,y,w,h,i = regions[key]
            left = 164+j*540
            d.text((left,128),f"{key.title()}    x {x}-{x+w-1}    y {y}-{y+h-1}","white",font(21,True))
            for k in range(7):
                top = 169+k*pitch
                if k<2:
                    tile = Image.fromarray(images[i+k][y:y+h,x:x+w])
                    label = f"Frame {i+k}"
                else:
                    label = LABELS[k-2]
                    with Image.open(folder/f"panorama_{label[0]}.png") as im:
                        tile = im.crop((x,y,x+w,y+h))
                if j==0:
                    d.text((20,top+height),label,"white",font(22,True),anchor="lm")
                sheet.paste(tile.resize((w*2,h*2),Image.Resampling.NEAREST),
                            (left,top+height-h))
        sheet.save(folder/f"{file}.png")


def alpha_maps(folder):
    canvas = Image.new("RGB",(1510,1310),BG)
    d = ImageDraw.Draw(canvas)
    d.text((36,26),"Alpha   /   Adding Frame 3", "white", font(36,True))
    d.text((36,82),"Blue = 0 (Frame 3)    /    Gold = 1 (previous composite)    /    Dark = outside overlap",
           "#cde1ed",font(23))
    palette = np.vstack(([16,33,54],np.linspace([40,130,234],[255,199,63],255))).astype(np.uint8)
    for j,label in enumerate(LABELS):
        y = 139+j*232
        d.text((30,y+106),label,"white",font(24,True),anchor="lm")
        with Image.open(folder/f"alpha_{label[0]}.png") as im:
            tile=im.crop((1900,536,3540,1699)).resize((304,216),Image.Resampling.NEAREST)
            zoom=im.crop((2480,1170,2960,1278)).resize((960,216),Image.Resampling.NEAREST)
            for a,t in ((182,tile),(514,zoom)):
                canvas.paste(Image.fromarray(palette[np.asarray(t)]),(a,y))
    canvas.save(folder/"alpha.png")


def charts(folder, summary):
    canvas = Image.new("RGB",(1440,640),"white")
    d = ImageDraw.Draw(canvas)
    d.text((44,30),"E6   /   Supporting measurements",INK,font(37,True))
    d.text((44,89),"Mixed pixels summed across 3 steps   /   Sky: mean absolute luma step at the fixed seam   /   Time: 3 calls",
           MUTED,font(21))
    for j,(key,title) in enumerate([("mixed_pct","Mixed share (%)"),("sky_jump","Sky step (0-255)"),("blend_ms","Time (ms)")]):
        a = 195+j*412
        d.text((a,160),title,INK,font(25,True))
        peak=max(r[key] for r in summary) or 1
        for i,r in enumerate(summary):
            y=235+i*79
            if not j:
                d.text((40,y),LABELS[i],INK,font(21,True),anchor="lm")
            d.rectangle((a,y-17,a+263,y+17),"#edf2f5")
            if r[key]:
                d.rectangle((a,y-17,a+263*r[key]/peak,y+17),["#2464a0","#008572","#af5826"][j])
            value = f"{r[key]:.3f}" if j==1 else f"{r[key]:.2f}"
            d.text((a+278,y),value,INK,font(21,True),anchor="lm")
    canvas.save(folder/"metrics.png")


def figures(folder, images, regions, summary):
    comparisons(folder, images, regions)
    alpha_maps(folder)
    charts(folder,summary)
