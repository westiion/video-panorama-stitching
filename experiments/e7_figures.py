"""E7 결과 그림. 검증점은 실제 수동 입력이 완료된 뒤에만 표시한다."""
import math
import numpy as np
from PIL import Image, ImageDraw
from .e1a_figures import font, INK, MUTED


def figures(folder, summary, checks, positions, reference):
    for key, title, digits in (("inliers_mean","Mean inliers per valid pair",2),
                               ("cp_mean_px","Frame 463 to 240   /   Mean error (px)",3),
                               ("total_s","Pipeline time (s)   /   Including image I/O",2)):
        canvas = Image.new("RGB",(1250,560),"white")
        d = ImageDraw.Draw(canvas)
        d.text((42,36),title,INK,font(38,True))
        d.text((44,105),"Set 1   /   Frame interval   /   * Incomplete pipeline",MUTED,font(23))
        peak = max((r[key] for r in summary if r[key] is not None and math.isfinite(r[key])),
                   default=0) or 1
        for j,r in enumerate(summary):
            y = 200+90*j
            d.text((43,y),f"{r['interval']} frames",INK,font(22,True),anchor="lm")
            value = r[key]
            label = "N/A"
            if value is not None and math.isfinite(value):
                label = f"{value:,.{digits}f}"
                if value:
                    d.rectangle((220,y-20,220+750*value/peak,y+20),"#167e79")
            elif value is not None:
                label = "inf"
            if not r["panorama_success"]:
                label += " *"
            d.text((1010,y),label,INK,font(22,True),anchor="lm")
        canvas.save(folder/f"{key}.png")

    with Image.open(reference) as image:
        base = image.convert("RGB")
    canvas = Image.new("RGB",(1320,1670),"#102136")
    d = ImageDraw.Draw(canvas)
    d.text((35,28),"Frame 240   /   Manual targets and chained projections from 463","white",font(31,True))
    d.text((36,87),"Mint circle = manual     /     Gold cross = projected     /     Original pixel errors",
           "#c2d2e5",font(22))
    for j,(r,projected) in enumerate(zip(summary,positions)):
        y = 160+375*j
        d.text((36,y),f"Interval {r['interval']}    /    {r['tail_links']} links","white",font(24,True))
        for k,(x,v) in enumerate(checks[:,:2]):
            a = 36+251*k
            cx,cy = round(x),round(v)
            tile = base.crop((cx-60,cy-60,cx+60,cy+60)).resize((240,240),Image.Resampling.NEAREST)
            canvas.paste(tile,(a,y+45))
            u,b = a+120.5+2*(x-cx),y+165.5+2*(v-cy)
            d.ellipse((u-10,b-10,u+10,b+10),outline="#42ffd9",width=3)
            label = "N/A"
            if projected is not None and np.isfinite(projected[k]).all():
                delta = projected[k]-[x,v]
                label = f"{np.linalg.norm(delta):.2f} px"
                p,q = (u,b)+2*delta
                if a+9<=p<a+231 and y+54<=q<y+276:
                    d.line((p-8,q,p+8,q),"#ffbc28",3)
                    d.line((p,q-8,p,q+8),"#ffbc28",3)
                else:
                    label += " (out)"
            d.text((a,y+298),f"CP{k+1}   {label}","white",font(18,True))
    canvas.save(folder/"checkpoints.png")
