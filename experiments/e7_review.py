"""저장한 E7 결과로 인접 쌍 분포와 공통 배율 파노라마 비교 그림을 만든다."""
import csv
import json
import math
import numpy as np
from pipeline.chaining import chain_homographies, compute_canvas_bounds
from PIL import Image, ImageDraw
from .e1a_figures import font, INK, MUTED
from .e7_frames import ROOT, FIG, LAST, REF, INTERVALS


def load(name):
    with (ROOT/"results/statistics"/name).open(encoding="utf-8-sig") as stream:
        return list(csv.DictReader(stream))


def pairs(rows):
    peak = max((int(r["inliers"]) for r in rows if r["inliers"]), default=0)
    top = max(500, 500*math.ceil(peak/500))
    canvas = Image.new("RGB", (1510,1190), "white")
    d = ImageDraw.Draw(canvas)
    d.text((50,30),"E7   /   Inliers for each adjacent pair",INK,font(38,True))
    d.text((52,95),"Original frame range    /    Bar width = actual gap    /    Gold = shorter final gap    /    Vertical line = frame 240",
           MUTED,font(21))
    def x(i):
        return 175+1278*i/LAST
    for j,n in enumerate(INTERVALS):
        base = 351+j*242
        d.text((28,base-130),f"{n} f",INK,font(26,True))
        for tick in (0,top//2,top):
            y = base-176*tick/top
            d.line((175,y,1453,y),"#d8e2eb",2)
            d.text((159,y),f"{tick:,}",MUTED,font(19),anchor="rm")
        for r in rows:
            if int(r["interval"]) != n:
                continue
            left,right = x(int(r["src_a"])), x(int(r["src_b"]))
            if not r["inliers"]:
                d.text(((left+right)/2,base-15),"x","#b52d32",font(20,True),anchor="mm")
                continue
            height = int(r["inliers"])*176/top
            color = "#d98a1a" if int(r["actual_gap"]) < n else "#197575"
            d.rectangle((left+1,base-height,right-1,base),color)
        d.line((x(REF),base-189,x(REF),base+4),INK,2)
        for t in (0,60,120,180,240,300,360,420,LAST):
            d.text((x(t),base+24),str(t),MUTED,font(18),anchor="mm")
    canvas.save(FIG/"pairs.png")


def panoramas(summary):
    good = [r for r in summary if r["panorama_success"]=="True"]
    if not good:
        return
    scale = min(1440/max(int(r["width"]) for r in good),
                650/max(int(r["height"]) for r in good),1)
    sizes = [(round(int(r["width"])*scale),round(int(r["height"])*scale)) for r in good]
    canvas = Image.new("RGB",(1500,115+sum(h+90 for _,h in sizes)),"#102136")
    d = ImageDraw.Draw(canvas)
    d.text((32,32),f"Set 1    /    Reference 240    /    Same scale ({scale:.1%})","white",font(32,True))
    y = 103
    for r,size in zip(good,sizes):
        n = r["interval"]
        d.text((33,y),f"{n} frames    /    {r['width']} x {r['height']} px", "#b8e7de",font(25,True))
        with Image.open(FIG/f"panorama_{n}.png") as im:
            canvas.paste(im.resize(size,Image.Resampling.LANCZOS),(30,y+45))
        y += size[1]+90
    canvas.save(FIG/"panoramas.jpg",quality=94)


def details(rows, summary):
    # 각 파노라마에서 원본 240의 동일한 영역을 찾아 같은 배율로 표시한다.
    good = [r for r in summary if str(r["panorama_success"])=="True"]
    if not good:
        return
    regions = [(385,70,"Buildings"),(760,230,"Lamp"),(740,370,"Laptop"),(1040,405,"Rail")]
    canvas = Image.new("RGB",(1450,125+len(good)*273),"#102136")
    d = ImageDraw.Draw(canvas)
    d.text((30,20),"Frame 240 coordinates    /    Panorama details at 1.5x","white",font(31,True))
    for k,(_,_,label) in enumerate(regions):
        d.text((149+325*k,82),label,"#a2ddd4",font(22,True))
    for j,r in enumerate(good):
        n = r["interval"]
        H = [np.array(json.loads(p["H"])) for p in rows if p["interval"]==n]
        G = chain_homographies(H,int(r["ref_index"]))
        shape,T = compute_canvas_bounds([(720,1280)]*len(G),G)
        dx,dy = np.rint(T[:2,2]).astype(int)
        y = 120+j*273
        d.text((25,y+110),f"{n} f","white",font(26,True))
        with Image.open(FIG/f"panorama_{n}.png") as im:
            if im.size!=shape[::-1]:
                raise ValueError("Canvas mismatch")
            for k,(left,top,_) in enumerate(regions):
                a,b = left+dx,top+dy
                crop = im.crop((a,b,a+210,b+170))
                canvas.paste(crop.resize((315,255),Image.Resampling.NEAREST),(147+325*k,y))
    canvas.save(FIG/"details.png")


def review():
    rows, summary = load("E7.csv"), load("E7_summary.csv")
    pairs(rows)
    panoramas(summary)
    details(rows, summary)


if __name__ == "__main__":
    review()
