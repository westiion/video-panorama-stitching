"""Measured E1b V2 results and before/after comparisons."""
import math
from PIL import Image,ImageDraw
from .e1a_figures import font, INK, MUTED, GOOD, BAD
from .e1b_figures import DARK, LIGHT, GOLD, point, condition

COLORS = {"base":("#69798e","Baseline"), "v1":("#2164ac","V1"), "v2":("#008170","V2")}


def draw_chart(path,title,subtitle,groups,versions,unit):
    canvas = Image.new("RGB",(1430,710),"white")
    d = ImageDraw.Draw(canvas)
    d.text((45,32),title,INK,font(36,True))
    d.text((46,99),subtitle,MUTED,font(22))
    for i,v in enumerate(versions):
        x = 932+160*i
        color,name = COLORS[v]
        d.rectangle((x,42,x+20,62),color)
        d.text((x+31,39),name,INK,font(21,True))
    peak = max(val or 0 for _,values in groups for val in values)
    top = 100 if unit=="%" else max(5,math.ceil(peak/500)*500) if not unit else max(5,math.ceil(peak/5)*5)
    for t in range(6):
        y = 595-t*76
        d.line((115,y,1390,y),"#d9e3ed",2)
        d.text((98,y),f"{top*t//5}"+unit,MUTED,font(20),anchor="rm")
    for i,(label,values) in enumerate(groups):
        x = 330+i*420
        d.text((x,642),label,INK,font(24,True),anchor="mm")
        for j,(v,value) in enumerate(zip(versions,values)):
            cx = x+(j-(len(versions)-1)/2)*120
            y = 595-round(380*(value or 0)/top)
            if value:
                d.rectangle((cx-49,y,cx+49,595),COLORS[v][0])
            txt = "N/A" if value is None else (f"{value:.2f}"+unit if unit else f"{value:,}")
            d.text((cx,y-22),txt,INK,font(21,True),anchor="mm")
    canvas.save(path)


def charts(folder,rows,timing):
    for kind in ("scale","rotation"):
        for field in ("correct","precision"):
            percent = field=="precision"
            groups = []
            for r in rows:
                if r["kind"]==kind:
                    values = [r[v+"_"+field] for v in COLORS]
                    if percent:
                        values = [100*p if p is not None else None for p in values]
                    groups.append((condition(r),values))
            draw_chart(folder/f"{kind}_{field}.png",
                       kind.title()+"   /   "+("Precision" if percent else "Correct matches"),
                       "E1b    /    Set 1    /    Four frames per condition    /    Target error < 2 px",
                       groups,list(COLORS),"%" if percent else "")
    groups = []
    for prefix,label in [("original","Originals (4)"),("scale","Downscaled (12)"),("rotation","Rotated (12)")]:
        groups.append((label,[sum(t[v+"_ms"] for t in timing if t["image"].startswith(prefix))/1000
                              for v in ("v1","v2")]))
    draw_chart(folder/"timing.png","Descriptor time","Sum of per-image medians    /    1 warm-up + 3 timed calls per version",
               groups,["v1","v2"],"s")


def examples(folder,a,b,info,rows):
    cases = []
    frame = info["frame"]
    focus = {1.5:93,15:2432}.get(info["value"]) if frame==0 else None
    if focus is not None:
        cases.append(rows[focus])
    for before,after in [("wrong","correct"),("correct","wrong"),("rejected","correct"),("correct","rejected")]:
        if frame and "rejected" in (before,after):
            continue
        subset = [r for r in rows if r["v1_state"]==before and r["v2_state"]==after]
        if subset and not any(r["v1_state"]==before and r["v2_state"]==after for r in cases):
            cases.append(subset[len(subset)//2])
    if not cases:
        return
    img = Image.new("RGB",(1420,110+325*len(cases)),DARK)
    d = ImageDraw.Draw(img)
    d.text((25,24),f"Frame {frame}    /    "+condition(info)+"    /    V1 to V2","white",font(31,True))
    for n,r in enumerate(cases):
        y = 90+n*325
        d.text((28,y),f"Raw ID {r['raw_id']}   /   Level {r['level']}     +     {r['v1_state']} to {r['v2_state']}",LIGHT,font(19,True))
        for k,p in enumerate(["original","expected","v1","v2"]):
            x = 28+k*347
            data = a if k==0 else b
            if k<2:
                u,v = (r["x"],r["y"]) if k==0 else (r["tx"],r["ty"])
                color = "white" if k==0 else GOLD
                caption = p.title()
            else:
                u,v = r[p+"_u"],r[p+"_v"]
                color = GOOD if r[p+"_state"]=="correct" else BAD
                caption = p.upper()+"   "+(f"{r[p+'_error_px']:.2f} px" if u is not None else r[p+"_state"])
            d.text((x,y+34),caption,color,font(20,True))
            if u is None or not (0<=u<data.shape[1] and 0<=v<data.shape[0]):
                note = "No match" if u is None else "Cropped out"
                d.text((x+159,y+168),note,LIGHT,font(22),anchor="mm")
                continue
            cx,cy = round(u),round(v)
            w = round(100*data.shape[1]/1280)
            h = round(.68*w)
            patch = Image.fromarray(data).crop((cx-w,cy-h,cx+w+1,cy+h+1))
            img.paste(patch.resize((319,217),Image.Resampling.LANCZOS),(x,y+68))
            point(d,x+159,y+176,color,10)
    img.save(folder/f"{info['kind']}_{info['value']:g}_f{frame}.jpg",quality=94,subsampling=0)
