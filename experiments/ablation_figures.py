"""Measured four-way comparisons, signed removal effects and same-point evidence."""
import math
from PIL import Image, ImageDraw
from .e1a_figures import font, INK, MUTED, GOOD, BAD
from .e1b_figures import DARK, LIGHT, GOLD, point, condition

VERSIONS = {"base": ("Baseline","#8997a8"), "v1": ("Scale only (V1)","#2569af"),
            "tri": ("Trilinear only","#c35c26"), "final": ("Final (V2)","#007862")}


def chart(rows, metric):
    percent = metric=="precision"
    title = "Downscale" if rows[0]["kind"]=="scale" else "Rotation"
    title += "   /   "+("Precision" if percent else "Correct matches")
    im = Image.new("RGB",(1610,760),"white")
    d = ImageDraw.Draw(im)
    d.text((55,32),title,INK,font(37,True))
    for i,(label,color) in enumerate(VERSIONS.values()):
        x = 60+370*i
        d.rectangle((x,110,x+22,132),color)
        d.text((x+35,105),label,INK,font(24,True))
    high = max(r[v+"_"+metric] or 0 for r in rows for v in VERSIONS)
    top = 100 if percent else max(500,math.ceil(high/500)*500)
    for i in range(6):
        y = 635-82*i
        d.line((110,y,1570,y),"#d4dee7",2)
        d.text((96,y),str(top*i//5)+("%" if percent else ""),MUTED,font(22),anchor="rm")
    for i,r in enumerate(rows):
        x = 355+i*485
        d.text((x,696),condition(r),INK,font(26,True),anchor="mm")
        for j,(v,(_,color)) in enumerate(VERSIONS.items()):
            val = r[v+"_"+metric]
            label = "N/A" if val is None else (f"{val:.2%}" if percent else f"{val:,}")
            y = 635-round(410*(val or 0)*(100 if percent else 1)/top)
            cx = x+(j-1.5)*110
            if val:
                d.rectangle((cx-44,y,cx+44,635),color)
            d.text((cx,y-23),label,INK,font(21,True),anchor="mm")
    return im


def removal(effects):
    im = Image.new("RGB",(1700,900),"white")
    d = ImageDraw.Draw(im)
    d.text((40,26),"Change on removal   /   Final minus reduced model",INK,font(36,True))
    d.text((42,88),"Left of zero: removal helped.     Right of zero: removal hurt.",MUTED,font(23))
    colors = ("#2569af","#c35c26")
    for j,label in enumerate(("Remove Scale","Remove Trilinear")):
        x = 988+j*332
        d.rectangle((x,85,x+22,107),colors[j])
        d.text((x+32,82),label,INK,font(23,True))
    for side,unit in enumerate(("correct","pp")):
        center = 565+743*side
        label = ("Correct matches","Precision (percentage points)")[side]
        d.text((center,167),label,INK,font(25,True),anchor="mm")
        values = [[r[f"remove_{s}_{unit}"] for s in ("scale","trilinear")] for r in effects]
        maxval = max(1,max(abs(v or 0) for row in values for v in row))
        for i,row in enumerate(values):
            y = 253+i*104
            if not side:
                d.text((30,y),condition(effects[i]),INK,font(21,True),anchor="lm")
            d.line((center-355,y+51,center+355,y+51),"#e2e8ef",2)
            for j,v in enumerate(row):
                cy = y-18+j*36
                end = center+round((v or 0)*252/maxval)
                if end!=center:
                    d.rectangle((min(center,end),cy-11,max(center,end),cy+11),colors[j])
                text = "N/A" if v is None else (f"{v:+,}" if not side else f"{v:+.2f}")
                right = (v or 0)>=0
                d.text((end+(9 if right else -9),cy),text,colors[j],font(20,True),
                       anchor="lm" if right else "rm")
        d.line((center,207,center,830),"#687886",2)
        d.text((center,851),"0",MUTED,font(18),anchor="mm")
    return im


def charts(folder,summary,effects):
    overview = Image.new("RGB",(3280,1670),"#e4ebf2")
    d = ImageDraw.Draw(overview)
    d.text((42,22),"E1b    /    SIFT ablation     •     Set 1, four frames per condition",INK,font(45,True))
    for i,k in enumerate(("scale","rotation")):
        for j,m in enumerate(("correct","precision")):
            im = chart([r for r in summary if r["kind"]==k],m)
            im.save(folder/f"{k}_{m}.png")
            overview.paste(im,(20+j*1630,105+i*780))
    overview.save(folder/"overview.png")
    removal(effects).save(folder/"removal.png")


def examples(folder,a,b,info,records):
    # Per ablation and direction, prefer a direct correct/wrong flip then
    # a ratio-test change. Select the middle raw ID in the first nonempty stratum.
    cases = []
    for mode,name in (("tri","Scale"),("v1","Trilinear")):
        for helped in (False,True):
            winner,loser = (mode,"final") if helped else ("final",mode)
            for state in ("wrong","rejected","invalid"):
                subset = [r for r in records if r[winner+"_state"]=="correct" and
                          r[loser+"_state"]==state]
                if subset:
                    cases.append((name,helped,subset[len(subset)//2]))
                    break
    if not cases:
        return
    img = Image.new("RGB",(1660,118+310*len(cases)),DARK)
    d = ImageDraw.Draw(img)
    d.text((25,22),"Frame 0   /   "+condition(info)+"   /   Same source ID", "white",font(32,True))
    d.text((26,72),"Yellow: expected    |    Mint: correct    |    Pink: incorrect    |    Errors in target pixels",LIGHT,font(20))
    for i,(name,helped,r) in enumerate(cases):
        y = 110+i*310
        d.text((26,y),f"Raw ID {r['raw_id']}   /   Level {r['level']}   /   Removing {name} "+
               ("helped" if helped else "hurt"),LIGHT,font(21,True))
        for j,(p,label) in enumerate((("src","Source"),("ref","Expected"),("v1","No Trilinear"),
                                        ("tri","No Scale"),("final","Final"))):
            x = 23+325*j
            data = a if j==0 else b
            if j<2:
                u,v = (r["x"],r["y"]) if not j else (r["tx"],r["ty"])
                color = "white" if not j else GOLD
            else:
                u,v = r[p+"_u"],r[p+"_v"]
                color = GOOD if r[p+"_state"]=="correct" else BAD
                label += f"   {r[p+'_error_px']:.2f} px" if u is not None else ""
            d.text((x,y+37),label,color,font(20,True))
            if u is None:
                d.text((x+150,y+165),r[p+"_state"],LIGHT,font(22),anchor="mm")
                continue
            cx,cy = round(u),round(v)
            w = round(95*data.shape[1]/1280)
            h = round(.69*w)
            crop = Image.fromarray(data).crop((cx-w,cy-h,cx+w+1,cy+h+1))
            img.paste(crop.resize((301,207),Image.Resampling.LANCZOS),(x,y+72))
            point(d,x+150,y+175,color,9)
    img.save(folder/f"{info['kind']}_{info['value']:g}_f0.jpg",quality=94,subsampling=0)
