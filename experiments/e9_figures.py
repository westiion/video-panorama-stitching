"""E9. 원본 프레임 번호, 최종 RANSAC 마스크와 실제 합성 결과를 표시한다."""
from PIL import Image, ImageDraw
from .e1a_figures import font, INK, MUTED


def figures(folder, old, rows, images, matches, info):
    chart = Image.new("RGB", (1390, 660), "white")
    d = ImageDraw.Draw(chart)
    peak = max(int(r["inliers"]) for r in old+rows if r["inliers"] is not None)
    for j, (group, color) in enumerate([(old, "#12658e"), (rows, "#b95320")]):
        x = 35 + 690*j
        for dx, label in [(0, f"Set {j+1}"), (132,"Inliers"), (386,"Inlier ratio")]:
            d.text((x+dx,28),label,INK,font(23,True))
        for k,r in enumerate(group):
            y = 95+58*k
            d.text((x,y),f'{r["src_a"]} - {r["src_b"]}',INK,font(19),anchor="lm")
            if r["inliers"] is None:
                d.text((x+132,y),"failed",color,font(18),anchor="lm")
                continue
            for dx,key,limit,fmt in [(132,"inliers",peak,".0f"),(386,"inlier_ratio",1,".2%")]:
                v = float(r[key])
                d.rectangle((x+dx,y-8,x+dx+150*v/limit,y+8),color)
                d.text((x+dx+160,y),format(v,fmt),INK,font(18,True),anchor="lm")
    d.text((35,610),f"Source frame IDs    /    Inliers 0 - {peak}    /    Ratio 0 - 100%    /    Final intervals differ",MUTED,font(20))
    chart.save(folder/"pairs.png")
    for a,b,src,dst,mask,errors in matches:
        pic = Image.new("RGB",(2560,800),"white")
        for x,i in [(0,a),(1280,b)]:
            pic.paste(Image.fromarray(images[i][:,:,::-1]),(x,80))
        d = ImageDraw.Draw(pic)
        d.text((30,20),f"Set 2     {a} to {b}     /     Green  {mask.sum()} inliers     /     Red  {(~mask).sum()} outliers     /     All matches",INK,font(30,True))
        for i in mask.argsort()[::-1]:
            c = "#33ff9b" if mask[i] else "#ff3351"
            x,y = src[i]
            u,v = dst[i]
            d.line((x,y+80,u+1280,v+80),c,1 if mask[i] else 3)
            for px,py in [(x,y),(u+1280,v)]:
                d.ellipse((px-3,py+77,px+3,py+83),fill=c)
        pic.save(folder/f"matches_{a}_{b}.jpg", quality=95)
    comparison = Image.new("RGB",(1500,1230),"white")
    for j,file in enumerate([folder.parent/"E8/panorama_B.png",folder/"panorama_set2.png"]):
        y = 615*j
        label = f"Set {j+1}"
        if j == 0 or info["panorama_success"]:
            im = Image.open(file)
            label += f"    /    {im.width} x {im.height}"
            im.thumbnail((1460,535))
            comparison.paste(im,((1500-im.width)//2,y+65))
        else:
            label += "    /    failed"
        ImageDraw.Draw(comparison).text((25,y+12),label,INK,font(30,True))
    comparison.save(folder/"panoramas.jpg",quality=95)
    if info["panorama_success"]:
        details(folder)
        objects(folder)


def objects(folder):
    sheet = Image.new("RGB",(1520,900),"white")
    draw = ImageDraw.Draw(sheet)
    draw.text((25,15),"Same scene objects    /    Independent crops, no geometric registration", INK,font(28,True))
    for j, (file, x, y) in enumerate([(folder.parent/"E8/panorama_B.png",2420,1060),
                                      (folder/"panorama_set2.png",935,390)]):
        im = Image.open(file)
        draw.text((25+750*j,70),f"Set {j+1}",INK,font(25,True))
        for k,dy in enumerate([-115,135]):
            box = (x-325,y+dy-145,x+325,y+dy+145)
            sheet.paste(im.crop(box).resize((720,321),Image.Resampling.LANCZOS),(25+750*j,115+390*k))
            draw.text((25+750*j,444+390*k),f"Canvas crop {box}",MUTED,font(18))
    sheet.save(folder/"objects.png")


def details(folder):
    # 고정 입력의 동일한 캔버스 영역. 사후 관찰용이며 추정에 사용하지 않는다.
    for name, frame, box, title in [
        ("near",360,(740,335,1210,575),"Laptop and railing"),
        ("far",360,(730,120,1200,360),"Skyline and streetlights"),
        ("ghosting",300,(650,110,1120,350),"Building edge and streetlights"),
    ]:
        sheet = Image.new("RGB",(1480,910),"white")
        draw = ImageDraw.Draw(sheet)
        draw.text((22,15),f"{title}    /    Adding frame {frame}    /    Canvas crop {box}",INK,font(27,True))
        files = [(f"before_{frame}", "Accumulated before blend"),
                 (f"warp_{frame}", "Incoming warp"),
                 (f"after_{frame}", "Immediate blend"),
                 ("panorama_set2", "Final panorama")]
        band = Image.open(folder/f"band_{frame}.png").crop(box)
        for j,(file,label) in enumerate(files):
            x,y = 20+(j%2)*735, 60+(j//2)*420
            draw.text((x,y),label,INK,font(22,True))
            crop = Image.open(folder/(file+".png")).crop(box)
            sheet.paste(crop.resize((705,360),Image.Resampling.LANCZOS),(x,y+32))
            for u in range(band.width):
                if band.getpixel((u,band.height//2)):
                    draw.line((x+u*1.5,y+393,x+u*1.5,y+400),"#db6525",2)
        draw.text((20,875),"Orange tick range = active blend band on the middle scanline at this step",MUTED,font(19))
        sheet.save(folder/(name+".png"))
