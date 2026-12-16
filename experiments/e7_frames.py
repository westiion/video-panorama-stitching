"""E7 전용 준비 단계. 원본 번호가 같은 JPEG는 한 번만 저장한다."""
import csv
import json
from pathlib import Path
import cv2
from PIL import Image, ImageDraw
from extract_frames import downsample
from .e1a_figures import font, INK, MUTED

ROOT = Path(__file__).resolve().parents[1]
FRAMES = ROOT / "data/frames/E7"
FIG = ROOT / "results/figures/E7"
INTERVALS = (5, 15, 30, 60)
REF, LAST = 240, 463


def numbers(step):
    return [*range(0, LAST, step), LAST]


def path(i):
    return FRAMES / f"frame_{i:03d}.jpg"


def frame_chart():
    FIG.mkdir(parents=True, exist_ok=True)
    canvas = Image.new("RGB",(1500,585),"white")
    d = ImageDraw.Draw(canvas)
    d.text((45,30),"E7   /   Set 1 frame intervals", INK,font(38,True))
    d.text((46,95),"Original frame number    /    Reference 240    /    Last frame 463",MUTED,font(24))
    for j, step in enumerate(INTERVALS):
        ids = numbers(step)
        y = 200+90*j
        d.text((46,y),f"{step} frames",INK,font(24,True),anchor="lm")
        d.line((210,y,1321,y),"#becbd8",3)
        for i in ids:
            x = 210+2.4*i
            color = {REF:"#008878", LAST:"#d44f15"}.get(i,"#25659b")
            r = 5 if i in (REF,LAST) else 3
            d.rectangle((x-r,y-13,x+r,y+13),color)
        d.text((1360,y),f"n={len(ids)}",INK,font(23,True),anchor="lm")
    for i in [0,60,120,180,240,300,360,420,463]:
        d.text((210+2.4*i,530),str(i),MUTED,font(22),anchor="mm")
    canvas.save(FIG/"intervals.png")


def prepare():
    FRAMES.mkdir(parents=True,exist_ok=True)
    video = ROOT / "data/videos/set1.mov"
    cap = cv2.VideoCapture(str(video))
    if not cap.isOpened():
        raise OSError(video)
    want = {i for step in INTERVALS for i in numbers(step)}
    fps = cap.get(cv2.CAP_PROP_FPS)
    count = 0
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            if count in want:
                small = downsample(frame,1280)
                if small.shape[:2] != (720,1280):
                    raise ValueError(frame.shape)
                ok, jpeg = cv2.imencode(".jpg",small,[cv2.IMWRITE_JPEG_QUALITY,95])
                if not ok:
                    raise OSError(path(count))
                if path(count).exists() and path(count).read_bytes() != jpeg.tobytes():
                    raise ValueError(f"기존 E7 이미지와 다릅니다. 수동점 확인 필요 {path(count)}")
                if not path(count).exists():
                    path(count).write_bytes(jpeg.tobytes())
            count += 1
    finally:
        cap.release()
    if count != LAST+1:
        raise ValueError(f"실제 디코딩 프레임 수 {count}, 예상 {LAST+1}")
    with (FRAMES/"manifest.csv").open("w",newline="",encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(["interval","index","src_frame","actual_gap","file","width","height","time_s"])
        for step in INTERVALS:
            ids = numbers(step)
            for j,i in enumerate(ids):
                w.writerow([step,j,i,i-ids[j-1] if j else "",path(i).name,1280,720,i/fps])
            print(step,len(ids),ids.index(REF),ids[-2:],ids[-1]-ids[-2])
    info = dict(source=video.name, decoded=count, fps=fps, unique_images=len(want),
                intervals=INTERVALS, reference=REF, last=LAST, long_side=1280, jpeg_quality=95)
    (FRAMES/"summary.json").write_text(json.dumps(info,indent=2),encoding="utf-8")
    frame_chart()
    print(info)


if __name__ == "__main__":
    prepare()
