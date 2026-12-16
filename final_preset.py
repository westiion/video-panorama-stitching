"""최종 실행 설정과 영상 입출력. 실험 폴더에 의존하지 않는다."""
import csv
from functools import partial
import io
import json
from pathlib import Path

import cv2
from extract_frames import downsample
from pipeline.description import describe

FINAL = dict(detector="sift", descriptor=partial(describe, scale_adaptive=True, trilinear=True),
             ratio=0.6, reference="middle", method="inverse", interpolation="bilinear",
             band=50, iterations=500, threshold=10, seed=0, normalize=True, refit=True,
             max_pixels=24_000_000)
INTERVAL = 60


def write_new(path, data):
    """기존 파일을 보존한다. 내용이 같으면 재사용하고 다르면 번호를 붙인다."""
    path.parent.mkdir(parents=True, exist_ok=True)
    target = path
    n = 1
    while target.exists():
        if target.read_bytes() == data:
            return target
        n += 1
        target = path.with_name(f"{path.stem}_{n}{path.suffix}")
    with target.open("xb") as stream:
        stream.write(data)
    return target


def extract_video(name):
    video = Path("data/videos") / (name + ".mov")
    folder = Path("data/frames/final") / name
    cap = cv2.VideoCapture(str(video))
    if not cap.isOpened():
        raise OSError(video)
    fps = cap.get(cv2.CAP_PROP_FPS)
    reported = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    paths, ids = [], []
    count = 0

    def store(i, image):
        small = downsample(image, 1280)
        if small.shape[:2] != (720, 1280):
            raise ValueError(small.shape)
        ok, data = cv2.imencode(".jpg", small, [cv2.IMWRITE_JPEG_QUALITY, 95])
        if not ok:
            raise OSError(f"JPEG {i}")
        ids.append(i)
        paths.append(write_new(folder / f"frame_{i:03d}.jpg", data.tobytes()))

    try:
        while True:
            ok, image = cap.read()
            if not ok:
                break
            last = image
            if count % INTERVAL == 0:
                store(count, image)
            count += 1
    finally:
        cap.release()
    if count < 2 or count != reported or fps <= 0:
        raise ValueError(f"{video} decoded={count}, reported={reported}, fps={fps}")
    if ids[-1] != count-1:
        store(count-1, last)
    buf = io.StringIO(newline="")
    writer = csv.writer(buf)
    writer.writerow(["interval","index","src_frame","actual_gap","file","width","height","time_s"])
    for j, i in enumerate(ids):
        writer.writerow([INTERVAL,j,i,i-ids[j-1] if j else None,paths[j].name,1280,720,i/fps])
    manifest = write_new(folder / "manifest.csv", buf.getvalue().encode("utf-8-sig"))
    return ids, paths, manifest


class Trace:
    """공통 파이프라인의 관찰 이벤트에서 재현성 검사용 수치만 보관한다."""
    def __init__(self, ids, manifest):
        self.data = dict(frames=ids, manifest=manifest.as_posix(), reference=ids[len(ids)//2],
                         features=[], pairs=[])

    def observe(self, stage, i, data):
        if stage == "features":
            self.data["features"].append([len(data[0]), len(data[2])])
        elif stage == "matches":
            self.data["pairs"].append(dict(matches=len(data)))
        elif stage == "model":
            self.data["pairs"][i].update(inliers=int(data["mask"].sum()),
                                         inlier_ratio=float(data["mask"].mean()), H=data["H"].tolist())
        elif stage == "transforms":
            self.data["transforms"] = [h.tolist() for h in data]
        elif stage == "canvas":
            self.data["height"], self.data["width"] = data[0]

    def save(self, output, extraction_s, pipeline_s):
        self.data.update(output=output.as_posix(), extraction_s=extraction_s, pipeline_s=pipeline_s)
        return write_new(output.with_suffix(".json"), json.dumps(self.data, indent=2).encode())
