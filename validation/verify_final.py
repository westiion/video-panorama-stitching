"""기존 E7~E9 자료와 Final 실행 기록을 읽기 전용으로 대조한다."""
import csv
import hashlib
import json
from pathlib import Path
import sys

import cv2
import numpy as np
from experiments.E2 import extract


def read(path, **filters):
    with Path(path).open(encoding="utf-8-sig") as f:
        return [r for r in csv.DictReader(f) if all(r[k] == v for k,v in filters.items())]


def verify(path):
    data = json.loads(path.read_text())
    first = path.stem.startswith("set1")
    ref = Path("data/frames") / ("E7" if first else "E9")
    stats = Path("results/statistics")
    figs = Path("results/figures")
    if first:
        pairs = read(stats/"E7.csv", interval="60")
        frames = read(stats/"E8.csv", condition="B")
        summary = read(stats/"E8_summary.csv", condition="B")[0]
        png = figs/"E8/panorama_B.png"
    else:
        pairs = read(stats/"E9.csv")
        frames = read(stats/"E9_frames.csv")
        summary = read(stats/"E9_summary.csv", dataset="Set 2")[0]
        png = figs/"E9/panorama_set2.png"
    manifest = Path(data["manifest"])
    ids = data["frames"]
    assert ids == [int(r["frame"]) for r in frames]
    assert data["reference"] == ids[len(ids)//2] == int(summary["reference"])
    assert len(pairs) == len(ids)-1
    for i, a, b, counts, old in zip(ids,read(manifest),read(ref/"manifest.csv", interval="60"),
                                     data["features"],frames,strict=True):
        assert i == int(a["src_frame"]) == int(b["src_frame"])
        original = ref/b["file"]
        assert original.read_bytes() == (manifest.parent/a["file"]).read_bytes(), i
        if first:
            # E7 CSV에 검출점 수가 없어 보존된 JPEG에서 당시 V2 호출로 재계산한다.
            f = extract(cv2.cvtColor(cv2.imread(str(original)), cv2.COLOR_BGR2GRAY))
            expected = [f.detected, len(f.desc)]
        else:
            expected = [int(old["detected"]), int(old["descriptors"])]
        assert counts == expected, (i, counts, expected)
    for j,(a,b) in enumerate(zip(data["pairs"],pairs,strict=True)):
        assert ids[j:j+2] == [int(b["src_a"]),int(b["src_b"])]
        for k in ("matches","inliers","inlier_ratio"):
            assert a[k] == float(b[k]), (j,k,a[k],b[k])
        np.testing.assert_array_equal(a["H"], json.loads(b["H"]))
    np.testing.assert_array_equal(data["transforms"], [json.loads(r["H"]) for r in frames])
    output = Path(data["output"])
    im = cv2.imread(str(output))
    assert im.shape[:2] == (data["height"], data["width"]) == (int(summary["height"]),int(summary["width"]))
    np.testing.assert_array_equal(im,cv2.imread(str(png)))
    digest = hashlib.sha256(output.read_bytes()).hexdigest()
    print(path, len(ids), "frames",len(pairs),"pairs", im.shape, digest,
          "equal PNG bytes", output.read_bytes() == png.read_bytes())
    print(data["features"], data["extraction_s"], data["pipeline_s"])


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("Run without -O")
    for file in sys.argv[1:] or ["results/panoramas/final/set1.json","results/panoramas/final/set2.json"]:
        verify(Path(file))
