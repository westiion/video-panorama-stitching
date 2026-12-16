"""프레임 폴더에서 파노라마 생성. OpenCV는 입출력과 색 변환에만 사용한다."""

import argparse
from pathlib import Path
import cv2
import numpy as np
from pipeline.detection import detect
from pipeline.description import describe
from pipeline.matching import match_features
from pipeline.homography import ransac
from pipeline.chaining import chain_homographies, compute_canvas_bounds
from pipeline.warping import warp
from pipeline.blending import blend_images


def run_pipeline(
    frames,
    detector="sift",
    ratio=0.75,
    reference="middle",
    method="inverse",
    interpolation="bilinear",
    band=None,
    detector_params=None,
    descriptor=describe,
    observe=None,
    **options,
):
    """BGR 프레임 목록 → 파노라마, 유효 마스크. observe(단계,번호,데이터)로 중간값을 받는다."""
    if len(frames) < 2:
        raise ValueError("프레임이 두 장 이상 필요합니다")
    emit = observe if observe is not None else lambda *args: None
    pairs = []
    for i, image in enumerate(frames):
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        raw, pyramid = detect(gray, detector, **(detector_params or {}))
        points, desc = descriptor(raw, pyramid)
        del pyramid
        emit("features", i, (raw, points, desc))
        if len(points) < 4:
            raise ValueError(f"프레임 {i} 유효 특징점 부족")
        if i:
            matches = match_features(previous_desc, desc, ratio)
            emit("matches", i - 1, matches)
            try:
                model = ransac(
                    previous[matches[:, 0], :2], points[matches[:, 1], :2], **options
                )
            except (ValueError, np.linalg.LinAlgError) as exc:
                raise ValueError(f"프레임 {i-1} → {i} 추정 실패 {exc}") from exc
            emit("model", i - 1, model)
            pairs.append(model["H"])
        previous, previous_desc = points, desc
    G = chain_homographies(pairs, reference)
    emit("transforms", 0, G)
    shape, T = compute_canvas_bounds([f.shape for f in frames], G)
    emit("canvas", 0, (shape, T))
    for i, (image, g) in enumerate(zip(frames, G)):
        warped, valid = warp(image, T @ g, shape, method, interpolation)
        emit("warp", i, (warped, valid))
        if i == 0:
            panorama, mask = warped, valid
        else:
            panorama, mask, alpha = blend_images(panorama, warped, mask, valid, band)
            emit("alpha", i, alpha)
            del alpha
    return panorama, mask


def progress(stage, i, data):
    """정렬 실패 전까지의 주요 진단값을 표준 출력에 남긴다."""
    if stage == "features":
        print(i, "검출/기술", len(data[0]), len(data[1]))
    elif stage == "matches":
        print(i, "매칭", len(data))
    elif stage == "model":
        print(i, "inliers", data["mask"].sum(), "H", data["H"])
    elif stage == "canvas":
        print("캔버스", data[0])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--set", type=int, choices=[1, 2])
    mode.add_argument("--experiment", choices=["E1a", "E1b", "E2", "E3", "E4", "E5", "E6", "E7", "E8", "E9"], help="비교 실험")
    parser.add_argument("--stage", choices=["baseline", "scale-adaptive", "trilinear",
                                           "ablation", "all"],
                        help="E1b 평가 단계")
    parser.add_argument("--frames", type=Path)
    parser.add_argument("--detector", choices=["sift", "harris"], default="sift")
    parser.add_argument(
        "--ratio", type=lambda s: None if s == "off" else float(s), default=0.75
    )
    parser.add_argument(
        "--reference", type=lambda s: int(s) if s.isdigit() else s, default="middle"
    )
    parser.add_argument("--method", choices=["inverse", "forward"], default="inverse")
    parser.add_argument(
        "--interpolation", choices=["nearest", "bilinear"], default="bilinear"
    )
    parser.add_argument("--band", type=int)
    parser.add_argument("--iterations", type=int, default=500)
    parser.add_argument("--threshold", type=float, default=3)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--no-normalize", dest="normalize", action="store_false")
    parser.add_argument("--no-refit", dest="refit", action="store_false")
    args = vars(parser.parse_args())
    experiment, stage = args.pop("experiment"), args.pop("stage")
    if experiment == "E1b":
        if stage in (None, "all"):
            from experiments.e1b_ablation import run_all as run
        elif stage == "ablation":
            from experiments.e1b_ablation import run
        elif stage == "trilinear":
            from experiments.e1b_trilinear import run
        elif stage == "scale-adaptive":
            from experiments.e1b_scale_adaptive import run
        else:
            from experiments.E1b import run

        run()
        return
    if stage:
        parser.error("--stage는 E1b 전용입니다")
    if experiment == "E9":
        from experiments.E9 import run

        run()
        return
    if experiment == "E8":
        from experiments.E8 import run

        run()
        return
    if experiment == "E7":
        from experiments.E7 import run

        run()
        return
    if experiment == "E6":
        from experiments.E6 import run

        run()
        return
    if experiment == "E5":
        from experiments.E5 import run

        run()
        return
    if experiment == "E4":
        from experiments.E4 import run

        run()
        return
    if experiment == "E3":
        from experiments.E3 import run

        run()
        return
    if experiment == "E2":
        from experiments.E2 import run

        run()
        return
    if experiment == "E1a":
        from experiments.E1a import run

        run()
        return
    name = "set" + str(args.pop("set"))
    folder = args.pop("frames") or Path("data/frames") / name
    paths = sorted(
        (
            p
            for p in folder.glob("frame_*")
            if p.suffix.lower() in (".jpg", ".png", ".jpeg")
        ),
        key=lambda p: int(p.stem[6:]),
    )
    frames = []
    for path in paths:
        image = cv2.imread(str(path))
        if image is None:
            parser.error(f"읽기 실패 {path}")
        frames.append(image)
    try:
        result, _ = run_pipeline(frames, observe=progress, **args)
    except (ValueError, np.linalg.LinAlgError) as exc:
        parser.error(f"{folder} 처리 실패 {exc}")
    output = Path("results/panoramas") / (name + ".jpg")
    output.parent.mkdir(parents=True, exist_ok=True)
    if not cv2.imwrite(str(output), np.rint(result).clip(0, 255).astype(np.uint8)):
        parser.error(f"저장 실패 {output}")
    print(output)


if __name__ == "__main__":
    main()
