# Video Panorama Stitching

## Project Overview

스마트폰 영상에서 추출한 프레임을 하나의 평면 파노라마로 합칩니다. 특징점 검출부터 정합, 워핑, 블렌딩까지 핵심 단계를 NumPy로 직접 구현했습니다. 같은 장면을 제자리에서 회전하며 촬영한 Set 1과 옆으로 이동하며 촬영한 Set 2를 비교해 시차가 정렬에 미치는 영향을 살펴봅니다.

## Installation

Python 3.10 이상을 사용합니다. 모든 명령은 저장소 루트에서 실행하세요.

```bash
python -m pip install -r requirements.txt
```

실행을 확인한 환경은 Python 3.12.14, NumPy 2.3.5, OpenCV 5.1.0, Pillow 13.0.0입니다. E7~E9와 수동 검증점 도구에는 Tkinter를 포함한 Python 환경이 필요합니다.

## Usage

### Frame Extraction

저장소에 기본 추출 프레임이 포함되어 있어 이 단계는 건너뛸 수 있습니다. 교수님이 제공한 스크립트로 다시 추출하면 출력 폴더의 기존 프레임을 교체하고 `summary.json`과 `manifest.csv`를 갱신합니다.

```bash
python extract_frames.py data/videos/set1.mov --set 1 -o data/frames/set1
python extract_frames.py data/videos/set2.mov --set 2 -o data/frames/set2
```

### Baseline

기본 추출 프레임에 기본 SIFT 기술자, 거리비 0.75, RANSAC 임계값 3px, 전체 중첩 영역 블렌딩을 적용합니다. 성공 시 `results/panoramas/baseline/`에 JPG를 저장합니다.

```bash
python main.py --set 1 --preset baseline
python main.py --set 2 --preset baseline
```

Set 1은 기본 중앙 프레임에서 캔버스 제한을 초과해 중단됩니다. 기준 프레임을 바꿔 합성하려면 `python main.py --set 1 --preset baseline --reference 1`을 사용하세요.

### Final

최종 파노라마만 만들려면 아래 명령을 바로 실행하세요. 원본 MOV에서 60프레임 간격으로 이미지를 추출하고 마지막 프레임을 포함한 뒤, 비교 실험에서 선정한 고정 설정을 적용합니다.

```bash
python main.py --set 1 --preset final
python main.py --set 2 --preset final
```

추출 이미지는 `data/frames/final/`에, 파노라마 PNG와 실행 기록 JSON은 `results/panoramas/final/`에 저장합니다. 두 프리셋 모두 기존 파일과 내용이 다르면 새 파일명에 번호를 붙입니다.

## Comparison Experiments

저장소에 포함된 데이터와 결과를 그대로 두면 각 실험을 `--experiment` 옵션 하나로 재현할 수 있습니다. 실험을 다시 실행하면 기존 통계와 그림이 갱신될 수 있습니다.

| 실험 | 비교 조건 | 실행 명령 |
|---|---|---|
| E1a · Detector | Harris와 SIFT, 인접 프레임 및 1.5·2·3배 축소본 | `python main.py --experiment E1a` |
| E1b · Improving SIFT | 1.5·2·3배 축소 및 15°·30°·90° 회전, 순차 개선과 개별 제거 | `python main.py --experiment E1b` |
| E2 · Ratio Test | 비활성화, 0.6, 0.75, 0.9 | `python main.py --experiment E2` |
| E3 · Homography | 좌표 정규화와 Inlier 재추정의 네 조합 | `python main.py --experiment E3` |
| E4 · RANSAC | 20·100·500회 × 1·3·10px, 조건별 10회 반복 | `python main.py --experiment E4` |
| E5 · Warping | Forward·Inverse × Nearest·Bilinear | `python main.py --experiment E5` |
| E6 · Blending | 0·10·50·200px 및 전체 중첩 영역 | `python main.py --experiment E6` |
| E7 · Frame Interval | 5·15·30·60프레임 간격 | `python main.py --experiment E7` |
| E8 · Reference Frame | 첫 프레임과 중앙 프레임 | `python main.py --experiment E8` |
| E9 · Parallax | Set 1과 동일한 최종 설정을 Set 2에 적용 | `python main.py --experiment E9` |

**E1b 단계별 실행**에는 `--stage`를 사용합니다. 이전 단계 결과가 없다면 아래 순서로 실행하세요. `--stage`를 생략하면 전 단계를 실행하고 `results/reproductions/` 아래 새 폴더에 저장합니다.

```bash
python main.py --experiment E1b --stage baseline
python main.py --experiment E1b --stage scale-adaptive
python main.py --experiment E1b --stage trilinear
python main.py --experiment E1b --stage ablation
```

**선행 데이터**를 다시 준비할 때는 다음 의존 관계를 확인하세요.

- E1a~E5는 Set 1 기본 추출 프레임을 사용합니다. E1a와 E2~E4에는 `data/check_points/set1.json`도 필요합니다. E6는 E5의 워핑 이미지, 마스크, 캔버스 정보를 읽습니다.
- E7의 입력을 새로 만들려면 `python -m experiments.e7_frames`로 추출한 뒤 `python tools/select_checkpoints.py --e7`로 원본 240과 463 사이의 대응점 5쌍을 지정합니다.
- E8은 E7의 60프레임 간격 이미지와 인접 변환을 사용합니다. E9는 Set 2 원본 영상과 Set 1 비교용 E7 통계 및 E8 중앙 기준 파노라마를 사용합니다. 결과가 없다면 E7 → E8 → E9 순으로 실행하세요.

## Final Pipeline Configuration

| 단계 | 최종 설정 | 선정 근거 |
|---|---|---|
| 프레임 추출 | 60프레임 간격, 마지막 장 포함, 1280×720 | E7에서 마지막 프레임의 검증점 평균 오차와 처리 시간이 가장 낮았습니다. |
| 특징점 검출 | SIFT | E1a에서 축소본과의 정답 매칭 수가 Harris보다 많았습니다. |
| 특징 기술 | SIFT V2 · Scale-adaptive Sampling + Trilinear Interpolation | E1b 전체 조건에서 정답 매칭 수와 정밀도가 가장 높았습니다. |
| 매칭 | L2 최근접 이웃, 거리비 0.6 | E2에서 Inlier 비율이 가장 높았습니다. |
| Homography | 정규화 DLT, Inlier 재추정 | E3에서 수동 검증점 평균 오차가 가장 낮았습니다. |
| RANSAC | 500회, 10px, seed 0 | E4에서 세 쌍 모두 평균 오차가 가장 낮았으며 재현을 위해 시드를 고정했습니다. |
| 기준 프레임 | 중앙 인덱스 `N // 2`, 캔버스 상한 2,400만 픽셀 | E8에서 중앙 기준으로 전체 프레임을 제한 안에 투영할 수 있었습니다. |
| 워핑 | Inverse, Bilinear | E5에서 내부 빈 픽셀을 방지하고 소수 좌표의 색상을 보간했습니다. |
| 블렌딩 | 선형 Alpha Map, 폭 50px | E6에서 밝기 전환을 완화하면서 넓은 밴드의 잔상을 줄였습니다. |

## Results

### Set 1 — Rotation

중앙 프레임을 기준으로 전체 장면을 합성했습니다. 중앙의 노트북과 난간이 이어지고 양 끝에는 원근 왜곡이 남습니다.

![Set 1 회전 촬영 파노라마](results/panoramas/final/set1.png)

### Set 2 — Lateral Motion

파노라마 파일은 생성됐지만 측면 이동에 따른 시차로 근거리와 원거리 물체를 동시에 정렬하지 못했습니다. 중앙에서 노트북 일부와 난간 지지대가 겹칩니다.

![Set 2 측면 이동 촬영 파노라마](results/panoramas/final/set2.png)

## Repository Structure

```text
.
├── main.py                 # 파노라마 및 실험 실행
├── final_preset.py         # Final 설정과 프레임 추출
├── requirements.txt
├── extract_frames.py       # 제공된 프레임 추출 스크립트
├── test_pairs.py           # 제공된 축소·회전 및 매칭 평가 함수
├── pipeline/               # 단계별 NumPy 구현
├── experiments/            # E1a~E9 비교 실험
├── tools/                  # 수동 검증점 지정
├── validation/             # 교차 검증과 재현성 확인
├── data/
│   ├── videos/             # 원본 set1.mov, set2.mov
│   ├── frames/             # set1, set2, E7, E9, final
│   └── check_points/       # 프레임 쌍별 수동 대응점 JSON
├── results/
│   ├── statistics/         # 실험 통계
│   ├── figures/            # 비교 그림
│   └── panoramas/          # baseline/ 및 final/ 파노라마
└── logs/                   # development_log.md, 실험 및 검증 기록
```

## References

- P. Lee, *Computer Vision*, Lectures 3–7 (Resizing, Filters and Convolution, Edges, Feature Descriptors, Panorama), Inha University, 2026.
- D. G. Lowe, [Distinctive Image Features from Scale-Invariant Keypoints](https://www.cs.ubc.ca/~lowe/papers/ijcv04.pdf), *International Journal of Computer Vision*, 60(2), 91–110, 2004.
