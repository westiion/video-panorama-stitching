# Video Panorama Stitching

스마트폰 영상의 인접 프레임을 NumPy로 정합하고 한 장의 평면 파노라마로 합친다.

## Baseline과 Final

저장소 루트에서 Python 3.10 이상으로 실행한다. Final은 data/videos/set1.mov 또는 set2.mov만 있으면 실행할 수 있다. Baseline은 기존 자동 추출 폴더를 읽는다.

```bash
python -m pip install -r requirements.txt
python main.py --set 1 --preset baseline
python main.py --set 2 --preset baseline
python main.py --set 1 --preset final
python main.py --set 2 --preset final
```

|단계|Baseline|Final 및 선정 근거|
|---|---|---|
|입력|data/frames/set1 또는 set2|E7에서 검증점 평균 오차와 처리 시간이 가장 낮았던 60 간격에 마지막 장 포함. 1280×720 JPEG 품질 95|
|검출·기술|SIFT, 기본 기술자|E1a 축소 매칭에서 우세한 SIFT와 E1b 전체 정답 수·정밀도가 가장 높은 V2. 스케일 적응 샘플링과 삼선형 보간 사용|
|L2 최근접 매칭|0.75|E2에서 Inlier 비율이 가장 높은 0.6|
|정규화·재추정|둘 다 사용|E3에서 평균 검증점 오차가 가장 낮은 조합 유지|
|RANSAC|500회, 3px, seed 0|E4에서 세 쌍 모두 평균 오차가 가장 낮았던 500회, 10px. 재현용 seed 0|
|기준·상한|중앙, 2,400만 px|E8에서 전체 투영이 유한한 중앙 인덱스 N // 2. 동일 상한 유지|
|워핑|역방향 양선형|E5의 내부 빈 픽셀 방지와 소수 좌표 보간을 고려해 유지|
|블렌딩|겹침 전체|E6에서 관찰한 잔상과 밝기 전환을 고려한 50px|

명시한 baseline은 results/panoramas/baseline/에 JPG를 쓴다. final은 고정 설정으로 data/frames/final/set번호/에 JPEG와 manifest.csv, results/panoramas/final/에 PNG와 같은 이름의 JSON을 저장한다. 기존 파일과 내용이 다르면 _2부터 번호를 붙인다. 실행 시간도 JSON에 포함하므로 재실행 시 출력된 JSON 경로를 확인한다.

두 Final PNG는 E8 B 및 E9와 픽셀·SHA-256이 일치했다. Baseline Set 1은 기존 캔버스 초과로 중단되며 Final Set 2의 시차에 따른 불일치는 남아 있다. [검증 기록](logs/final_pipeline.md) 참조.

기존 E7~E9 자료가 있으면 `python -m validation.verify_final`로 최초 JSON 두 개를 대조한다. 재실행 파일은 명령 뒤에 해당 JSON 경로를 공백으로 구분해 지정한다. 실험별 실행 명령은 아래 E1a~E9 절에 있다.

## 기존 실행 방식

Python 3.10 이상에서 저장소 루트를 기준으로 실행한다. 이미 추출한 프레임이 있다면 추출 명령을 건너뛴다. 제공 스크립트는 출력 폴더의 이전 프레임을 교체한다.

```bash
python -m pip install -r requirements.txt
python extract_frames.py data/videos/set1.mov -o data/frames/set1
python extract_frames.py data/videos/set2.mov --set 2 -o data/frames/set2
python main.py --set 1
python main.py --set 2
```

성공 시 results/panoramas/set1.jpg 또는 set2.jpg를 덮어쓴다. 실패 시 이전 결과가 남을 수 있다. 프레임별 특징점 수, 매칭 수, inlier 수와 H는 터미널에서 확인한다. 실패 기록을 보관하려면 PowerShell에서 `python main.py --set 2 *> logs/set2.txt`로 실행한다.

## Baseline 파라미터

| 옵션 | 기본값 | 선택 |
|---|---|---|
| --detector | sift | harris, sift |
| --ratio | 0.75 | off 또는 실수 |
| --no-normalize, --no-refit | 각각 정규화와 재추정 사용 | 각 플래그로 해제 |
| --iterations, --threshold, --seed | 500, 3px, 0 | 반복 수, 픽셀 거리, 난수 시드 |
| --reference | middle | first, middle, 0부터 시작하는 번호 |
| --method, --interpolation | inverse, bilinear | forward/inverse, nearest/bilinear |
| --band | 전체 | 0, 10, 50, 200 등 픽셀 단위 |
| --frames | data/frames/set번호 | 별도 추출 폴더 |

원본 영상 간격은 extract_frames.py의 --every로 정한다. 간격별로 -o를 분리하고 main.py의 --frames에 해당 경로를 넣는다.

## E1a 검출기 비교

프로젝트 루트에서 requirements.txt를 설치한 Python 환경으로 실행한다. 그림 생성에는 Pillow 10.1 이상을 사용한다.

```bash
python main.py --experiment E1a
```

- Set 1의 `data/frames/set1/frame_000.jpg` ~ `frame_003.jpg`와 `data/check_points/set1.json`이 필요하다. 파노라마 옵션은 적용하지 않는다. 재실행 시 E1a 결과만 갱신한다.
- 각 검출기의 기본 피라미드에서 공통 SIFT 기술자를 계산하고 단방향 L2 거리비 0.75로 매칭한다. 좌표와 인덱스는 describe가 반환한 유효점 기준이다.
- 인접 쌍은 RANSAC 500회, 3 px 미만, seed 0, 정규화와 재추정 활성화 후 최종 Inlier를 센다. 이는 정답 매칭의 근사치다. 수동점은 추정 후 전방 재투영 평균 거리 계산에만 사용한다.
- 축소본은 test_pairs.downscaled_copy로 만들고 correct_matches로 축소본 기준 2 px 미만을 판정한다. SIFT의 correct_octave_gap은 정답 중 원본 옥타브 번호에서 축소본 번호를 뺀 값별 개수다.
- [상세 CSV](results/statistics/E1a.csv)는 입력별 검출 수와 유효 기술자 수, 파라미터, 판정값을 담는다. [집계 CSV](results/statistics/E1a_summary.csv)의 개수 평균은 평가된 쌍별 산술평균이고 비율은 개수 합을 매칭 수 합으로 나눈다. 분모가 0이거나 해당하지 않는 값은 공란이다. 모델 추정 실패 시 status에 기록하고 해당 쌍은 집계에서 제외한다.
- [그림 폴더](results/figures/E1a)의 PNG는 개수 비교, JPG는 쌍별 매칭이다. 위쪽은 Harris, 아래쪽은 SIFT다. 초록색은 정답 또는 Inlier, 분홍색은 오답 또는 Outlier다. 전체 개수를 표시하고 선은 각각 최대 24개와 10개를 seed 0으로 추출한다. 축소본은 그림에서만 같은 폭으로 표시한다.

## E1b SIFT Baseline 평가

E1a와 같은 Set 1 원본 4장에 축소 1.5·2·3배와 회전 15°·30°·90°를 각각 적용한다. 프로젝트 루트에서 실행한다.

```bash
python main.py --experiment E1b --stage baseline
```

- 기존 SIFT 검출·기술과 L2 단방향 거리비 0.75를 사용한다. test_pairs.py의 변환 행렬과 correct_matches 기본값으로 목표 좌표에서 2 px 미만을 정답으로 센다. Precision은 정답 합계 / 매칭 합계이며 분모가 0이면 공란이다.
- [24행 상세](results/statistics/E1b_baseline.csv), [6행 집계](results/statistics/E1b_baseline_summary.csv), [원본 유효점별 진단](results/statistics/E1b_baseline_points.csv), [그림](results/figures/E1b/baseline/)을 갱신한다. 기존 E1a.csv가 있으면 축소 12행을 대조한다. [측정 보고서](logs/E1b_baseline.md)는 실행 당시의 기록이다.
- 주방향은 describe 실행 중 현재 스레드의 Python 프로파일 훅으로 실제 peak를 관찰한다. 분석용 위치 후보, 잘림 및 각도 차이는 채점에 쓰지 않는다. 실험 시 별도 프로파일러는 사용하지 않는 편이 좋다.

### E1b 1차 개선 · Scale-adaptive Sampling

프로젝트 루트에서 아래 명령으로 실행한다. 기존 Baseline의 상세 CSV와 점별 CSV가 필요하다. 두 파일이 없는 새 환경에서는 위 baseline 명령을 먼저 실행한다.

```bash
python main.py --experiment E1b --stage scale-adaptive
```

같은 검출 배열에서 기존 고정 격자와 레벨별 간격 2^((s−2)/3)을 비교한다. 주방향과 회전 기술 영역 모두 같은 간격을 사용한다. Baseline CSV와 유효점별 매칭을 대조하고, 원본과 변환본 양쪽의 공통 유효점만으로도 다시 매칭한다. 원시 ID는 각 이미지의 검출 배열 행 번호다.

- [상세](results/statistics/E1b_scale_adaptive.csv)와 [집계](results/statistics/E1b_scale_adaptive_summary.csv)의 base와 adaptive는 각 버전의 전체 유효점, common 접두어는 교집합 실험을 나타낸다. delta_pp는 Precision의 퍼센트포인트 차이다.
- [점별 전환](results/statistics/E1b_scale_adaptive_points.csv)에서 invalid는 기술자 없음, rejected는 거리비 탈락, correct와 wrong은 각각 정답과 오답이다. [그림](results/figures/E1b/scale_adaptive/)과 [실험 기록](logs/E1b_scale_adaptive.md)도 참고한다. 실행 시 해당 단계의 CSV와 그림만 쓴다.

### E1b 2차 개선 · Trilinear Interpolation

프로젝트 루트의 가상환경에서 실행한다. 기존 E1b Baseline 상세·점별 CSV와 Scale-adaptive 점별 CSV가 대조에 필요하다. 파일이 없는 환경에서는 위 두 단계를 먼저 실행한다.

```powershell
python -m unittest experiments.test_trilinear -v
python main.py --experiment E1b --stage trilinear
```

같은 검출점과 피라미드에서 Baseline, V1(레벨별 샘플링), V2(V1에 기술자 히스토그램 보간 추가)를 계산한다. 기존 주방향 36빈은 그대로 둔다. 원시 ID로 기존 기록과 대조하며 두 유효점 집합이 달라지면 공통점으로 재매칭한다. 이 명령은 다른 단계의 결과를 덮어쓰지 않는다.

- [프레임별 결과](results/statistics/E1b_trilinear.csv) · [조건별 집계](results/statistics/E1b_trilinear_summary.csv) · [원시 ID별 상태](results/statistics/E1b_trilinear_points.csv)
- [시간 기록](results/statistics/E1b_trilinear_timing.csv)에는 이미지별 워밍업 1회 뒤 측정한 3회 시간(ms), 중앙값과 SHA-256이 있다. 상세·집계의 ms_a는 원본, ms_b는 변환본 시간이다. 전체 시간은 원본 중복을 피하기 위해 시간 기록의 28개 이미지별 중앙값을 합한다.
- [비교 그림](results/figures/E1b/trilinear/) · [실험 기록](logs/E1b_trilinear.md)

### E1b 제거 실험 및 전체 재현

프로젝트 루트에서 다음 명령으로 E1b 전 단계를 순서대로 재현한다. `--stage all`도 같은 동작이다.

```powershell
python main.py --experiment E1b
```

Baseline → Scale-adaptive → Trilinear → Ablation 순서로 실행한다. 실행마다 `results/reproductions/E1b-*/` 아래에 statistics와 figures를 새로 만든다. 각 단계는 같은 실행 폴더에 방금 생성한 CSV를 읽는다. 이전 측정 파일과 보고서는 그대로 유지한다. 개별 단계는 위의 기존 명령으로도 실행할 수 있다.

각 단계의 상세 CSV가 이미 있으면 다음 명령으로 네 가지 조합을 모두 다시 측정하고 Baseline, V1, V2를 기존 프레임별 CSV와 대조한다.

```powershell
python main.py --experiment E1b --stage ablation
```

- [상세](results/statistics/E1b_ablation.csv) · [조건별 및 전체 합계](results/statistics/E1b_ablation_summary.csv) · [기여도](results/statistics/E1b_ablation_contributions.csv) · [점별 상태](results/statistics/E1b_ablation_points.csv) · [그림](results/figures/E1b/ablation/)
- base는 Baseline, v1은 Scale만 적용, tri는 Trilinear만 적용, final은 V2다. common은 원본과 대상 각각에서 tri와 final의 공통 유효 ID로 다시 매칭한 결과다. 합계 행의 검출점과 유효점은 쌍 단위로 더하므로 원본이 조건마다 반복된다.
- 제거 기여도는 Final에서 제거 버전의 성능을 뺀 값이다. 감소율은 Final 대비 백분율이고 정밀도 차이는 %p다. [제거 실험 기록](logs/E1b_ablation.md)과 [E1b 종합](logs/E1b_final.md)은 측정 당시의 기록이다.

## E2 Ratio Test

```powershell
python main.py --experiment E2
```

Set 1의 인접 3쌍에 SIFT와 V2 기술자(Scale-adaptive Sampling 및 Trilinear Interpolation)를 사용한다. 단방향 L2 최근접 매칭에서 Off, 0.9, 0.75, 0.6을 비교한다. 각 쌍에서 RANSAC 500회, seed 0, 정규화 및 재추정 후 오차 3 px 미만을 적용한다. 수동 검증점은 추정 후에만 사용한다.

- [12개 조건](results/statistics/E2.csv) · [조건별 집계](results/statistics/E2_summary.csv) · [그래프와 대응점](results/figures/E2/) · [분석](logs/E2.md)
- needed_99는 쌍별 Inlier Ratio로 계산한 99% 목표 이론값이다. actual_iterations는 실제 표본 추출 횟수, best_iteration은 최적 표본 발견 회차다. 재실행하면 E2 CSV와 그림을 갱신한다.

## E3 Homography 비교

```powershell
python main.py --experiment E3
```

Set 1 인접 3쌍, SIFT V2, 거리비 0.6, seed 0, 500회, 3 px 미만으로 고정한다. A·B는 최적 4점 모델, C·D는 각각 A·B의 초기 Inlier 전체로 한 번 재추정한 모델이다. B·D에서만 좌표를 정규화한다. 수동 검증점은 추정 후 평가에만 사용한다.

[상세 CSV](results/statistics/E3.csv) · [15점 평균](results/statistics/E3_summary.csv) · [그림](results/figures/E3/) · [실험 기록](logs/E3.md)

실행 시 E3 CSV와 그림을 갱신하며 기존 E2.csv가 있으면 D와 거리비 0.6 결과를 대조한다.

## E4 RANSAC 반복 횟수와 임계값

```powershell
python main.py --experiment E4
```

Set 1 인접 3쌍에서 SIFT V2, 거리비 0.6, 정규화와 재추정을 유지한다. 20·100·500회와 1·3·10 px의 조합마다 seed 0~9를 사용한다. 실행 시 E4 통계와 그림을 갱신한다. 시간은 RANSAC 및 재추정만 포함한다.

[270회 상세](results/statistics/E4.csv) · [쌍별 10회 통계](results/statistics/E4_summary.csv) · [세 쌍 평균](results/statistics/E4_overall.csv) · [그림](results/figures/E4/) · [분석](logs/E4.md)

표본분산은 각 쌍 안에서 ddof=1로 구한다. 전체 표의 avg_*_var는 세 쌍의 분산을 동일 가중 평균한 값이다.

## E5 Warping 비교

```powershell
python -m unittest experiments.test_e5
python main.py --experiment E5
```

Set 1의 네 프레임에 SIFT V2, 거리비 0.6, 정규화와 재추정, RANSAC 500회·10 px·seed 0, 기준 Frame 1을 적용한다. 인접 H와 캔버스를 한 번 계산하고 네 방식에서 공유한다. 블렌딩 전 개별 프레임별 예상 영역 안에서만 Hole을 센다.

[16개 결과](results/statistics/E5.csv) · [방식별 합계](results/statistics/E5_summary.csv) · [변환 행렬](results/statistics/E5_geometry.json) · [그림과 마스크](results/figures/E5/) · [분석](logs/E5.md)

실행하면 E5 통계 및 이미지를 갱신한다. frames 안의 f3_D.png는 Frame 3의 D 결과다. 대응하는 f3_D_mask.png는 팔레트 인덱스 0 배경, 1 Hole, 2 영역 밖 채움, 3 영역 안 채움을 기록한다.

## E6 Alpha Blending 비교

```powershell
python -m unittest experiments.test_e6
python main.py --experiment E6
```

E5의 D 조건에서 저장한 8비트 PNG와 팔레트 마스크 4쌍 및 E5_geometry.json이 필요하다. 입력이 없으면 먼저 E5를 실행한다. Frame 0부터 3까지 순서대로 합성하며 0, 10, 50, 200 px 및 전체 중첩 폭을 비교한다. E6 실행은 E6 CSV와 그림만 갱신한다.

[단계별 통계](results/statistics/E6.csv) · [방식별 집계](results/statistics/E6_summary.csv) · [파노라마와 확대 비교](results/figures/E6/) · [평가 기준과 관찰](logs/E6.md)

## E7 Frame Interval

원본 영상에서 E7 전용 JPEG와 manifest를 준비하고 수동 검증점 도구를 연다. 이미 추출했다면 첫 명령은 생략할 수 있다.

```powershell
python -m experiments.e7_frames
python tools/select_checkpoints.py --e7
python tools/select_checkpoints.py --e7 --check
```

왼쪽 원본 240과 오른쪽 원본 463에서 같은 지점을 차례대로 5쌍 선택한다. 저장 1 / 1이 표시되면 data/check_points/E7.json에 자동 저장된다. 기존 Set 1·2는 기본 모드로 계속 사용한다.

5쌍을 저장한 뒤 전체 비교를 실행한다.

```powershell
python main.py --experiment E7
```

[실험 결과 및 평가 기준](logs/E7.md) · [프레임 목록](data/frames/E7/manifest.csv) · [간격 그림](results/figures/E7/intervals.png) · [상세 CSV](results/statistics/E7.csv) · [집계 CSV](results/statistics/E7_summary.csv) · [파노라마 비교](results/figures/E7/panoramas.jpg)

## E8 Reference Frame

E7의 60프레임 간격 이미지 9장을 준비한 뒤 실행한다. E7.csv에서 해당 구간의 인접 변환을 읽을 수 없으면 한 번 재계산하여 공유한다.

```bash
python main.py --experiment E8
python -m unittest experiments.test_e8
```

원본 0과 240을 각각 기준으로 투영한다. 분모가 0을 통과하거나 불안정한 경우, 또는 2,400만 픽셀을 초과하면 워핑을 생략한다. [보고서](logs/E8.md) · [프레임별 CSV](results/statistics/E8.csv) · [집계 CSV](results/statistics/E8_summary.csv) · [결과 그림](results/figures/E8/)

## E9 Parallax

```bash
python main.py --experiment E9
```

data/videos/set2.mov에서 60프레임 간격 및 마지막 장을 data/frames/E9에 추출한다. E7의 60 간격 CSV와 E8의 panorama_B.png를 Set 1 비교에 사용한다. [관찰 및 측정 기준](logs/E9.md) · [매칭](results/statistics/E9.csv) · [집계](results/statistics/E9_summary.csv) · [그림](results/figures/E9/)

## 함수와 좌표

run_pipeline은 BGR uint8 배열 목록을 받아 float32 파노라마와 bool 마스크를 반환한다. detector_params 딕셔너리로 검출 설정을 전달하고 descriptor 인자로 기본 describe와 동일한 인터페이스의 함수를 지정할 수 있다.

observe(stage, index, data) 콜백으로 필요한 중간값을 수집한다. features는 검출점, 유효점, 기술자 순서이며 좌표가 필요하면 유효점의 앞 두 열을 사용한다. matches는 유효점 인덱스 쌍이다. model은 sample_H, sample_mask, sample_errors, best_iteration 및 최종 H, mask, errors를 담는다. best_iteration은 최고 표본이 나온 반복 번호이며 실제 반복은 지정 횟수만큼 수행한다. transforms는 기준 좌표 변환 목록, canvas는 크기와 평행 이동, warp는 영상과 마스크, alpha는 누적 영상의 가중치다. E5에서 inverse 마스크와 forward 마스크의 차집합으로 내부 hole을 구하고 forward_warp(return_counts=True)의 counts > 1로 중복 기여를 찾을 수 있다.
