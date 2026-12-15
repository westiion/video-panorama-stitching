# E1a 검출기 비교 측정 기록

2026-12-15 · Set 1 · 기준 커밋 `4844250`에서 E1a를 추가했다. [실행 전 예측](predictions.md) · [상세 측정값](../results/statistics/E1a.csv) · [집계](../results/statistics/E1a_summary.csv)

## 실행과 통제 조건

프로젝트 루트에서 .venv의 Python 3.12.14로 실행했다. NumPy 2.3.5, OpenCV 5.1.0, Pillow 13.0.0을 사용했다.

```powershell
python main.py --experiment E1a
```

- [main.py](../main.py)에 실험 진입점을 추가했다. [실험](../experiments/E1a.py)은 기존 Pipeline과 test_pairs.py를 호출하며 [그림](../experiments/e1a_figures.py)은 Pillow로 생성한다. requirements.txt와 README.md에 의존성과 실행 방법을 반영했다.
- 첫 실행은 16.777초, 옥타브 차이 기록을 추가한 재실행은 14.968초였다. Python 시작과 종료를 포함한 경과 시간은 각각 17.615초, 15.617초였다. 첫 실행의 30행 전체가 재실행의 공통 열과 일치했다. 시간에는 그림과 CSV 저장이 포함된다.
- 입력은 Set 1의 frame_000.jpg ~ frame_003.jpg 네 장이다. 원본 1280×720을 기존 main.py처럼 BGR로 읽어 회색조로 바꿨다. detect는 uint8을 float32로 변환한 뒤 255로 나눈다. 원본의 검출과 기술은 각 검출기에서 프레임당 한 번 수행했다.
- Harris는 alpha 0.04, threshold 0.01 × 최대 응답, radius 3, sigma 1.5, NMS 반경 2다. SIFT는 octaves 3, scales 3, sigma 1.6, contrast 0.01이다. 별도 특징점 수 제한을 적용하지 않았다.
- 공통 describe는 검출기가 반환한 피라미드를 사용한다. Harris는 단일 영상, SIFT는 검출점이 속한 옥타브와 Gaussian 레벨이다. 16×16 회전 격자, 중심에서 경계까지 최소 11픽셀, 주방향 36빈, 셀 4×4와 방향 8빈, 128차원 L2 정규화다. 단방향 L2 최근접 거리비가 0.75 미만인 매칭을 사용한다.
- describe의 동일 유효 마스크를 거친 좌표와 기술자 행 수, 매칭 인덱스 범위를 검사했다. 각 행의 좌표는 유효점 배열의 처음 두 열이다.
- 인접 프레임은 앞에서 뒤로 4점 표본 RANSAC 500회, seed 0, 좌표 정규화와 재추정 활성화, 최종 전방 오차 3 px 미만으로 판정했다. 실제 정답 변환을 모르므로 Inlier는 모델과 일치하는 매칭의 수이고 정답 수의 근사 지표다. 수동점은 H를 추정한 다음 5점씩 전방 재투영 거리의 산술평균만 계산했다.
- 축소본은 downscaled_copy의 INTER_AREA와 반올림된 가로·세로 크기를 사용한다. 반환된 T는 각 축에 실제 크기 비와 픽셀 중심 보정을 포함한다. correct_matches의 기본값으로 축소본 좌표계에서 유클리드 거리 2 px 미만을 정답으로 센다.
- Inlier Ratio와 Precision은 각각 Inlier 수와 정답 수를 매칭 수로 나눈 값이다. 분모 0과 해당 없는 지표는 CSV 공란으로 둔다. 모든 행에서 매칭이 있었고 모든 인접 쌍에서 H 추정에 성공했다.

## 조건별 합계

인접 3쌍은 Inlier, 축소 각 4쌍은 정답을 집계했다. 평균은 쌍별 개수의 산술평균이고 비율은 판정 개수 합계 / 매칭 합계다. 인접 검증점 평균은 15점에 대한 값이다.

|조건|검출기|전체 매칭|판정 개수 합계|쌍당 평균|비율|검증점 평균 (px)|
|---|---|---:|---:|---:|---:|---:|
|인접|Harris|1031|575|191.67|55.77%|7.38|
|인접|SIFT|1243|488|162.67|39.26%|7.08|
|1.5배|Harris|313|128|32.00|40.89%|—|
|1.5배|SIFT|781|179|44.75|22.92%|—|
|2배|Harris|153|31|7.75|20.26%|—|
|2배|SIFT|1997|1420|355.00|71.11%|—|
|3배|Harris|100|6|1.50|6.00%|—|
|3배|SIFT|764|95|23.75|12.43%|—|

![인접 쌍별 Inlier 수](../results/figures/E1a/inliers.png)
![축소 배율별 정답 수 합계](../results/figures/E1a/correct.png)

## 프레임별 측정값

검출 / 유효는 검출점 수와 유효 기술자 수다. 각 그림에서 위는 Harris, 아래는 SIFT다. 민트색은 Inlier 또는 정답, 분홍색은 Outlier 또는 오답이다. 숫자는 전체를 집계했으며 가독성을 위해 각 검출기에서 판정별로 최대 24개와 10개의 선을 seed 0으로 추출했다. 오른쪽 축소본은 화면에서만 왼쪽과 같은 크기로 표시했다.

### 인접 프레임

|프레임|검출기|원본 검출 / 유효|대상 검출 / 유효|매칭|Inlier|Inlier Ratio|검증점 평균 오차 (px)|그림|
|---|---|---:|---:|---:|---:|---:|---:|---|
|0→1|Harris|2936 / 2878|2585 / 2545|355|266|74.93%|8.23|[보기](../results/figures/E1a/adjacent_0-1.jpg)|
|0→1|SIFT|2937 / 2883|2624 / 2559|382|170|44.50%|9.03|[보기](../results/figures/E1a/adjacent_0-1.jpg)|
|1→2|Harris|2585 / 2545|1716 / 1634|223|79|35.43%|7.81|[보기](../results/figures/E1a/adjacent_1-2.jpg)|
|1→2|SIFT|2624 / 2559|2361 / 2298|285|81|28.42%|7.00|[보기](../results/figures/E1a/adjacent_1-2.jpg)|
|2→3|Harris|1716 / 1634|1300 / 1244|453|230|50.77%|6.11|[보기](../results/figures/E1a/adjacent_2-3.jpg)|
|2→3|SIFT|2361 / 2298|2028 / 1971|576|237|41.15%|5.23|[보기](../results/figures/E1a/adjacent_2-3.jpg)|

### 1.5배 축소 · 853×480

|프레임|검출기|원본 검출 / 유효|대상 검출 / 유효|매칭|정답|Precision|그림|
|---|---|---:|---:|---:|---:|---:|---|
|0|Harris|2936 / 2878|1218 / 1186|73|26|35.62%|[보기](../results/figures/E1a/scale_1.5x_f0.jpg)|
|0|SIFT|2937 / 2883|1118 / 1092|170|43|25.29%|[보기](../results/figures/E1a/scale_1.5x_f0.jpg)|
|1|Harris|2585 / 2545|934 / 914|80|41|51.25%|[보기](../results/figures/E1a/scale_1.5x_f1.jpg)|
|1|SIFT|2624 / 2559|1069 / 1028|224|37|16.52%|[보기](../results/figures/E1a/scale_1.5x_f1.jpg)|
|2|Harris|1716 / 1634|620 / 590|82|32|39.02%|[보기](../results/figures/E1a/scale_1.5x_f2.jpg)|
|2|SIFT|2361 / 2298|1049 / 992|195|57|29.23%|[보기](../results/figures/E1a/scale_1.5x_f2.jpg)|
|3|Harris|1300 / 1244|551 / 531|78|29|37.18%|[보기](../results/figures/E1a/scale_1.5x_f3.jpg)|
|3|SIFT|2028 / 1971|933 / 897|192|42|21.88%|[보기](../results/figures/E1a/scale_1.5x_f3.jpg)|

### 2배 축소 · 640×360

|프레임|검출기|원본 검출 / 유효|대상 검출 / 유효|매칭|정답|Precision|그림|
|---|---|---:|---:|---:|---:|---:|---|
|0|Harris|2936 / 2878|627 / 612|41|9|21.95%|[보기](../results/figures/E1a/scale_2x_f0.jpg)|
|0|SIFT|2937 / 2883|586 / 558|512|365|71.29%|[보기](../results/figures/E1a/scale_2x_f0.jpg)|
|1|Harris|2585 / 2545|501 / 482|39|7|17.95%|[보기](../results/figures/E1a/scale_2x_f1.jpg)|
|1|SIFT|2624 / 2559|630 / 602|547|392|71.66%|[보기](../results/figures/E1a/scale_2x_f1.jpg)|
|2|Harris|1716 / 1634|426 / 397|35|7|20.00%|[보기](../results/figures/E1a/scale_2x_f2.jpg)|
|2|SIFT|2361 / 2298|608 / 568|467|337|72.16%|[보기](../results/figures/E1a/scale_2x_f2.jpg)|
|3|Harris|1300 / 1244|361 / 354|38|8|21.05%|[보기](../results/figures/E1a/scale_2x_f3.jpg)|
|3|SIFT|2028 / 1971|569 / 539|471|326|69.21%|[보기](../results/figures/E1a/scale_2x_f3.jpg)|

### 3배 축소 · 427×240

|프레임|검출기|원본 검출 / 유효|대상 검출 / 유효|매칭|정답|Precision|그림|
|---|---|---:|---:|---:|---:|---:|---|
|0|Harris|2936 / 2878|266 / 258|26|1|3.85%|[보기](../results/figures/E1a/scale_3x_f0.jpg)|
|0|SIFT|2937 / 2883|294 / 277|219|30|13.70%|[보기](../results/figures/E1a/scale_3x_f0.jpg)|
|1|Harris|2585 / 2545|241 / 225|32|1|3.13%|[보기](../results/figures/E1a/scale_3x_f1.jpg)|
|1|SIFT|2624 / 2559|346 / 319|222|27|12.16%|[보기](../results/figures/E1a/scale_3x_f1.jpg)|
|2|Harris|1716 / 1634|192 / 179|21|1|4.76%|[보기](../results/figures/E1a/scale_3x_f2.jpg)|
|2|SIFT|2361 / 2298|312 / 289|171|20|11.70%|[보기](../results/figures/E1a/scale_3x_f2.jpg)|
|3|Harris|1300 / 1244|187 / 183|21|3|14.29%|[보기](../results/figures/E1a/scale_3x_f3.jpg)|
|3|SIFT|2028 / 1971|297 / 271|152|18|11.84%|[보기](../results/figures/E1a/scale_3x_f3.jpg)|

## 사전 예측과 실제 관찰

- 인접 1→2와 2→3은 예측대로 SIFT의 Inlier가 각각 2개와 7개 더 많았다. 0→1에서는 Harris가 96개 더 많아 전체 합계도 Harris가 87개 앞섰다. Inlier 비율은 세 쌍 모두 Harris가 높았고, 15개 수동점 평균 오차는 SIFT가 약 0.30 px 작았다.
- 0→1에서 검증점 4번의 오차는 Harris 26.73 px, SIFT 26.82 px였다. 반면 1번과 3번 오차는 두 모델 모두 1 px 미만이었다. 평균값만으로 각 지점의 상태를 판단하기 어렵다.
- 축소 배율마다 SIFT 정답 합계가 많았다. 1.5배의 Frame 1은 Harris 41개, SIFT 37개였다. 1.5배의 Precision은 네 프레임 모두 Harris가 높았다.
- 2배에서 3배로 넘어갈 때 두 검출기 모두 정답 수와 Precision이 낮아졌다. 정답 수의 SIFT/Harris 비는 1.40 → 45.81 → 15.83배, 절대 차이는 51 → 1389 → 89개였다. 축소 배율과 함께 상대 우위가 계속 커지지는 않았다. 3배에서는 Harris 정답이 6개여서 비율 해석에 주의가 필요하다.
- SIFT 정답 중 원본 옥타브 번호가 축소본보다 정확히 1 큰 경우는 배율별로 142/179, 1417/1420, 23/95였다. 구현에서 옥타브가 한 단계 바뀌면 격자 간격이 두 배가 된다. 이 관찰만으로 2배의 성능 차이가 옥타브 간격 때문에 생겼다고 단정할 수 없다.

![인접 0→1](../results/figures/E1a/adjacent_0-1.jpg)
![Frame 0의 2배 축소](../results/figures/E1a/scale_2x_f0.jpg)
