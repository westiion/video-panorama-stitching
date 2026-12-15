# Video Panorama Stitching

스마트폰 영상의 인접 프레임을 NumPy로 정합하고 한 장의 평면 파노라마로 합친다.

## 실행

Python 3.10 이상에서 저장소 루트를 기준으로 실행한다. 이미 추출한 프레임이 있다면 추출 명령을 건너뛴다. 제공 스크립트는 출력 폴더의 이전 프레임을 교체한다.

```bash
python -m pip install -r requirements.txt
python extract_frames.py data/videos/set1.mp4 -o data/frames/set1
python extract_frames.py data/videos/set2.mp4 --set 2 -o data/frames/set2
python main.py --set 1
python main.py --set 2
```

성공 시 results/panoramas/set1.jpg 또는 set2.jpg를 덮어쓴다. 실패 시 이전 결과가 남을 수 있다. 프레임별 특징점 수, 매칭 수, inlier 수와 H는 터미널에서 확인한다. 실패 기록을 보관하려면 PowerShell에서 `python main.py --set 2 *> logs/set2.txt`로 실행한다.

## 파라미터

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

## 함수와 좌표

run_pipeline은 BGR uint8 배열 목록을 받아 float32 파노라마와 bool 마스크를 반환한다. detector_params 딕셔너리로 검출 설정을 전달하고 descriptor 인자로 기본 describe와 동일한 인터페이스의 함수를 지정할 수 있다.

observe(stage, index, data) 콜백으로 필요한 중간값을 수집한다. features는 검출점, 유효점, 기술자 순서이며 좌표가 필요하면 유효점의 앞 두 열을 사용한다. matches는 유효점 인덱스 쌍이다. model은 sample_H, sample_mask, sample_errors, best_iteration 및 최종 H, mask, errors를 담는다. best_iteration은 최고 표본이 나온 반복 번호이며 실제 반복은 지정 횟수만큼 수행한다. transforms는 기준 좌표 변환 목록, canvas는 크기와 평행 이동, warp는 영상과 마스크, alpha는 누적 영상의 가중치다. E5에서 inverse 마스크와 forward 마스크의 차집합으로 내부 hole을 구하고 forward_warp(return_counts=True)의 counts > 1로 중복 기여를 찾을 수 있다.
