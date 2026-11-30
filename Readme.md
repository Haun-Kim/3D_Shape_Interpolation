# 3차원 모델 형태 보간

정점 대응 관계가 주어진 두 3차원 모델 사이의 중간 형태를 계산하는 Python 모듈입니다.
현재 버전은 **1.0.1**입니다. 입력 두 모델은 다음 전제를 만족해야 합니다.

- 정점 순서와 삼각형 연결 구조가 같습니다(정점 대응 관계가 주어짐).
- 두 모델의 전체 방향이 정렬되어 있습니다. 몸 전체가 180°에 가깝게 돌아간 쌍은 삼각형마다
  회전 방향이 갈려 중간 형태가 비틀립니다. 정렬되지 않은 입력은 `--align`으로 맞춥니다.

- **전역 보간:** 삼각형마다 원본에서 목표로 가는 변형을 회전과 늘어남으로 나누어 보간하고,
  Poisson 방정식을 풀어 중간 모델의 정점 좌표를 복원합니다(Xu et al., "Poisson Shape Interpolation", 2005).
- **지역 보간:** 정점별 가중치로 영역을 정하고, 가중치 0인 정점은 고정한 채 영역 안만 보간합니다.
  필요하면 handle 정점의 목표 위치를 직접 지정합니다.

선형계 풀이에는 CHOLMOD(scikit-sparse)를 쓰고, 설치되어 있지 않으면 SciPy를 씁니다.

## 설치

```bash
conda env create -f environment.yml
conda activate shapeinterp
```

## 전역 보간

```bash
python -m meshinterp \
  --source examples/source.obj \
  --target examples/target.obj \
  --out out/example --frames 21
```

`out/example/`에 GIF(`animation.gif`), OBJ 프레임 시퀀스, `report.json`을 저장합니다.
입력 형식은 OFF, OBJ, PLY입니다. 계산·저장·렌더링 시간은 터미널과 `report.json`의
`timings_seconds`에서 확인합니다. `--figure`를 붙이면 프레임 그림(`filmstrip.png`)도 저장합니다.

`--align`을 붙이면 보간 전에 목표 모델을 원본에 강체 정렬합니다. 대응하는 정점끼리의 거리 제곱합이
가장 작아지는 회전과 평행이동을 구해(Kabsch 방법) 목표 모델에 적용합니다. 모양은 바뀌지 않습니다.
적용한 회전 각과 변환은 `report.json`의 `alignment`에 기록합니다. 지역 보간에서도 쓸 수 있으며,
저장한 영역 파일의 handle 목표 위치도 같이 옮깁니다.

## 지역 보간

먼저 편집 창에서 영역과 handle을 선택하고 저장합니다. 편집 창에는 polyscope와 디스플레이가 필요합니다.
아래 예의 말 모델은 `python accredited_test/prepare_data.py`로 내려받을 수 있습니다.

```bash
python -m meshinterp.editing.cli \
  --source data/TOSCA/off/horse0.off \
  --target data/TOSCA/off/horse5.off \
  --selection selections/horse_region.json
```

`Paint ROI`로 영역을 칠하고 필요하면 handle을 지정한 뒤 `Save and close`를 누릅니다.
저장한 파일로 전역 보간과 같은 방식으로 결과를 만듭니다.

```bash
python -m meshinterp \
  --source data/TOSCA/off/horse0.off \
  --target data/TOSCA/off/horse5.off \
  --region-file selections/horse_region.json \
  --out out/horse_local --frames 21 --figure
```

편집 창 없이 영역을 정하는 방법도 있습니다.

- `--region-mask 파일`: 정점마다 0~1 가중치를 한 줄씩 적은 텍스트 파일(예: `examples/region_weights.txt`)
- `--region-axis x|y|z --region-range 시작 끝`: 원본 모델의 축 방향 위치로 가중치를 만듭니다

## Python에서 사용

```python
from meshinterp import LocalShapeInterpolator, ShapeInterpolator, align_target
from meshinterp.io import load_mesh

V0, F = load_mesh("examples/source.obj")
V1, _ = load_mesh("examples/target.obj")
V1, alignment = align_target(V0, V1)  # 필요할 때: 목표를 원본에 강체 정렬
interpolator = ShapeInterpolator(V0, V1, F)
middle = interpolator(0.5)            # t = 0.5의 정점 좌표
frames = interpolator.sequence(21)    # t = 0, 0.05, ..., 1
```

`LocalShapeInterpolator(V0, V1, F, weights, handle_vertices, handle_targets)`는 같은 방식으로 지역 보간을 계산합니다.

## 시험 스크립트 B

공인 시험 항목 "3차원 모델 형태 보간 속도"를 실행하는 스크립트와 실행 환경은
[accredited_test/](accredited_test/README.md)에 있습니다.

```bash
bash accredited_test/run_test_b.sh
```

## 구성

```text
meshinterp/
  interpolation/   전역·지역 보간 계산 (변형 분해와 보간, 그래디언트 연산자, Poisson 복원)
  editing/         지역 보간 영역·handle 선택과 편집 창
  visualization/   GIF와 프레임 그림 렌더링
  io/              모델 파일 읽기와 OBJ 저장
  alignment.py     목표 모델을 원본에 맞추는 강체 정렬 (--align)
  models.py, pipeline.py, outputs.py, reporting.py, metrics.py
                   입력·설정, 실행 흐름, 결과 저장, report.json
  cli.py           명령행 실행
accredited_test/   시험 스크립트 B, 시험 조건, 데이터 준비, Docker 실행 환경
examples/          작은 예제 모델 쌍과 지역 보간 영역 예제
selections/        편집 창에서 저장한 영역 예제(말 모델)
```
