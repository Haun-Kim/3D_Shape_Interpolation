# 3차원 모델 형태 보간

정점 대응 관계가 주어진 두 3차원 모델 사이의 중간 형태를 계산하는 Python 모듈입니다.
두 모델은 정점 순서와 삼각형 연결 구조가 같아야 합니다.

삼각형마다 원본에서 목표로 가는 변형을 회전과 늘어남으로 나누어 보간하고, Poisson 방정식을 풀어
중간 모델의 정점 좌표를 복원합니다(Xu et al., "Poisson Shape Interpolation", 2005).
선형계 풀이에는 CHOLMOD(scikit-sparse)를 쓰고, 설치되어 있지 않으면 SciPy를 씁니다.

## 설치

```bash
conda env create -f environment.yml
conda activate shapeinterp
```

## 실행

```bash
python -m meshinterp --source examples/source.obj --target examples/target.obj \
  --out out/example --frames 21
```

t = 0부터 1까지 같은 간격의 21개 프레임을 `out/example/frame_000.obj` ~ `frame_020.obj`로 저장하고,
보간 계산 시간을 출력합니다. 입력 형식은 OFF, OBJ, PLY입니다.

Python에서는 다음과 같이 씁니다.

```python
from meshinterp import ShapeInterpolator
from meshinterp.io import load_mesh

V0, F = load_mesh("examples/source.obj")
V1, _ = load_mesh("examples/target.obj")
interpolator = ShapeInterpolator(V0, V1, F)
middle = interpolator(0.5)            # t = 0.5의 정점 좌표
frames = interpolator.sequence(21)    # t = 0, 0.05, ..., 1
```

## 시험 스크립트 B

공인 시험 항목 "3차원 모델 형태 보간 속도"를 실행하는 스크립트와 실행 환경은
[accredited_test/](accredited_test/README.md)에 있습니다.

```bash
bash accredited_test/run_test_b.sh
```

## 구성

```text
meshinterp/
  interpolation/   형태 보간 계산 (변형 분해와 보간, 그래디언트 연산자, Poisson 복원)
  io/              모델 파일 읽기와 OBJ 저장
  validation.py    입력 모델과 대응 관계 확인
  cli.py           명령행 실행
accredited_test/   시험 스크립트 B, 시험 조건, 데이터 준비, Docker 실행 환경
examples/          작은 예제 모델 쌍
tests/             자동 테스트
```

## 자동 테스트

```bash
python -m pytest -q
```

`tests/`의 자동 테스트는 시험 실행에는 필요하지 않습니다. 코드를 고친 뒤 다음을 확인하는 데 씁니다.

- 그래디언트 연산자와 Poisson 복원이 수학적으로 맞는지
- 보간 결과의 양 끝이 입력 모델과 같은지
- 시험 스크립트 B가 기준 초과, 해시 불일치, 잘못된 결과를 제대로 판정하는지
