# 3차원 모델 형태 보간 모듈 v1.0.1

대응관계가 주어진 단일 연결 삼각형 mesh 쌍의 **전역 형태 보간** 프로그램입니다.
기존 v1.0.0의 수치식을 유지하면서 `meshinterp` 패키지로 모듈화했습니다.

## 설치와 실행

검증 환경은 Python 3.12 / Linux x86-64입니다. GPU와 디스플레이는 필요 없습니다.

```bash
python -m pip install -r requirements.txt
python -m meshinterp --source examples/source.obj --target examples/target.obj \
  --out out/example --frames 21 --fps 12 --figure
```

기존 작업공간에서는 먼저 `conda activate shapeinterp`를 실행합니다.
패키지로 설치하면 다른 디렉터리에서도 명령행 도구를 사용할 수 있습니다.

```bash
python -m pip install .
mesh-interpolate --source /path/source.off --target /path/target.off --out out/result
```

TOSCA가 있는 작업공간의 실행 예:

```bash
python -m meshinterp --source data/TOSCA/off/horse0.off \
  --target data/TOSCA/off/horse5.off --out out/release_horse --frames 21
```

외부 TOSCA는 소스 복제물 ZIP에 포함하지 않습니다. `examples/`는 자체 합성 입력입니다.

지역 보간은 먼저 편집 창에서 영역을 선택하고 `Save and close`로 저장합니다.

```bash
python -m meshinterp.editing.cli --source data/TOSCA/off/horse0.off \
  --target data/TOSCA/off/horse5.off --selection selections/horse_region.json
```

이후 저장 파일로 전역 보간과 같은 출력 파이프라인을 실행합니다.

```bash
python -m meshinterp --source data/TOSCA/off/horse0.off \
  --target data/TOSCA/off/horse5.off --region-file selections/horse_region.json \
  --out out/horse_local --frames 21 --figure
```

선택 파일은 같은 입력 쌍에 사용합니다. 같은 편집 명령으로 다시 열면 선택을 이어서
수정할 수 있습니다. 미리보기·handle·좌표축 선택 옵션은
[지역 보간 설명](local_interpolation.md)에 있습니다.

## 출력과 옵션

| 파일 | 내용 |
|---|---|
| `animation.gif` | 회전 보간의 왕복 반복 애니메이션 |
| `rotation/rot_000.obj`부터 | 회전·신축 보간 시퀀스 |
| `input/source.obj`, `target.obj` | 입력 쌍 |
| `filmstrip.png` | `--figure`를 지정하면 생성하는 보간 프레임 그림 |
| `report.json` | 버전, 입력 해시, 규모, 솔버, 시간, 끝점 오차와 면적비 |

`rotation/`은 삼각형별 회전·신축을 보간하고 Poisson 복원으로 정점을 구한
본 결과입니다. 이름이 rotation이어도 회전만 수행하는 것은 아닙니다.
기본 `animation.gif`는 `rotation/`과 같은 보간 프레임을 보여줍니다.

GIF와 프레임 그림은 카메라를 따라가는 주광·정면 보조광과 밝은 주변광을 사용합니다.
뷰를 바꿔도 보이는 면이 검게 묻히지 않도록 하면서 표면의 굴곡을 음영으로 표시합니다.

`--frames`는 양 끝을 포함한 프레임 수(최소 2)입니다. `--no-gif`, `--no-obj`로
출력을 선택하고, `--gif-size`, `--fps`, `--view`, `--up-axis`로 렌더링을 조정합니다.
각 실행마다 별도 `--out`을 사용하면 결과를 구분할 수 있습니다. 같은 파일명은
덮어쓰며, 이전 실행에서 남은 다른 프레임 파일을 자동 삭제하지 않습니다.

전역·지역 모두 터미널과 `report.json`의 `timings_seconds`에 시간을 기록합니다.

| 항목 | 측정 범위 |
|---|---|
| `load_and_validate` | 입력 로딩·검증과 지역 영역 준비 |
| `setup` | 변형 계산과 Poisson 시스템 초기화·인수분해 |
| `sequence` | 모든 보간 프레임 계산 |
| `compute_total` | `setup + sequence`; 저장·렌더링 제외 |
| `obj_export` | OBJ와 지역 설정 파일 저장 |
| `render_and_encode` | GIF와 프레임 그림 생성 |
| `report_analysis` | 보고서의 해시·오차·면적비 계산 |
| `total` | 입력 준비부터 보고서 분석까지의 실제 경과 시간 |

단위는 초입니다. `total`은 Python 시작·모듈 import와 마지막 보고서 JSON 쓰기를
제외합니다. 계산 속도 비교에는 동일한 입력·프레임 수의 `compute_total`을 사용합니다.

## 데이터셋 데모

이 절은 전체 작업공간과 검토용 묶음의 연구용 데모입니다. 제출용 소스 ZIP에는
연구용 데모를 포함하지 않습니다. 모든 명령은 프로젝트 루트에서 실행합니다.

`meshinterp.experiments.cli`에서 옵션으로 데이터셋과 포즈 쌍을 선택합니다.

```bash
# TOSCA raw/.vert/.tri를 사용하는 기존 데모
python -m meshinterp.experiments.cli --source tosca --view diag --no-strip --out out/tosca_horse

# 다른 포즈 쌍
python -m meshinterp.experiments.cli --source tosca --tosca-a centaur0 --tosca-b centaur3 \
  --view diag --no-strip --out out/tosca_centaur

# 합성 원통 굽힘
python -m meshinterp.experiments.cli --synthetic bend --no-strip --out out/bend

# FAUST / D-FAUST는 보유한 데이터의 루트를 명시
python -m meshinterp.experiments.cli --source faust --data-root /path/to/datasets --subject 0 --pose-a 0 --pose-b 3
python -m meshinterp.experiments.cli --source dfaust --data-root /path/to/datasets --list
python -m meshinterp.experiments.cli --source dfaust --data-root /path/to/datasets \
  --seq 50004_running_on_spot --frame-a 0 --frame-b 30 --no-strip
```

`--data-root` 기본값은 현재 프로젝트의 `data/`입니다. 기존 `/mnt/d/dataset` 상수는
없앴으며 그 경로를 사용하려면 `--data-root /mnt/d/dataset`을 지정합니다.
TOSCA raw 파일 위치는 `--tosca-root /path/to/TOSCA/raw`로 바꿉니다.
D-FAUST의 기본 성별은 `f`이며 `--gender m`으로 선택할 수 있습니다.

데이터 디렉터리는 다음과 같습니다.

```text
datasets/
├── MPI-FAUST/training/registrations/tr_reg_000.ply ...
└── DFAUST/registrations_f.hdf5, registrations_m.hdf5
```

FAUST는 원시 `scans/` 대신 공통 연결성이 있는 `registrations/`를 사용합니다.
`--no-strip`은 필름스트립 PNG만 끄며 GIF는 생성합니다. `--no-gif`로 GIF도 끌 수 있습니다.
설치 후 다른 디렉터리에서 연구용 데모를 실행하려면
`python -m meshinterp.experiments.cli ...`를 사용하고 데이터 경로를 명시합니다.

## Python API

```python
from pathlib import Path
from meshinterp import (
    MeshPair, ShapeInterpolator, InterpolationConfig, OutputConfig,
    interpolate_pair, run_pipeline,
)

pair = MeshPair.from_files('examples/source.obj', 'examples/target.obj')
result = interpolate_pair(pair, InterpolationConfig(frames=21))  # 파일 저장 없음
Vhalf = result.interpolator(0.5)

result, report = run_pipeline(
    pair, InterpolationConfig(frames=21),
    OutputConfig(directory=Path('out/api')),
)

# 이미 배열이 있는 경우: 기존의 간단한 수치 API도 유지
interp = ShapeInterpolator(pair.source, pair.target, pair.faces)
Vhalf = interp(0.5)
```

`MeshPair`가 입력 어댑터와 보간기 사이의 공통 자료형입니다. `InterpolationConfig`는
계산, `OutputConfig`는 저장·시각화 설정이며 `InterpolationResult`는 보간기·프레임·
측정값을 담습니다. 의존성 및 확장 위치는 [구조 설명](architecture.md)에 있습니다.

## 조건과 한계

정점 i의 의미적 대응은 입력 전제입니다. 프로그램은 정점 수와 삼각형 집합을
검사합니다. 단일 연결 성분·유한 좌표·비퇴화 삼각형을 지원하며 잘못된 입력은
오류로 처리합니다. OBJ / OFF / PLY는 필수 의존성인 trimesh로 읽으며,
`process=False`, `maintain_order=True`로 정점 번호를 유지합니다. 여러 geometry로
분리된 입력은 정점 번호가 달라질 수 있어 거부합니다. scikit-sparse 가속기가 없으면 SciPy 희소 LU 솔버를 사용합니다.

새로운 보간 알고리즘을 제안한 것이 아니라 기존 연구 기반 구현입니다.
큰 회전에서는 회전 로그 주분기 문제가 있을 수 있고, 자가교차·충돌 회피·부피 보존을
보장하지 않습니다. 자동 대응 탐색·비강체 정합·서로 다른 위상 사이의 보간은
등록 범위에 포함하지 않습니다. 정점 가중치와 고정 영역을 사용하는 지역 보간은
[별도 시범 기능](local_interpolation.md)으로 추가했으며 계획서 전체 완료를 뜻하지 않습니다.

## 구성 및 검증

등록 프로그램은 `meshinterp`의 입력·검증·수치 계산·파이프라인·출력 모듈을 합한
하나의 기능 모듈입니다. Python 파일 수가 등록 건수를 의미하지 않습니다.
실행에 필요한 프로젝트 코드는 모두 `meshinterp/`에 있습니다. 패키지 폴더를 따로
복사해도 의존성 설치 후 실행할 수 있습니다. 파일 입력은 `python -m meshinterp`,
Python import는 `from meshinterp import ShapeInterpolator`처럼 패키지 경로를 사용합니다.
설치·배포에는 루트의 `pyproject.toml`이, 예제와 데이터셋 실행에는 해당 입력 파일이 필요합니다.

```bash
python -m pip install pytest
python -m pytest -q --disable-warnings
```

전체 작업공간에는 코어/API 테스트와 데이터셋 데모 테스트가 있습니다.
소스 복제물 ZIP에는 등록 범위에 맞는 코어/API 테스트만 포함합니다. 연구용
`meshinterp/experiments/`, `meshinterp/correspondence/`는 전체 검토 묶음과 작업공간에 유지하며
제출용 소스 ZIP에는 포함하지 않습니다.

등록 자료, 해시 및 실제 측정값은 `docs/registration/`의 별도 검토 묶음에 있습니다.
문서와 최신 등록 자료는 `docs/registration/`에 모으며, 구버전 생성 ZIP은 정리했습니다.
참고 연구와 외부 자료는 [외부 기술 및 자료 고지](third_party_notices.md)에 기록합니다.

## 개발 스타일

포맷·정적 검사와 예외 처리 원칙은 [개발 가이드](development.md)에 정리했습니다.

```bash
python -m pip install '.[dev]'
ruff format meshinterp tests tools
ruff check meshinterp tests tools
```
