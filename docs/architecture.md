# 형태 보간 모듈의 구조와 확장 위치

## 설계 기준

수치 알고리즘, 입력 데이터셋, 결과 저장을 분리합니다. 계산 함수가 argparse,
Windows 경로, GIF 저장 여부를 알 필요가 없도록 구성했습니다. 기존 수치식과
솔버는 유지했고 실행 코드는 모두 `meshinterp/` 안에 모았습니다.

```mermaid
flowchart LR
    A[OBJ / OFF / PLY] --> I[io + validation]
    D[TOSCA / FAUST / D-FAUST] --> DA[datasets 어댑터]
    R[연구용 정합] --> P[MeshPair]
    I --> P
    DA --> P
    P --> C[interpolate_pair]
    C --> G[gradients: 회전·신축 보간]
    G --> S[poisson: 정점 복원]
    S --> V[InterpolationResult]
    V --> E[outputs: OBJ / GIF / 프레임 그림]
    V --> M[metrics + reporting]
```

`MeshPair`는 source, target, faces와 선택적인 정답 시퀀스를 전달합니다. 대응이
추정된 입력의 target은 원본 타겟의 공통 연결성 근사일 수 있으므로, 향후 정합
모듈을 연결할 때는 정합·재표본화 오차를 보간 오차와 별도로 다뤄야 합니다.

## 디렉터리와 책임

| 위치 | 책임 | 의존하지 않는 부분 |
|---|---|---|
| `meshinterp/models.py` | 공통 입력·설정·결과 자료형 | CLI 인자 구성 |
| `meshinterp/validation.py` | 좌표·면·공통 연결성 검증 | 솔버·렌더러 |
| `meshinterp/io/` | 파일 형식 읽기·쓰기 | 보간 알고리즘 |
| `meshinterp/datasets/` | 제공된 대응/합성 데이터 읽기 | 보간과 저장 |
| `meshinterp/interpolation/gradients.py` | 변형 그래디언트·극분해·회전 보간 | 데이터셋·CLI |
| `meshinterp/interpolation/operators.py` | 그래디언트·면적 가중 연산자 | 출력 형식 |
| `meshinterp/interpolation/poisson.py` | 희소 시스템 인수분해·정점 복원 | 입력 파일 경로 |
| `meshinterp/interpolation/global_shape.py` | 전역 보간 수치 API | GIF·데이터셋 |
| `meshinterp/pipeline.py` | 계산과 출력의 조합 | 데이터셋별 분기 |
| `meshinterp/outputs.py` | OBJ·GIF·프레임 그림 저장 | 입력 어댑터 |
| `meshinterp/reporting.py`, `metrics.py` | 실행 정보와 수치 지표 | 사용자 인터페이스 |
| `meshinterp/visualization/` | 카메라·래스터라이저·그림·애니메이션 | 솔버 |
| `meshinterp/experiments/` | 데이터셋 선택·평가·실험 데모 | 등록용 핵심의 필수 경로 아님 |
| `meshinterp/correspondence/` | 연구용 마커·ARAP 정합 | 전역 보간에서 자동 호출하지 않음 |

## 호출 예

파일 시스템 없이 이미 주어진 배열을 보간할 때:

```python
from meshinterp import MeshPair, InterpolationConfig, interpolate_pair

pair = MeshPair(V0, V1, F)
result = interpolate_pair(pair, InterpolationConfig(frames=21))
frames = result.frames
```

파일로 저장하는 부분은 별도 호출할 수 있습니다.

```python
from pathlib import Path
from meshinterp import OutputConfig
from meshinterp.outputs import export_result
from meshinterp.reporting import build_report, save_report

options = OutputConfig(directory=Path('out/custom'), save_figure=True)
export_result(pair, result, options)
save_report(build_report(pair, result, options), options.path)
```

일반 실행에서는 이를 감싼 `run_pipeline`을 사용합니다. GUI/서버에 연결할 때도
CLI를 호출하는 대신 `interpolate_pair` 또는 `run_pipeline`을 사용하면 됩니다.
`progress` 콜백을 전달하거나 `None`으로 두어 진행 메시지를 제어할 수 있습니다.

## 계획서 기능과의 연결

| 기능 | 현재 상태 | 확장 위치 |
|---|---|---|
| 제공된 대응에 대한 전역 보간 | 구현·검증 | `interpolation/` |
| 데이터 입출력 및 외부 프레임워크 연결 | 공통 자료형/API 준비 | `models.py`, `io/`, `pipeline.py` |
| 지역 보간 | 정점 가중치 ROI 시범 구현·검증 | `interpolation/local_shape.py`; 영역 밖 정점 고정 |
| 소수 마커 기반 대응 추정 | 연구용 기존 정합 코드 | `correspondence/`와 `experiments/registration_inputs.py` |
| 대응정보 없이 완전 자동 대응 | 아직 미구현 | 향후 대응 추정 결과를 MeshPair로 변환하는 어댑터 추가 |

지역 보간은 `LocalShapeInterpolator`로 분리합니다. 정점 가중치를 면별 전이 상태로
바꾸고, `PoissonReconstructor`의 다중 Dirichlet 제약으로 가중치 0인 영역을 고정합니다.
입력 조건·끝점 해석·실행 예제는 [지역 보간 설명](local_interpolation.md)에 있습니다.
ROI 브러시·handle 좌표 편집 UI는 `editing/`에 있습니다. 일반적인 경계 왜곡·부피·충돌 보장은 미구현입니다.

자동 대응을 추가할 때는 dense 대응/소수 마커/마커 없음의 조건을 구분합니다.
대응 추정, 공통 연결성 구성, 보간을 각각 평가하고 계산 시간을 분리합니다.
기존 정합 코드의 존재나 ROI 시범 기능만으로 완전 자동 대응 또는 계획서 전체 완료를 주장하지 않습니다.

## 실행 경로와 등록 범위

- `python -m meshinterp`, `mesh-interpolate`는 같은 파일 입력 파이프라인입니다.
- 데이터셋 데모는 `python -m meshinterp.experiments.cli`로 실행합니다.
- 수치 API는 `from meshinterp import ShapeInterpolator`로 가져옵니다.
- 수동 마커 도구는 `python -m meshinterp.correspondence.cli`로 실행합니다.
- 최상위 Python 호환 파일은 제거했으며 테스트와 설치 설정도 패키지를 직접 사용합니다.
- `/mnt/d/dataset` 하드코딩을 없애고 `--data-root`를 사용합니다. 기본값은 프로젝트 `data/`입니다.
- 등록 소스에는 코어 패키지를 넣고, 연구용 정합·데모와 외부 데이터는 제외합니다.
- 현재 복제물은 v1.0.1로 구분하며, 구버전 생성 묶음은 정리했습니다.

리팩토링 전후의 합성·Horse·Centaur 5프레임 좌표 비교는
`docs/registration/evidence/refactor_parity.json`에 기록합니다. 알고리즘 신규성이나
기능 추가를 주장하는 버전 변경이 아닙니다.
