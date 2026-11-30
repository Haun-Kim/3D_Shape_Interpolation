# ROI를 지정한 지역 형태 보간

Poisson Shape Interpolation의 4.2절은 영역별 전이 상태를 바꾸는 지역 보간을 다룹니다.
현재 구현은 기존 회전·신축 보간에 **정점 가중치와 고정 영역 제약**을 추가한 시범
구현입니다. 논문 전체의 재현이나 계획서의 모든 지역 보간 기능 완료를 뜻하지 않습니다.

참고: [Xu et al., Poisson Shape Interpolation, Section 4.2](https://www.ljll.fr/~frey/papers/morphing/Xu%20D.%2C%20Poisson%20shape%20interpolation.pdf)

## 1. 편집 창에서 영역을 선택하고 저장

먼저 편집 창에서 영역과 handle을 설정합니다. 설정 파일은 결과 폴더와 별개로
`selections/`에 보관합니다. Polyscope 2.6 이상과 디스플레이(WSLg/X11)가 필요하며,
별도 설치 환경에서는 `python -m pip install '.[ui]'`로 선택 의존성을 설치합니다.

```bash
conda activate shapeinterp
python -m meshinterp.editing.cli \
  --source data/TOSCA/off/horse0.off \
  --target data/TOSCA/off/horse5.off \
  --selection selections/horse_region.json
```

왼쪽 보라색 Source에서 정점을 클릭해 편집합니다. 보라색은 고정 영역,
노란색은 큰 가중치이며 중간 색은 완충 구간입니다. 오른쪽 흰색 Preview는
선택 사항인 미리보기입니다.

1. **Paint ROI**: 정점을 한 번씩 클릭하면 표면 거리 기반 브러시로 주변을 칠합니다.
   `Brush radius`, `Paint weight`로 크기와 가중치를 조정합니다. 고정 영역도 남겨둡니다.
2. **Erase ROI**: 영역을 지웁니다. 가중치 0이 된 정점은 고정됩니다.
3. **Add/select handle**: 필요하면 칠한 영역 안의 정점을 고릅니다. 기본 목표는 타겟 mesh의
   대응 정점 위치이며, `Handle target`에서 x/y/z 좌표를 직접 바꿀 수 있습니다.
4. 필요하면 **Build preview**를 누른 뒤 **Time** 슬라이더로 결과를 확인합니다.
5. **Save and close**로 설정을 저장하고 창을 닫습니다.
   **Save selection**은 창을 유지한 채 현재 설정만 저장합니다.

편집기는 영역·handle 설정과 미리보기를 담당하며, GIF나 OBJ를 생성하지 않습니다.
미리보기 계산 없이 바로 저장해도 됩니다. 저장 전에 창을 닫으면 변경 내용은 저장되지 않습니다.

`Smooth active region`은 칠한 영역 안에서만 가중치를 평활화합니다.
`Undo`는 최근 20번의 변경을 되돌립니다. 드래그는 화면을 회전하며 브러시는 클릭으로
적용합니다. 자동 의미 분할이나 3D gizmo 드래그 기능은 제공하지 않습니다.

같은 명령을 다시 실행하면 기존 `--selection` 파일을 읽어 이어서 편집합니다.
처음부터 새로 선택하려면 다른 파일명을 사용합니다.

## 2. 저장한 설정으로 결과 생성

편집할 때와 동일한 입력 쌍을 사용하고 `--region-file`에 저장 파일을 지정합니다.
이 단계는 편집 창 없이 전역 보간과 같은 출력 파이프라인을 실행합니다.

```bash
python -m meshinterp \
  --source data/TOSCA/off/horse0.off \
  --target data/TOSCA/off/horse5.off \
  --region-file selections/horse_region.json \
  --out out/horse_local --frames 21 --figure
```

`animation.gif`, `rotation/`, `filmstrip.png`, `region_weights.txt`, `region.json`, `report.json`이 생성됩니다.
`--figure`는 프레임 그림을 추가합니다. JSON은 정점 가중치, handle 목표 좌표와 입력 쌍의
geometry 해시를 담습니다. 다른 mesh나 다른 정점 순서에 적용하면 오류로 처리합니다.
편집에 쓴 시간과 미리보기 시간은 결과 생성의 실행 시간에 포함하지 않습니다.

실행 시간은 터미널에 표시하고 `report.json`의 `timings_seconds`에 초 단위로 저장합니다.
`compute_total`은 초기화·인수분해와 전체 프레임 보간의 합입니다. `render_and_encode`는
GIF와 프레임 그림 생성 시간이며, `total`은 입력 준비·계산·출력·보고서 분석을 포함합니다.
Python 시작과 모듈 import, 마지막 보고서 JSON 쓰기 시간은 `total`에서 제외합니다.
전역·지역 보간을 비교할 때는 같은 입력과 프레임 수의 `compute_total`을 비교합니다.

## 파일·좌표축으로 영역 지정

편집기 첫 실행에서 `--region-mask examples/region_weights.txt`를 추가하면 기존 가중치로
시작할 수 있습니다. `--selection` 파일이 이미 있으면 해당 설정을 이어서 편집하며,
이때 초기화용 `--region-mask`는 생략합니다.

편집기를 거치지 않는 자체 합성 원통 예제도 있습니다.

```bash
python -m meshinterp \
  --source examples/source.obj --target examples/target.obj \
  --region-mask examples/region_weights.txt --out out/local_cylinder --frames 21 --figure
```

바로 실행 가능한 handle 예제는 `--region-file examples/region_handles.json`입니다.
좌표축 기준의 자동 영역 옵션도 사용할 수 있습니다.
`--region-axis y --region-range 0.45 0.2`는 소스 y축의 최솟값을 0, 최댓값을 1로
정규화하고 START에서 가중치 0, END에서 가중치 1이 되도록 smoothstep 전이를 적용합니다.
END가 START보다 작으면 작은 좌표 쪽을 선택합니다. 범위 기본값은 `0.5 0.75`입니다.
이는 좌표 선택이며 머리나 다리를 자동 인식하는 기능은 아닙니다.
`--region-axis`, `--region-mask`, `--region-file`은 한 번에 하나만 사용하며,
모두 생략하면 전역 보간을 실행합니다.

디스플레이가 없는 환경에서는 편집기에 `--screenshot /tmp/region_editor.png`를 지정하면
UI를 렌더링하고 종료합니다. 개발 세션에서는 EGL 렌더링·미리보기·설정 저장과 별도 CLI
실행을 확인했으며 실제 창에서의 마우스 클릭은 수동 검증하지 못했습니다.

## 영역 가중치

mask 파일은 정점 번호 순서대로 실수 하나씩 적은 텍스트 파일입니다.

| 가중치 | 동작 |
|---|---|
| `0` | 모든 시점에서 소스 좌표에 정확히 고정 |
| `1` | 해당 영역에 최대 전이 상태 적용 |
| `0 < w < 1` | 전이가 점차 줄어드는 완충 영역 |

정점 수만큼의 유한한 값이 있어야 하며, 고정 정점과 활성 정점이 모두 필요합니다.
텍스트 mask, Python 배열 또는 위 편집 UI의 JSON으로 영역을 지정합니다.

예를 들어 z축 위쪽을 선택하고 경계에 완충 구간을 만들 수 있습니다.

```python
import numpy as np
from meshinterp.io import load_mesh

vertices, _ = load_mesh("examples/source.obj")
weights = np.clip((vertices[:, 2] + 0.25) / 0.6, 0, 1)
weights = weights**2 * (3 - 2 * weights)
np.savetxt("region_weights.txt", weights)
```

## 계산 방식

삼각형의 가중치는 세 정점 가중치의 평균입니다. 각 면의 전이 상태는
`h_f(t) = t * mean(w_i, w_j, w_k)`입니다.

면별 변형은 `A_f(t) = exp(h_f log R_f) ((1-h_f)I + h_f S_f)`로 계산합니다.
Poisson 복원에서 가중치 0인 정점의 좌표를 소스에 고정합니다. Handle이 있으면
해당 정점의 위치는 `p(t) = (1-t) V0[handle] + t handle_target`으로 강제합니다.
이 두 집합을 제약 정점 C로 묶어 동일한 Dirichlet 시스템으로 풉니다.

```text
K = G.T @ D @ G
K_FF X_F = rhs_F - K_FC V0_C
X_C = V0_C
```

고정/자유 정점 집합과 계수 행렬은 시퀀스 내내 같으므로 한 번 인수분해합니다.
지역 모드에서는 전체 무게중심을 다시 이동시키지 않습니다. 따라서 고정 영역이 움직이지 않습니다.

## Python API

```python
from meshinterp import LocalShapeInterpolator, MeshPair
import numpy as np

pair = MeshPair.from_files("examples/source.obj", "examples/target.obj")
weights = np.loadtxt("examples/region_weights.txt")
interp = LocalShapeInterpolator(pair.source, pair.target, pair.faces, weights)
vertices = interp(0.5)
frames = interp.sequence(21)
```

기존 파이프라인에서도 `InterpolationConfig(region_weights=weights)`를 사용합니다.
위치 제약은 다음처럼 추가합니다.

```python
handles = np.array([np.argmax(pair.source[:, 2])])
targets = pair.source[handles] + [0.3, 0, 0]
interp = LocalShapeInterpolator(
    pair.source, pair.target, pair.faces, weights,
    handle_vertices=handles, handle_targets=targets,
)
```

`handle_targets`를 생략하면 타겟 mesh의 대응 정점 좌표를 사용합니다.
`InterpolationConfig`에도 같은 `handle_vertices`, `handle_targets` 필드가 있습니다.
Handle은 가중치가 양수인 영역 안에 있어야 하며 고정 영역과 겹칠 수 없습니다.

## 결과 해석과 한계

- 입력 쌍은 정점 대응과 삼각형 연결성이 같아야 합니다.
- 고정 영역과 완충 구간이 있으므로 `t=1`의 결과는 전체 타겟과 일반적으로 다릅니다.
  ROI 내부도 최소자승 절충으로 복원되므로 개별 타겟 좌표와의 정확한 일치는 보장하지 않습니다.
- Handle이 있으면 해당 정점은 지정한 좌표 경로를 정확히 따릅니다.
  제약이 없는 ROI 내부는 최소자승 복원 결과이며, 모든 정점의 목표 좌표 일치를 보장하지 않습니다.
- 좁거나 급격한 마스크, 큰 포즈 차이는 경계 왜곡·자가교차·면 뒤집힘을 만들 수 있습니다.
  완충 구간은 급격한 전이를 줄이지만 부피·충돌·경계 접선의 연속성을 보장하지 않습니다.
- 지역 보고서는 `outside_max_abs_displacement`와 `handle_trajectory_max_abs_error`를 기록합니다. 타겟과의 차이는
  `target_reference_max_abs_difference`로 표시하며, 전체 타겟 복원 실패로 취급하지 않습니다.

이는 대응 정보가 없는 mesh 쌍의 보간을 구현한 것이 아닙니다.
