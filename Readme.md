# 3D 형태 보간 — 1·2단계

## 환경

```bash
conda env create -f environment.yml
conda activate shapeinterp
python check_env.py
```

pip만 쓴다면 `requirements.txt` 참고 (scikit-sparse 주의사항 포함).

```bash
```

**scikit-sparse 주의**: 0.5.0에서 API가 바뀌었습니다
(`cholesky(A)` 가 Factor 가 아니라 `(R, perm)` 튜플을 반환, 새 API는 `cho_factor`).
`poisson.py` 는 0.4.x / 0.5.x / scipy 폴백 세 경로를 모두 지원하고,
`test_poisson.py` 의 백엔드 테스트가 세 경로를 강제로 전부 실행합니다.
현재 백엔드는 `PoissonReconstructor.backend` 로 확인할 수 있습니다.

| 패키지 | 용도 | 필수 |
|---|---|---|
| numpy, scipy | 전부 | 예 |
| plyfile | FAUST PLY 읽기 | 사실상 필수 |
| h5py | DFAUST hdf5 | DFAUST 쓸 때만 |

`read_ply`는 **plyfile → trimesh → 내장 폴백** 순으로 시도합니다.
내장 폴백은 라이브러리를 못 쓰는 환경용이지 기본 경로가 아닙니다.
`test_meshio.py`가 폴백을 plyfile 기준으로 교차 검증합니다
(binary LE/BE, ascii, 헤더 주석, 법선·색상 추가 속성).

---


## 실행 방법

파일을 어디에 두고 어떻게 부르든 됩니다.

```bash
cd mesh_interpolation
python test_defgrad.py                       # 스크립트로 직접
python -m test_defgrad                       # 모듈로

cd ..                                        # 상위에서 패키지로
python -m mesh_interpolation.test_defgrad    # (__init__.py 필요)
```

각 파일 상단이 `if __package__:` 로 상대/절대 임포트를 갈라 씁니다.
디렉터리 이름은 자유롭게 바꾸셔도 됩니다.

## 데이터셋 세팅

### FAUST (정적 포즈 쌍 — 개발/디버깅용)

1. http://faust.is.tue.mpg.de/ 가입 후 로그인 (연구 목적, 승인에 며칠 걸릴 수 있음)
2. `MPI-FAUST.zip` 다운로드 후 압축 해제
3. 쓸 것은 `MPI-FAUST/training/registrations/` 안의 `tr_reg_000.ply` ~ `tr_reg_099.ply`

**중요**: `scans/`가 아니라 `registrations/`를 써야 합니다.
scans는 원시 스캔이라 메쉬마다 위상이 다르고 구멍도 있습니다.
registrations는 전부 **6,890정점 / 13,776면 동일 연결성**이라 대응이 항등입니다.

파일명 규칙: `tr_reg_SSP.ply` — SS=피험자(00~09), P=포즈(0~9)

```python
from shapeinterp.mesh_io import load_faust_pair
# 0번 피험자의 포즈 0 -> 포즈 3 (같은 사람, 다른 포즈)
Va, Vb, F = load_faust_pair('MPI-FAUST/training/registrations',
                            subject=0, pose_a=0, pose_b=3)
```

정점 수가 목표 범위(1~2만)보다 조금 적습니다. 필요하면 `_subdivide()`를
한 번 적용해 27,554정점으로 올리거나, 그냥 면 개수(13,776) 기준으로 보고하세요.

### DFAUST (시퀀스 — 평가용, 이쪽이 논문에 더 유용)

1. http://dfaust.is.tue.mpg.de 가입 (FAUST와 별도 계정)
2. `registrations_f.hdf5`, `registrations_m.hdf5` 다운로드
3. FAUST와 동일한 6,890정점 위상

```python
from shapeinterp.mesh_io import list_dfaust_sequences, load_dfaust
print(list_dfaust_sequences('registrations_f.hdf5'))
V_seq, F = load_dfaust('registrations_f.hdf5', '50004_running_on_spot')
```

**DFAUST를 꼭 쓰세요.** 60Hz 연속 캡처라 중간 프레임이 실제로 존재합니다.
프레임 0과 프레임 30을 입력으로 주고 보간한 결과를 프레임 1~29와 비교하면
**정답이 있는 보간 오차**를 잴 수 있습니다. 왜곡 에너지 같은 간접 지표만
보고하는 논문이 대부분이라, 이 실험 하나만 있어도 평가 섹션이 강해집니다.

### 승인 기다리는 동안 (합성 메쉬)

```python
from shapeinterp.mesh_io import make_icosphere, twist, bend
V, F = make_icosphere(subdiv=5)          # 10,242정점 / 20,480면
V2 = twist(V, angle_per_unit=1.5)
```

`subdiv=5`가 목표 규모와 정확히 겹칩니다. 1~4단계 개발은 이걸로 다 됩니다.

---

## 파일

| 파일 | 내용 |
|---|---|
| `mesh_io.py` | PLY/OBJ I/O, FAUST/DFAUST 로더, 합성 메쉬 |
| `defgrad.py` | **1단계** 변형 그래디언트, **2단계** 극분해·회전 보간 |
| `test_meshio.py` | PLY 경로 교차 검증 |
| `test_defgrad.py` | 1/2단계 검증 게이트 11개 |
| `markers.py` | 마커 입출력, 배치 진단, 대화형 선택 |
| `pick_markers.py` | 마커 찍기 스크립트 |
| `correspondence.py` | **대응 찾기** 비강체 정합 (Sumner 4절 + ARAP) |
| `test_correspondence.py` | 대응 검증 게이트 10개 |
| `poisson.py` | **3단계** Poisson 복원, 사전 인수분해, 통합 파이프라인, 지표 |
| `test_poisson.py` | 3단계 검증 게이트 11개 |
| `demo.py` | OBJ 시퀀스 + 지표 그래프 생성 |
| `bench.py` | 성능 측정 |
| `check_env.py` | 환경 확인 |
| `environment.yml` | conda 스펙 |

## 실행

패키지가 아니라 그냥 스크립트입니다. 디렉터리 안에서 바로 실행하세요.

```bash
python check_env.py
python test_meshio.py
python test_defgrad.py
python test_poisson.py
python demo.py
```

## 데이터 경로

`demo.py` 상단의 `DATA_ROOT` 하나만 환경에 맞게 고치면 됩니다.
세부 경로는 `--source` 에 따라 자동으로 붙습니다.

```python
DATA_ROOT = '/mnt/d/dataset'

FAUST_SUBDIR = 'MPI-FAUST/training/registrations'
DFAUST_FILE  = {'f': 'registrations_f.hdf5', 'm': 'registrations_m.hdf5'}
```

```bash
python demo.py                                   # 합성 메쉬
python demo.py --source faust                    # DATA_ROOT/MPI-FAUST/training/registrations
python demo.py --source faust --subject 2 --pose-a 0 --pose-b 7
python demo.py --source dfaust --list            # 시퀀스 목록만
python demo.py --source dfaust --seq 50004_running_on_spot --frame-b 40
python demo.py --source dfaust --gender m
python demo.py --data-root ~/data --source faust # 루트만 일시 변경
```

전체 인자는 `python demo.py -h`.

경로가 틀리면 어느 단계에서 끊겼는지와 그 디렉터리 내용을 출력합니다.
DFAUST 시퀀스명이 틀리면 사용 가능한 목록을 보여줍니다.

**WSL 성능 주의**: `/mnt/d` 접근은 9P 프로토콜을 거쳐 리눅스 네이티브
파일시스템보다 훨씬 느립니다. DFAUST hdf5는 수 GB라 체감 차이가 큽니다.
읽기 속도가 150MB/s 미만이면 경고와 함께 복사 명령을 출력합니다.

```bash
mkdir -p ~/data && cp -r /mnt/d/dataset/MPI-FAUST ~/data/
python demo.py --data-root ~/data --source faust
```

## 출력물

```
out/
  input/source.obj, target.obj    입력 원본 (소스 = t0, 타겟 = t1)
  rotation/rot_000~020.obj        제안 방법
  linear/lin_000~020.obj          선형 보간 (베이스라인)
  groundtruth/gt_000~020.obj      실제 중간 프레임 (DFAUST 전용)
  metrics.png                     지표 그래프
```

같은 번호 = 같은 t 입니다. `gt_005` / `rot_005` / `lin_005` 를 나란히 열면
같은 시점을 프레임 단위로 비교할 수 있습니다. DFAUST 정답은 출력 프레임 수에
맞춰 리샘플됩니다.

양 끝(`_000`, 마지막)은 두 방법이 **정확히 동일**합니다. 차이는 중간 프레임에만
있으므로, 볼 파일은 사실상 `rot_010.obj` 와 `lin_010.obj` 두 개입니다.

`--no-obj` 로 OBJ 저장을 끄고 지표만 볼 수 있습니다.

## 사용법

```python
from poisson import ShapeInterpolator

interp = ShapeInterpolator(V0, V1, F)   # 인수분해 1회
Vt = interp(0.5)                        # 프레임당 back-substitution만
seq = interp.sequence(100)              # 100프레임
Vl = interp.linear(0.5)                 # 비교 베이스라인
```

## 3단계까지 실측 (10,242정점 / 20,480면)

| | |
|---|---|
| 사전계산 (1~2단계 + 인수분해) | 289 ms |
| 프레임당 | 7.1 ms |
| **100프레임 총계** | **1.00 초** |

과제 목표 2초 충족. 프레임당 비용이 사전계산과 분리돼 있어 프레임을 늘려도
선형으로만 증가합니다.

## 굽힘 케이스 지표 (원통, curvature=1.5)

| t | 면적비 회전 / 선형 | 최소 sigma2 회전 / 선형 |
|---|---|---|
| 0.3 | 1.000 / 0.893 | 0.887 / 0.749 |
| 0.5 | 0.999 / **0.872** | 0.812 / **0.624** |
| 0.7 | 0.999 / 0.892 | 0.737 / 0.563 |

선형 보간은 t=0.5에서 면적을 13% 잃습니다(사지 수축). 회전 보간은 0.1% 이내.
두 방식은 maxσ가 거의 같고 **minσ(압축)에서만 갈리므로**, 늘어남과 줄어듦을
합산하는 지표로는 신호가 상쇄됩니다. 면적비를 쓰세요.

## 내 파일 두 개로 실행하기

```bash
# 1) 마커 찍기 (디스플레이 필요. WSL2 는 WSLg 로 뜸)
python pick_markers.py --source a.ply --target b.ply --out markers.txt

# 2) 정합 + 보간 (한 번에)
python demo.py --source files \
    --source-mesh a.ply --target-mesh b.ply \
    --markers-file markers.txt

# 3) 이후 재실행은 캐시 사용 (정합 생략)
python demo.py --source files --source-mesh a.ply --target-mesh b.ply \
    --markers-file markers.txt --use-cached
```

`.ply/.obj/.stl/.off` 등 trimesh 가 읽는 형식은 모두 됩니다.
연결성이 같으면 정합을 자동으로 건너뜁니다 (`--force-register` 로 강제 가능).
정합 결과는 `out/registered_source.obj` 로 저장됩니다.

### 마커 파일 형식

한 줄에 한 쌍, `#` 은 주석. 두 형식을 섞어 써도 됩니다.

```
# 정점 인덱스로
1234  5678

# 좌표로 (가장 가까운 정점에 스냅. MeshLab/Blender 에서 읽어 적을 때)
0.12 0.34 0.56   0.13 0.35 0.58
```

### 마커란

**"소스의 이 점과 타겟의 이 점은 같은 부위"라고 사람이 알려주는 쌍**입니다.
최근접점만으로는 의미를 알 수 없기 때문에 필요합니다. 팔을 든 포즈와 내린
포즈에서 손끝의 "가장 가까운 타겟 표면"은 손끝이 아니라 허리일 수 있습니다.

**FPS 는 대응을 만들지 않습니다.** 소스와 타겟에 FPS 를 따로 돌린 두 점
집합 사이에는 아무 관계가 없습니다. FPS 는 소스에서 마커를 어디에 찍을지
고르게 퍼뜨리는 용도일 뿐이고, **짝짓기는 수동**입니다.

- 손끝·발끝·머리·어깨·무릎 같은 말단/관절에
- 16~32개면 충분. **개수보다 고르게 퍼뜨리는 게 중요**
- 마커 없이도 돌아가지만 포즈 차이가 크면 실패합니다

`report_markers` 가 배치를 진단합니다. 쌍거리 상관 문턱값은 실측 기반입니다
(정답 0.77 / 2개 뒤바뀜 0.58 / 6개 뒤바뀜 0.31 / 무작위 0.04).

### 위상 제약

| | 달라도 되나 |
|---|---|
| **연결성** (정점 수, 삼각형 배치) | 됨 — 정합의 존재 이유 |
| **위상** (genus, 연결 성분 수) | 안 됨 |

정합은 소스를 연속 변형시키므로 구멍을 새로 뚫거나 메울 수 없습니다.
구(genus 0)를 토러스(genus 1)에 맞추면 표면엔 붙지만 메쉬가 무너집니다
(실측: 표면오차 3.24%, 뒤집힌 면 5.6% — 정상은 0.005%, 0.47%).
인체는 전부 genus 0 이라 문제없습니다.

## 합성 데이터로 대응 시연

```bash
python demo.py --source remesh --markers 32
```

```python
from correspondence import register
X, F, reg = register(V_src, F_src, V_tgt, F_tgt, markers)
# X 는 타겟 형상을 소스 연결성으로 표현한 것 -> ShapeInterpolator 에 바로 투입
```

Sumner & Popovic 4절 방식에 ARAP 정규화를 결합했습니다.
과제 명세의 "대응 맵 생성"과 "메쉬 매칭을 위한 이산화"가 동시에 해결됩니다
(공통 연결성 = 소스의 연결성).

**실측 (2,562정점 소스 -> 1,154정점 타겟)**

| | |
|---|---|
| 정합 시간 | 0.93 s (전처리, 프레임당 예산과 무관) |
| 표면오차 | 0.005 % |
| 의미오차 | 3.89 % (강체 정렬만 하면 12.3 %) |

**마커 배치가 개수보다 중요합니다.** 인덱스 `linspace` 로 뽑으면 공간적으로
뭉쳐서 ARAP 이 회전장을 결정하지 못합니다 (같은 32개로 8.24% vs 최원점 3.47%).
`farthest_point_indices` 를 쓰거나, 실사용에서는 손끝/발끝/머리 같은 말단에
찍으세요.

**한계**: 최근접점 항에 접힘 방지가 없어 미세 슬리버가 남습니다
(1280면 중 6개, 면적 비중 0.11%). 마커를 늘려도 사라지지 않습니다.

## 다음 단계

**4단계 (회전 분기 일관성)**: `igl.triangle_triangle_adjacency`로 듀얼 그래프를
만들고 BFS로 `rotvec` 부호를 전파. 큰 비틀림에서만 증상이 나오므로
`test_defgrad.py`의 회전각 진단이 pi에 가까워지면 필요합니다.

**5단계 (지역 보간)**: 정점별 시간 필드 `t(v)`를 `igl.harmonic`으로 확산시키고,
면별로 자기 `t`를 써서 `interpolate_affine` 호출. **3단계의 인수분해를
그대로 재사용**하므로 추가 비용이 거의 없습니다.