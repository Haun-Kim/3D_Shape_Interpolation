# 3차원 모델 형태 보간

대응관계가 주어진 mesh 쌍을 전역 또는 지역 보간하는 Python 모듈입니다. 현재 버전은 **1.0.1**입니다.

```bash
conda activate shapeinterp
python -m meshinterp \
  --source data/TOSCA/off/horse0.off \
  --target data/TOSCA/off/horse5.off \
  --out out/horse --frames 21
```

결과 GIF는 `out/horse/animation.gif`에 생성됩니다. `out/`은 실행할 때 다시 만들어집니다.

지역 보간은 먼저 편집 창에서 영역과 handle을 선택하고 저장합니다.

```bash
python -m meshinterp.editing.cli \
  --source data/TOSCA/off/horse0.off \
  --target data/TOSCA/off/horse5.off \
  --selection selections/horse_region.json
```

`Paint ROI`로 영역을 칠하고 필요하면 handle을 지정한 뒤 `Save and close`를 누릅니다.
저장된 파일로 전역 보간과 같은 방식으로 결과를 생성합니다.

```bash
python -m meshinterp \
  --source data/TOSCA/off/horse0.off \
  --target data/TOSCA/off/horse5.off \
  --region-file selections/horse_region.json \
  --out out/horse_local --frames 21 --figure
```

`out/horse_local/`에 GIF, OBJ 시퀀스와 프레임 그림을 저장합니다.
계산·저장·렌더링 시간은 터미널과 `report.json`의 `timings_seconds`에서 확인합니다.

- [전체 문서](docs/README.md)
- [설치·실행·Python API·데이터셋 데모](docs/usage.md)
- [모듈 구조](docs/architecture.md)
- [지역 보간 시범 기능·실행 예제](docs/local_interpolation.md)
- [SW자산등록·컴퓨터프로그램 등록 자료](docs/registration/README.md)

```text
meshinterp/           실행 모듈
examples/             자체 합성 입력과 수동 마커
data/                 다운로드한 외부 데이터셋
tests/                자동 테스트
tools/registration/   등록 자료 생성 스크립트
docs/                 사용 설명·원본 참고 문서·등록 자료
```

검증은 프로젝트 폴더에서 실행합니다.

```bash
python -m pytest -q --disable-warnings
```

실행 코드는 `meshinterp/`에 모았습니다. 최상위 Python 호환 파일은 제거했습니다.
데이터셋 데모는 `python -m meshinterp.experiments.cli`로 실행합니다.
