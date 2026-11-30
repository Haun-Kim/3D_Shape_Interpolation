# 외부 기술 및 자료 고지

본 등록본은 기존 연구 방법을 바탕으로 작성된 구현과 실행·검증 코드를 대상으로
정리합니다. 아래 논문 자체, 외부 라이브러리, 데이터셋에 대한 권리를 주장하지 않습니다.
저작권자 및 공개 라이선스는 기관 확인 후 정하며, 이 문서는 새로운 배포 허락을
부여하는 라이선스 문서가 아닙니다.

## 참고 연구

- Alexa, Cohen-Or, Levin. As-Rigid-As-Possible Shape Interpolation. SIGGRAPH 2000.
- Alexa. Linear Combination of Transformations. SIGGRAPH 2002.
- Sumner, Popović. Deformation Transfer for Triangle Meshes. SIGGRAPH 2004.
- Yu et al. Mesh Editing with Poisson-Based Gradient Field Manipulation. SIGGRAPH 2004.
- Xu et al. Poisson Shape Interpolation. SPM 2005.

## 실행 의존성

라이브러리 소스·바이너리는 프로그램 복제물에 번들하지 않으며 사용자가 별도로
설치합니다. 실제 검증 버전과 라이선스 메타데이터는
`docs/registration/evidence/dependencies.json`에 기록합니다.

| 라이브러리 | 역할 | 확인할 라이선스/고지 |
|---|---|---|
| NumPy | 배열·선형대수 | BSD 계열 및 배포물 내 추가 고지 |
| SciPy | 회전 연산·희소 시스템 | BSD 계열 및 배포물 내 추가 고지 |
| libigl Python bindings | mesh 그래디언트·면적 | 설치 배포물은 MPL-2.0 메타데이터; core `grad`, `doublearea` 사용 |
| Pillow | GIF 저장 | MIT-CMU 및 배포물 고지 |
| Matplotlib | 비교 그림 | Matplotlib/PSF 계열 라이선스 및 배포물 고지 |
| scikit-sparse / SuiteSparse | 선택적 희소 인수분해 | scikit-sparse BSD-2-Clause; SuiteSparse 구성 요소별 라이선스 별도 |
| pytest | 테스트 | MIT; 실행 필수 의존성은 아님 |

필수 mesh 로더인 trimesh(MIT), 선택적 데이터셋 의존성 h5py, UI 의존성 polyscope 및 관련 패키지에도 각 배포물의
라이선스가 적용됩니다. 등록본의 기본 실행 예제에는 필요하지 않습니다.
MPL/GPL 등 라이선스 판단은 실제 사용하는 구성 요소를 기준으로 해야 하며,
libigl 전체의 모든 모듈이 동일한 조건이라고 전제하지 않습니다.

libigl 공식 안내: https://libigl.github.io/libigl-python-bindings/

## 외부 검증 데이터

TOSCA 고해상도 mesh는 외부 저작물이며, BeCoS 논문 공식 저장소 사본으로
검증했습니다: https://github.com/fbernardpi/becos-code/tree/main/data/tosca-off

작업공간에는 76개 mesh가 있으며 원래 80개 구성 중 Gorilla 4개는 포함하지
않습니다. 모델 원본, 외부 데이터 파일 및 외부 첨부 연구계획서·양식은 프로그램
복제물 ZIP에서 제외합니다. 등록용 대표 그림 01은 TOSCA Horse의 두 자세와
실제 전역·지역 보간 결과를 사용하며 그림과 설명에 데이터 출처를 표시합니다.
그림 02와 04는 자체 합성 원통 입력을 사용합니다. TOSCA 원본 데이터의 권리를
주장하거나 원본을 프로그램 복제물에 포함하지 않습니다.

FAUST/D-FAUST는 선택 로더가 남아 있지만 이번 규모 검증 데이터는 아닙니다.
