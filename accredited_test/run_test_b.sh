#!/usr/bin/env bash
# 시험 스크립트 B 실행.
# 1) Docker 이미지 안에 conda 환경 준비  2) 시험 데이터 확인(없으면 내려받기)
# 3) 컨테이너에서 test_b.py 실행(측정과 판정)
#
# 사용법 (저장소 최상위 폴더에서):
#   bash accredited_test/run_test_b.sh              # 시험 1회
#   bash accredited_test/run_test_b.sh --repeat 3   # test_b.py 옵션은 그대로 전달
#
# 종료 코드: 0 합격, 1 불합격, 2 시험 준비 오류
set -euo pipefail
# 인자 전달은 ${@+"$@"}로 쓴다. macOS 기본 bash 3.2는 set -u에서 인자 없는 "$@"를 오류로 처리한다.

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
IMAGE="${TEST_B_IMAGE:-meshinterp-test-b}"
cd "$ROOT"

elapsed() {
  printf '%d분 %02d초' $(( $1 / 60 )) $(( $1 % 60 ))
}

SECONDS=0
echo "[1/3] 실행 환경 이미지 준비: ${IMAGE}"
docker build --tag "$IMAGE" --file accredited_test/Dockerfile accredited_test
build_seconds=$SECONDS

host_os="$(uname -srm)"
host_cpu=""
host_memory=""
if [[ "$(uname -s)" == "Darwin" ]]; then
  host_os="macOS $(sw_vers -productVersion) ($(uname -m))"
  host_cpu="$(sysctl -n machdep.cpu.brand_string)"
  host_memory="$(( $(sysctl -n hw.memsize) / 1024 / 1024 / 1024 )) GB"
fi
host_docker="$(docker version --format 'Docker {{.Server.Version}} ({{.Server.Os}}/{{.Server.Arch}})' 2>/dev/null || true)"
image_id="$(docker image inspect --format '{{.Id}}' "$IMAGE")"
commit="$(git rev-parse HEAD 2>/dev/null || echo unknown)"
if [[ -n "$(git status --porcelain --untracked-files=no 2>/dev/null)" ]]; then
  dirty=true
else
  dirty=false
fi

echo
echo "[2/3] 시험 데이터 확인 (없으면 공개 저장소에서 내려받음)"
docker run --rm \
  --user "$(id -u):$(id -g)" \
  --volume "$ROOT":/work --workdir /work \
  "$IMAGE" python accredited_test/prepare_data.py
data_seconds=$(( SECONDS - build_seconds ))

echo
echo "[3/3] 시험 스크립트 B 실행"
set +e
docker run --rm \
  --user "$(id -u):$(id -g)" \
  --volume "$ROOT":/work --workdir /work \
  --env GIT_COMMIT="$commit" --env GIT_DIRTY="$dirty" \
  --env HOST_OS="$host_os" --env HOST_CPU="$host_cpu" --env HOST_MEMORY="$host_memory" \
  --env HOST_DOCKER="$host_docker" --env TEST_B_IMAGE_ID="$image_id" \
  "$IMAGE" python accredited_test/test_b.py ${@+"$@"}
status=$?
set -e
test_seconds=$(( SECONDS - build_seconds - data_seconds ))

echo
echo "소요 시간: 환경 $(elapsed $build_seconds), 데이터 $(elapsed $data_seconds), 시험 $(elapsed $test_seconds), 합계 $(elapsed $SECONDS)"
exit $status
