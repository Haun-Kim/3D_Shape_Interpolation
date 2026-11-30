#!/usr/bin/env python3
"""시험 스크립트 B: 3차원 모델 형태 보간 속도 시험.

시험 조건(시험 쌍, 기준 시간, 프레임 수, 정점 수 범위)은 같은 폴더의
test_b_cases.json에 고정되어 있다.

측정값 T (시험 쌍 하나, 단위 초)
    보간 객체 생성 시작부터 K개 프레임 계산 완료까지의 경과 시간.
    포함: 입력 검증, 변형 그래디언트, 극분해와 회전 로그, 그래디언트 연산자,
          Poisson 행렬 조립과 인수분해, t = 0, 1/(K-1), ..., 1 의 K개 프레임 계산
    제외: 프로그램 시작과 모듈 import, 파일 읽기와 해시 확인, 입력 정렬, 결과 검사, 결과 저장
    측정 코드는 measure_interpolation() 한 곳이며 time.perf_counter()를 사용한다.

입력 정렬
    보간은 두 모델의 전체 방향이 정렬되어 있다는 전제에서 동작한다. 그래서 파일을 읽은 뒤
    목표 모델을 원본에 강체 정렬(회전과 평행이동, 최소제곱)하고 나서 측정한다.
    모양은 바뀌지 않으며, 데이터 파일 자체는 그대로 둔다.

판정
    모든 측정의 T가 기준 시간 이하이고, 모든 결과가 검사(좌표가 모두 유한값,
    첫 프레임과 끝 프레임이 원본·정렬한 목표 모델을 재현)를 통과하면 합격(PASS).
    --repeat N 으로 반복하면 모든 반복 측정에 같은 기준을 적용한다.

종료 코드: 0 합격, 1 불합격, 2 시험 준비 오류(데이터 없음, 해시 불일치 등)
"""

import argparse
import hashlib
import json
import os
import platform
import subprocess
import sys
import time
import unicodedata
from datetime import datetime, timedelta, timezone
from importlib import metadata
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT))

from meshinterp import ShapeInterpolator, __version__  # noqa: E402
from meshinterp.alignment import align_target  # noqa: E402
from meshinterp.io import load_mesh, write_obj_sequence  # noqa: E402
from meshinterp.validation import validate_mesh_pair  # noqa: E402

KST = timezone(timedelta(hours=9), "KST")
ENDPOINT_TOLERANCE = 1e-6  # 첫/끝 프레임 오차 허용치, 원본 bounding box 대각선 길이 대비
PACKAGES = ["numpy", "scipy", "trimesh", "pillow", "scikit-sparse"]


class SetupError(RuntimeError):
    pass


def measure_interpolation(V0, V1, F, frames):
    """보간 객체 생성부터 마지막 프레임 계산까지의 경과 시간(초)을 잰다."""
    start = time.perf_counter()  # ---- 측정 시작
    interpolator = ShapeInterpolator(V0, V1, F)
    sequence = interpolator.sequence(frames)
    elapsed = time.perf_counter() - start  # ---- 측정 끝
    return elapsed, sequence, interpolator.recon.backend


def check_result(sequence, V0, V1, frames):
    scale = float(np.linalg.norm(np.ptp(V0, axis=0)))
    finite = len(sequence) == frames and all(np.isfinite(X).all() for X in sequence)
    source_error = float(np.abs(sequence[0] - V0).max()) / scale if finite else float("nan")
    target_error = float(np.abs(sequence[-1] - V1).max()) / scale if finite else float("nan")
    ok = finite and max(source_error, target_error) <= ENDPOINT_TOLERANCE
    return dict(
        frame_count=len(sequence),
        all_finite=finite,
        source_relative_error=source_error,
        target_relative_error=target_error,
        passed=bool(ok),
    )


def sha256(path):
    digest = hashlib.sha256()
    with open(path, "rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def load_case(case, vertex_range, cache):
    """해시를 확인하고 모델 쌍을 읽은 뒤 목표를 원본에 정렬한다. 같은 파일은 한 번만 읽는다(cache)."""
    meshes = []
    start = time.perf_counter()
    for side in ("source", "target"):
        relative, expected = case[side], case[f"{side}_sha256"]
        if relative not in cache:
            path = ROOT / relative
            if not path.is_file():
                raise SetupError(f"{case['id']}: 시험 데이터가 없습니다: {relative}")
            actual = sha256(path)
            if actual != expected:
                raise SetupError(
                    f"{case['id']}: 해시가 다릅니다: {relative}\n"
                    f"  기대값 {expected}\n  실제값 {actual}"
                )
            cache[relative] = (expected, load_mesh(path))
        elif cache[relative][0] != expected:
            raise SetupError(
                f"{case['id']}: 같은 파일에 서로 다른 해시가 적혀 있습니다: {relative}"
            )
        meshes.append(cache[relative][1])
    (V0, F0), (V1, F1) = meshes
    V0, V1, F = validate_mesh_pair(V0, F0, V1, F1)
    load_s = time.perf_counter() - start
    low, high = vertex_range
    if not low <= len(V0) <= high:
        raise SetupError(
            f"{case['id']}: 정점 수 {len(V0):,}개가 시험 범위 {low:,}~{high:,}개를 벗어납니다"
        )
    V1, alignment = align_target(V0, V1)
    return V0, V1, F, load_s, alignment.angle_degrees


def git_revision():
    commit = os.environ.get("GIT_COMMIT")
    dirty = os.environ.get("GIT_DIRTY")
    if not commit:
        try:
            commit = subprocess.run(
                ["git", "-C", str(ROOT), "rev-parse", "HEAD"],
                capture_output=True,
                text=True,
                check=True,
            ).stdout.strip()
            status = subprocess.run(
                ["git", "-C", str(ROOT), "status", "--porcelain", "--untracked-files=no"],
                capture_output=True,
                text=True,
                check=True,
            ).stdout
            dirty = str(bool(status.strip())).lower()
        except (OSError, subprocess.CalledProcessError):
            commit = "unknown"
    return dict(commit=commit, uncommitted_changes=dirty or "unknown")


def environment():
    cpu = platform.processor() or platform.machine()
    memory = None
    if Path("/proc/cpuinfo").exists():
        for line in Path("/proc/cpuinfo").read_text().splitlines():
            if line.startswith("model name"):
                cpu = line.split(":", 1)[1].strip()
                break
    if Path("/proc/meminfo").exists():
        for line in Path("/proc/meminfo").read_text().splitlines():
            if line.startswith("MemTotal"):
                memory = f"{int(line.split()[1]) / 1024**2:.1f} GiB"
                break
    packages = {}
    for name in PACKAGES:
        try:
            packages[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            packages[name] = None
    host = {
        key: os.environ[env]
        for key, env in [
            ("os", "HOST_OS"),
            ("cpu", "HOST_CPU"),
            ("memory", "HOST_MEMORY"),
            ("docker", "HOST_DOCKER"),
            ("image", "TEST_B_IMAGE_ID"),
        ]
        if os.environ.get(env)
    }
    return dict(
        module_version=__version__,
        source=git_revision(),
        python=platform.python_version(),
        platform=platform.platform(),
        machine=platform.machine(),
        cpu=cpu,
        logical_cpus=os.cpu_count(),
        memory=memory,
        in_docker=Path("/.dockerenv").exists(),
        host=host,
        packages=packages,
        thread_settings={
            key: os.environ[key]
            for key in ["OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"]
            if key in os.environ
        },
    )


def _fit(text, width, right=False):
    """터미널 표시 폭(한글 2칸)을 고려해 문자열을 width 칸에 맞춘다."""
    shown = sum(2 if unicodedata.east_asian_width(c) in "WF" else 1 for c in text)
    space = " " * max(width - shown, 0)
    return space + text if right else text + space


class Log:
    def __init__(self):
        self.lines = []

    def __call__(self, text=""):
        print(text, flush=True)
        self.lines.append(text)


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description="시험 스크립트 B: 3차원 모델 형태 보간 속도")
    parser.add_argument(
        "--cases",
        type=Path,
        default=HERE / "test_b_cases.json",
        help="시험 조건 파일 (기본: accredited_test/test_b_cases.json)",
    )
    parser.add_argument(
        "--repeat",
        type=int,
        default=1,
        help="전체 시험 쌍 반복 횟수 (기본 1). 모든 반복에 같은 기준 적용",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=ROOT / "out" / "test_b",
        help="결과 저장 폴더 (기본: out/test_b)",
    )
    parser.add_argument(
        "--save-frames",
        action="store_true",
        help="첫 반복의 보간 프레임을 OBJ로 저장 (측정 시간에는 포함되지 않음)",
    )
    args = parser.parse_args(argv)
    if args.repeat < 1:
        parser.error("--repeat 는 1 이상이어야 합니다")
    return args


def main(argv=None):
    args = parse_args(argv)
    spec = json.loads(args.cases.read_text(encoding="utf-8"))
    limit = float(spec["criterion_seconds"])
    frames = int(spec["frames"])
    vertex_range = tuple(spec["vertex_range"])
    started_at = datetime.now(KST)
    run_dir = args.out / started_at.strftime("%Y%m%d-%H%M%S")
    log = Log()

    env = environment()
    log("=" * 78)
    log("시험 스크립트 B: 3차원 모델 형태 보간 속도")
    log("=" * 78)
    log(f"시작 시각     {started_at.isoformat(timespec='seconds')}")
    log(f"모듈 버전     meshinterp {env['module_version']}  (commit {env['source']['commit']})")
    log(f"실행 환경     Python {env['python']} / {env['platform']}")
    log(f"              CPU {env['cpu']}, 논리 코어 {env['logical_cpus']}, 메모리 {env['memory']}")
    if env["host"]:
        log(f"호스트        {', '.join(env['host'].values())}")
    log(
        f"시험 조건     {args.cases.name}: {len(spec['cases'])}쌍 x {args.repeat}회, "
        f"쌍마다 {frames}프레임, 정점 {vertex_range[0]:,}~{vertex_range[1]:,}개"
    )
    log(f"합격 기준     모든 측정의 보간 계산 시간 T <= {limit:.3f} 초, 결과 검사 통과")
    log()

    try:
        loaded, cache = [], {}
        for case in spec["cases"]:
            V0, V1, F, load_s, angle = load_case(case, vertex_range, cache)
            loaded.append((case, V0, V1, F, load_s, angle))
    except SetupError as error:
        log(f"[시험 준비 오류] {error}")
        log("시험 데이터 준비 방법은 accredited_test/README.md 를 참고하세요.")
        return 2
    groups = list(dict.fromkeys(case["group"] for case, *_ in loaded))
    log(f"시험 데이터   모델 {len(cache)}개, 모델 쌍 {len(loaded)}개 ({len(groups)}개 분류)")
    log("입력 확인     SHA-256 해시, 대응 관계(같은 정점 수와 연결 구조), 정점 수 범위 확인 완료")
    log(
        "입력 정렬     목표 모델을 원본에 강체 정렬(회전과 평행이동, 최소제곱), "
        f"회전 각 최대 {max(item[-1] for item in loaded):.1f}도"
    )
    log()

    total = len(loaded) * args.repeat
    width = len(str(total))
    header = (
        f"{'#':>{2 * width + 1}}  {_fit('시험 쌍', 32)}{_fit('정점', 8, True)}"
        f"{_fit('삼각형', 8, True)}{_fit('T (초)', 9, True)}  결과"
    )
    log(header)
    log("-" * 78)
    measurements = []
    for repeat in range(args.repeat):
        for case, V0, V1, F, load_s, angle in loaded:
            elapsed, sequence, backend = measure_interpolation(V0, V1, F, frames)
            check = check_result(sequence, V0, V1, frames)
            passed = elapsed <= limit and check["passed"]
            measurements.append(
                dict(
                    repeat=repeat + 1,
                    case=case["id"],
                    group=case["group"],
                    source=case["source"],
                    target=case["target"],
                    vertices=len(V0),
                    triangles=len(F),
                    frames=frames,
                    load_and_validate_s=load_s,
                    alignment_rotation_deg=angle,
                    interpolation_s=elapsed,
                    solver=backend,
                    check=check,
                    passed=passed,
                )
            )
            label = f"{Path(case['source']).stem} -> {Path(case['target']).stem}"
            verdict = "PASS" if passed else ("FAIL(검사)" if not check["passed"] else "FAIL(시간)")
            log(
                f"{len(measurements):>{width}}/{total:<{width}}  {label:<32}{len(V0):>8,}{len(F):>8,}"
                f"{elapsed:>9.3f}  {verdict}"
            )
            if args.save_frames and repeat == 0:
                write_obj_sequence(run_dir / "frames" / case["id"], sequence, F)

    times = [m["interpolation_s"] for m in measurements]
    passed = all(m["passed"] for m in measurements)
    log("-" * 78)
    log(
        f"{_fit('분류', 30)}{_fit('쌍', 6, True)}{_fit('최대 T', 10, True)}{_fit('평균 T', 10, True)}"
    )
    group_summary = {}
    for group in groups:
        values = [m["interpolation_s"] for m in measurements if m["group"] == group]
        group_summary[group] = dict(
            count=len(values), max_s=max(values), mean_s=float(np.mean(values))
        )
        log(f"{_fit(group, 30)}{len(values):>6}{max(values):>10.3f}{np.mean(values):>10.3f}")
    log("-" * 78)
    log(
        f"보간 계산 시간 T: 최대 {max(times):.3f} 초, 평균 {np.mean(times):.3f} 초, "
        f"최소 {min(times):.3f} 초 (측정 {len(times)}회)"
    )
    log(f"선형계 풀이    {', '.join(sorted({m['solver'] for m in measurements}))}")
    log(
        f"결과 검사      {sum(m['check']['passed'] for m in measurements)}/{len(measurements)} 통과 "
        f"(유한값, 첫/끝 프레임 상대오차 <= {ENDPOINT_TOLERANCE:g})"
    )
    log()
    if passed:
        log(f"판정: PASS (합격) - 모든 측정의 보간 계산 시간이 {limit:.3f}초 이내입니다.")
    else:
        failed = [m for m in measurements if not m["passed"]]
        log(f"판정: FAIL (불합격) - {len(failed)}개 측정이 기준을 만족하지 않습니다.")

    report = dict(
        test="시험 스크립트 B: 3차원 모델 형태 보간 속도",
        started_at=started_at.isoformat(timespec="seconds"),
        finished_at=datetime.now(KST).isoformat(timespec="seconds"),
        criterion=dict(
            max_seconds=limit,
            frames=frames,
            vertex_range=list(vertex_range),
            endpoint_relative_tolerance=ENDPOINT_TOLERANCE,
            timed_span="ShapeInterpolator 생성(입력 검증, 변형 그래디언트, 극분해, 그래디언트 연산자, "
            "행렬 조립과 인수분해) + K개 프레임 계산. 파일 읽기, 해시 확인, 입력 정렬, 결과 검사, 저장은 제외",
            input_alignment="측정 전에 목표 모델을 원본에 강체 정렬(Kabsch, 회전과 평행이동, 최소제곱)",
        ),
        cases_file=dict(path=str(args.cases), sha256=sha256(args.cases)),
        script=dict(path=str(Path(__file__).resolve()), sha256=sha256(__file__)),
        repeat=args.repeat,
        environment=env,
        measurements=measurements,
        groups=group_summary,
        summary=dict(
            max_s=max(times),
            mean_s=float(np.mean(times)),
            min_s=min(times),
            count=len(times),
            passed=passed,
        ),
    )
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "result.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    log(f"결과 저장      {run_dir / 'result.json'}")
    (run_dir / "result.txt").write_text("\n".join(log.lines) + "\n", encoding="utf-8")
    return 0 if passed else 1


if __name__ == "__main__":
    sys.exit(main())
