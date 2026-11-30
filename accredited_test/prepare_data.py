#!/usr/bin/env python3
"""시험 스크립트 B의 시험 데이터 준비.

test_b_data.json에 적힌 원본을 내려받고 SHA-256을 확인한다.
- TOSCA·SCAPE: BeCoS 공개 저장소의 고정 commit에서 모델 파일을 내려받는다. SCAPE는 원본 정점 좌표와
  순서를 그대로 두고 mesh000의 삼각형을 공통으로 쓰는 파일을 만든다.
- MIT 동작 캡처: 동작별 원본 압축 파일을 내려받아 확인한 뒤, 필요한 OBJ 파일만 내용 그대로 꺼낸다.
이미 있고 해시가 맞는 파일은 건너뛰므로, 데이터를 미리 복사해 두었다면 인터넷 없이 끝난다.

종료 코드: 0 준비 완료, 2 실패(내려받기 실패, 해시 불일치 등)
"""

import argparse
import hashlib
import http.client
import json
import sys
import tarfile
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT))

from meshinterp.io import load_mesh  # noqa: E402
from meshinterp.validation import validate_mesh_pair  # noqa: E402

NETWORK_ERRORS = (urllib.error.URLError, TimeoutError, ConnectionError, http.client.HTTPException)


def sha256(path):
    digest = hashlib.sha256()
    with open(path, "rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def verified(path, expected):
    return path.is_file() and sha256(path) == expected


def fetch(url, stream):
    """url의 내용을 stream에 쓰고 SHA-256을 돌려준다. 실패하면 두 번 더 시도한다."""
    for attempt in range(3):
        stream.seek(0)
        stream.truncate()
        digest = hashlib.sha256()
        request = urllib.request.Request(url, headers={"User-Agent": "meshinterp-test-b"})
        try:
            with urllib.request.urlopen(request, timeout=60) as response:
                for block in iter(lambda: response.read(1 << 20), b""):
                    digest.update(block)
                    stream.write(block)
            return digest.hexdigest()
        except NETWORK_ERRORS:
            if attempt == 2:
                raise
            time.sleep(2 * (attempt + 1))


def download(entry):
    path = ROOT / entry["path"]
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".part")
    with temporary.open("wb") as stream:
        actual = fetch(entry["url"], stream)
    if actual != entry["sha256"]:
        temporary.unlink()
        raise ValueError(f"내려받은 파일의 해시가 다릅니다: {entry['path']}")
    temporary.replace(path)
    return entry["path"]


def write_bytes(path, data, expected):
    if hashlib.sha256(data).hexdigest() != expected:
        raise ValueError(f"준비한 파일의 해시가 다릅니다: {path.relative_to(ROOT)}")
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".part")
    temporary.write_bytes(data)
    temporary.replace(path)


def extract_members(archive, files):
    """압축 파일에서 지정한 파일만 내용 그대로 꺼낸다(압축 안의 경로는 쓰지 않음)."""
    wanted = {entry["member"]: entry for entry in files}
    with tarfile.open(ROOT / archive["path"], "r:gz") as tar:
        for member in tar:
            entry = wanted.pop(member.name, None)
            if entry is None:
                continue
            if not member.isfile():
                raise ValueError(
                    f"압축 파일의 {member.name}이 일반 파일이 아닙니다: {archive['path']}"
                )
            write_bytes(ROOT / entry["path"], tar.extractfile(member).read(), entry["sha256"])
    if wanted:
        raise ValueError(f"압축 파일에 없는 파일: {', '.join(sorted(wanted))} ({archive['path']})")


def write_common_faces(entry, reference, faces):
    """OFF 형식으로 저장: 원본 정점(%.17g) + 기준 모델의 삼각형."""
    vertices, _ = load_mesh(ROOT / entry["vertices_from"])
    validate_mesh_pair(reference, faces, vertices, faces)
    path = ROOT / entry["path"]
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".part")
    with temporary.open("w") as stream:
        stream.write(f"OFF\n{len(vertices)} {len(faces)} 0\n")
        np.savetxt(stream, vertices, fmt="%.17g")
        np.savetxt(stream, np.column_stack([np.full(len(faces), 3), faces]), fmt="%d")
    if sha256(temporary) != entry["sha256"]:
        temporary.unlink()
        raise ValueError(f"준비한 파일의 해시가 다릅니다: {entry['path']}")
    temporary.replace(path)


def main(argv=None):
    parser = argparse.ArgumentParser(description="시험 스크립트 B 시험 데이터 준비")
    parser.add_argument("--data", type=Path, default=HERE / "test_b_data.json")
    parser.add_argument("--offline", action="store_true", help="내려받지 않고 확인만 한다")
    args = parser.parse_args(argv)
    spec = json.loads(args.data.read_text(encoding="utf-8"))
    common = spec["scape_common_faces"]
    archives = spec.get("mit_mesh_animation", {}).get("archives", [])

    # 1. 이미 준비된 파일 확인
    missing_derived = [e for e in common["files"] if not verified(ROOT / e["path"], e["sha256"])]
    needed_raw = {e["vertices_from"] for e in missing_derived}
    if missing_derived:
        needed_raw.add(common["faces_from"])
    to_download = [
        e
        for e in spec["downloads"]
        if (not e["path"].startswith("data/SCAPE/raw/") or e["path"] in needed_raw)
        and not verified(ROOT / e["path"], e["sha256"])
    ]
    ready = len(spec["downloads"]) - len(to_download)
    print(
        f"시험 데이터 확인: 원본 {len(spec['downloads'])}개 중 내려받을 파일 {len(to_download)}개, "
        f"SCAPE 준비 파일 {len(common['files'])}개 중 만들 파일 {len(missing_derived)}개"
    )
    to_extract = []
    for archive in archives:
        missing = [e for e in archive["files"] if not verified(ROOT / e["path"], e["sha256"])]
        if missing:
            to_extract.append((archive, missing))
    archive_download = [a for a, _ in to_extract if not verified(ROOT / a["path"], a["sha256"])]
    if archives:
        megabytes = sum(a["size"] for a in archive_download) / 1e6
        print(
            f"MIT 동작 데이터 확인: 모델 파일 {sum(len(a['files']) for a in archives)}개 중 "
            f"꺼낼 파일 {sum(len(m) for _, m in to_extract)}개, "
            f"내려받을 압축 파일 {len(archive_download)}개({megabytes:.0f} MB)"
        )

    try:
        if args.offline and (to_download or missing_derived or to_extract):
            count = len(to_download) + len(missing_derived) + sum(len(m) for _, m in to_extract)
            raise ValueError(f"{count}개 파일이 없거나 해시가 다릅니다 (--offline)")
        # 2. 내려받기
        if to_download:
            print(f"내려받는 중: {spec['repository']} (commit {spec['commit'][:12]})")
            with ThreadPoolExecutor(max_workers=6) as executor:
                for done, path in enumerate(executor.map(download, to_download), 1):
                    if done % 10 == 0 or done == len(to_download):
                        print(f"  {done}/{len(to_download)} 완료 ({path})", flush=True)
        if archive_download:
            print(f"내려받는 중: {spec['mit_mesh_animation']['page']}")
            with ThreadPoolExecutor(max_workers=4) as executor:
                for done, path in enumerate(executor.map(download, archive_download), 1):
                    print(f"  {done}/{len(archive_download)} 완료 ({path})", flush=True)
        # 3. MIT 압축 파일에서 OBJ 꺼내기
        for archive, missing in to_extract:
            extract_members(archive, missing)
        if to_extract:
            print(f"MIT 모델 파일 {sum(len(m) for _, m in to_extract)}개 꺼냄, 해시 확인 완료")
        # 4. SCAPE 공통 삼각형 파일 만들기
        if missing_derived:
            reference, faces = load_mesh(ROOT / common["faces_from"])
            for entry in missing_derived:
                write_common_faces(entry, reference, faces)
            print(f"SCAPE 준비 파일 {len(missing_derived)}개 생성, 해시 확인 완료")
    except (OSError, ValueError, tarfile.TarError, *NETWORK_ERRORS) as error:
        print(f"[시험 데이터 준비 실패] {error}")
        return 2
    print(f"시험 데이터 준비 완료 (이미 있던 원본 {ready}개는 해시 확인 후 그대로 사용)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
