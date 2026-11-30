import hashlib
import json
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
REPOSITORY = "fbernardpi/becos-code"
DIRECTORY = "data/SCAPE/Meshes"
DESTINATION = ROOT / "data/SCAPE"


def fetch(url):
    for attempt in range(3):
        request = urllib.request.Request(url, headers={"User-Agent": "meshinterp-validation"})
        try:
            with urllib.request.urlopen(request, timeout=40) as response:
                return response.read()
        except (urllib.error.URLError, TimeoutError):
            if attempt == 2:
                raise
            time.sleep(attempt + 1)


def main():
    commit = json.loads(fetch(f"https://api.github.com/repos/{REPOSITORY}/commits/main"))["sha"]
    files = json.loads(
        fetch(f"https://api.github.com/repos/{REPOSITORY}/contents/{DIRECTORY}?ref={commit}")
    )
    files = [item for item in files if item["name"].endswith(".off")]
    destination = DESTINATION / "raw"
    destination.mkdir(parents=True, exist_ok=True)

    def download(item):
        path = destination / item["name"]
        url = f"https://raw.githubusercontent.com/{REPOSITORY}/{commit}/{DIRECTORY}/{item['name']}"
        data = path.read_bytes() if path.exists() else fetch(url)
        blob = hashlib.sha1(f"blob {len(data)}\0".encode() + data).hexdigest()
        if blob != item["sha"]:
            raise ValueError(f"Git blob checksum mismatch: {path.name}")
        if not path.exists():
            path.write_bytes(data)
        print(f"Verified {path.name}: {len(data)} bytes", flush=True)
        return dict(
            filename=path.name,
            bytes=len(data),
            git_blob_sha1=blob,
            sha256=hashlib.sha256(data).hexdigest(),
            url=url,
        )

    with ThreadPoolExecutor(max_workers=6) as executor:
        records = list(executor.map(download, files))
    manifest = dict(
        dataset="SCAPE",
        repository=f"https://github.com/{REPOSITORY}",
        directory=DIRECTORY,
        commit=commit,
        downloaded_at=datetime.now(UTC).isoformat(),
        meshes=len(records),
        files=records,
    )
    (DESTINATION / "download_manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n"
    )
    print(f"Complete: {len(records)} meshes", flush=True)


if __name__ == "__main__":
    main()
