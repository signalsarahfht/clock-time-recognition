"""Resumable official-only download for unreliable connections."""

import argparse
import hashlib
import json
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import requests

from prepare_data import DATA, REPO, REVISION, ROOT

RAW = DATA / "raw"
BLOCK = 8 * 1024**2
local = threading.local()


def download_part(name, start, end, size):
    part = RAW / ".parts" / f"{name}.{start}"
    if part.exists() and part.stat().st_size == end - start + 1:
        return part
    url = f"https://huggingface.co/datasets/{REPO}/resolve/{REVISION}/{name}"
    if not hasattr(local, "session"):
        local.session = requests.Session()
    for attempt in range(10):
        try:
            headers = {"Range": f"bytes={start}-{end}", "Accept-Encoding": "identity"}
            with local.session.get(url, headers=headers, stream=True, timeout=(20, 60)) as response:
                response.raise_for_status()
                if (response.status_code != 206 or
                        response.headers.get("Content-Range") != f"bytes {start}-{end}/{size}"):
                    raise OSError(f"Unexpected Content-Range: {response.headers.get('Content-Range')}")
                with part.open("wb") as stream:
                    for chunk in response.iter_content(256 * 1024):
                        stream.write(chunk)
            if part.stat().st_size != end - start + 1:
                raise OSError("incomplete block")
            return part
        except OSError as error:
            print(name, start, type(error).__name__, "retry", attempt + 1, flush=True)
            time.sleep(min(2 ** attempt, 20))
    raise RuntimeError(f"Failed to fetch {name} at byte {start}. Rerun to resume.")


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(4 * 1024**2), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=6, choices=range(1, 13))
    args = parser.parse_args()
    (RAW / ".parts").mkdir(parents=True, exist_ok=True)
    hashes = json.loads((ROOT / "configs" / "parquet_sha256.json").read_text())
    sizes = json.loads((ROOT / "configs" / "parquet_sizes.json").read_text())
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        for name, expected in sorted(hashes.items(), reverse=True):
            target = RAW / name
            if target.exists():
                if sha256(target) != expected:
                    raise ValueError(f"Unexpected checksum for {target}. Move it aside and retry.")
                print(name, "verified", flush=True)
                continue
            size = sizes[name]
            parts = [pool.submit(download_part, name, i, min(size, i + BLOCK) - 1, size)
                     for i in range(0, size, BLOCK)]
            for n, task in enumerate(as_completed(parts), 1):
                task.result()
                if n % 5 == 0 or n == len(parts):
                    print(name, n, "/", len(parts), flush=True)
            tmp = target.with_suffix(".parquet.tmp")
            with tmp.open("wb") as stream:
                for task in parts:
                    stream.write(task.result().read_bytes())
            if sha256(tmp) != expected:
                raise ValueError(f"Corrupt download: {name}. Check {RAW / '.parts'} before retry.")
            tmp.replace(target)
            for task in parts:
                task.result().unlink()
            print(name, "verified", flush=True)


if __name__ == "__main__":
    main()
