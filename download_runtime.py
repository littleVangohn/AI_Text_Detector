"""Restore the model and index directories from the public GitHub release."""
import argparse
import hashlib
import json
import shutil
import time
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.request import urlopen

ROOT = Path(__file__).resolve().parent
CACHE = ROOT / "cache" / "runtime-v2"
URL = "https://github.com/littleVangohn/AI_Text_Detector/releases/download/runtime-v2/"


def valid(path, part):
    return (path.is_file() and path.stat().st_size == part["size"]
            and hashlib.sha256(path.read_bytes()).hexdigest() == part["sha256"])


def fetch(part):
    path = CACHE / part["name"]
    if valid(path, part):
        return path
    for attempt in range(5):
        try:
            with urlopen(URL + path.name, timeout=120) as response, path.open("wb") as out:
                shutil.copyfileobj(response, out)
            if not valid(path, part):
                raise OSError(f"Checksum mismatch: {path.name}")
            print("Verified", path.name, flush=True)
            return path
        except OSError:
            if attempt == 4:
                raise
            time.sleep(2 ** attempt)


def restore(name, parts):
    archive = CACHE / (name + ".zip")
    with ThreadPoolExecutor(4) as pool, archive.open("wb") as out:
        for path in pool.map(fetch, parts):
            with path.open("rb") as src:
                shutil.copyfileobj(src, out)
    with zipfile.ZipFile(archive) as z:
        z.extractall(ROOT)
    archive.unlink()
    print("Installed", name)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=["ai", "similarity", "both"], default="both")
    args = parser.parse_args()
    manifest = json.loads((ROOT / "runtime.json").read_text(encoding="utf-8"))
    CACHE.mkdir(parents=True, exist_ok=True)
    for name, parts in manifest.items():
        mode = "ai" if name == "finetuned" else "similarity"
        if args.mode in (mode, "both"):
            restore(name, parts)


if __name__ == "__main__":
    main()
