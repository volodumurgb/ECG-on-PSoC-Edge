"""Download PhysioNet Pulse Transit Time PPG v1.1.0 WFDB files and verify SHA-256."""
import hashlib
import pathlib
import sys
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor

BASE = "https://physionet.org/files/pulse-transit-time-ppg/1.1.0/"
OUT = pathlib.Path(__file__).resolve().parents[2] / "data" / "ptt"


def fetch(name, digest=None):
    path = OUT / name
    if not (path.exists() and (digest is None or sha(path) == digest)):
        part = path.with_name(path.name + ".part")
        for attempt in range(8):
            try:
                urllib.request.urlretrieve(BASE + name, part)
                if digest and sha(part) != digest:
                    raise RuntimeError(f"checksum mismatch: {name}")
                break
            except (OSError, RuntimeError):  # PhysioNet resets connections; URLError is an OSError
                if attempt == 7:
                    raise
                time.sleep(2 ** attempt)
        part.replace(path)
    return path


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    sums = dict(line.split()[::-1] for line in fetch("SHA256SUMS.txt").read_text().splitlines() if line.strip())
    fetch("LICENSE.txt", sums.get("LICENSE.txt"))
    fetch("README.txt", sums.get("README.txt"))
    names = sorted(n for n in sums if "/" not in n and n.endswith((".hea", ".dat", ".atr")))
    if len(names) != 198:
        sys.exit(f"expected 198 WFDB files, found {len(names)}")
    with ThreadPoolExecutor(3) as pool:
        for i, _ in enumerate(pool.map(lambda n: fetch(n, sums[n]), names), 1):
            if i % 33 == 0:
                print(f"{i}/{len(names)}", flush=True)
    print("done: all checksums verified")


if __name__ == "__main__":
    main()
