#!/usr/bin/env python3
"""Download the data of the three notebooks from Zenodo and unpack them where the notebooks read them.

    python download_data.py              # all three experiments: 936 MB to download, 4.4 GB unpacked
    python download_data.py L63 DS       # only some of them (L63, DS, L96)

The data are the Zenodo record https://doi.org/10.5281/zenodo.24830191 (CC BY 4.0). Every archive is checked against
its MD5 before it is unpacked at the repository root, into Lorenz63/L63-data, DoubleScroll/DS-data or
Lorenz96/L96-data; the archive is deleted afterwards. An experiment whose data folder is already there is skipped:
delete the folder to download it again. Only the Python standard library is used.
"""
import hashlib
import sys
import urllib.request
import zipfile
from pathlib import Path

RECORD = "https://zenodo.org/records/24830191/files"
ROOT = Path(__file__).resolve().parent
DATA = {                                   # experiment: (archive, the folder it unpacks to, MD5 of the archive)
    "L63": ("L63-data.zip", "Lorenz63/L63-data", "bd9fc3fe1fc6819175130bee15a952a6"),
    "DS": ("DS-data.zip", "DoubleScroll/DS-data", "7f2bf63245e25116f5a124bc0da75986"),
    "L96": ("L96-data.zip", "Lorenz96/L96-data", "9881ba9315d7ef757f2e5f82cf2b50ae"),
}


def md5(path):
    h = hashlib.md5()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def fetch(url, dest):
    with urllib.request.urlopen(url) as r, open(dest, "wb") as f:
        size, done = int(r.headers.get("Content-Length", 0)), 0
        for chunk in iter(lambda: r.read(1 << 20), b""):
            f.write(chunk)
            done += len(chunk)
            print(f"\r  {dest.name}: {done / 1e6:.0f} of {size / 1e6:.0f} MB", end="", flush=True)
    print()


names = sys.argv[1:] or list(DATA)
unknown = [n for n in names if n not in DATA]
if unknown:
    sys.exit(f"unknown experiment(s) {' '.join(unknown)}: choose from {' '.join(DATA)}")
for name in names:
    archive, folder, want = DATA[name]
    if (ROOT / folder).exists():
        print(f"{folder} is already there: skipped (delete it to download it again)")
        continue
    zp = ROOT / archive
    if not zp.exists() or md5(zp) != want:            # an archive left by an interrupted run is used if it is whole
        fetch(f"{RECORD}/{archive}?download=1", zp)
    if md5(zp) != want:
        sys.exit(f"{archive}: the MD5 does not match the record (an incomplete download?); run again")
    with zipfile.ZipFile(zp) as z:
        if not all(m.startswith(folder + "/") for m in z.namelist()):
            sys.exit(f"{archive}: holds files outside {folder}; not unpacked")
        z.extractall(ROOT)
    zp.unlink()
    print(f"{folder}: ready")
