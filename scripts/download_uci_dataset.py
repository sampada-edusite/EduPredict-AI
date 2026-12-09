"""Download the UCI Student Performance dataset (CC BY 4.0) into data/raw/uci/.

Source: P. Cortez and A. Silva (2008). UCI Machine Learning Repository.
https://archive.ics.uci.edu/dataset/320/student+performance  (DOI 10.24432/C5TG7T)

The records are anonymised (no names or IDs).  Afterwards version it with:  dvc add data/raw/uci
"""
from __future__ import annotations

import io
import sys
import urllib.request
import zipfile
from pathlib import Path

URL = "https://archive.ics.uci.edu/static/public/320/student+performance.zip"
DEST = Path(__file__).resolve().parents[1] / "data" / "raw" / "uci"
WANTED = {"student-mat.csv", "student-por.csv", "student.txt"}


def main() -> int:
    DEST.mkdir(parents=True, exist_ok=True)
    print(f"Downloading {URL} ...")
    with urllib.request.urlopen(URL, timeout=60) as resp:
        outer = zipfile.ZipFile(io.BytesIO(resp.read()))
    inner = zipfile.ZipFile(io.BytesIO(outer.read("student.zip")))
    for member in inner.namelist():
        name = Path(member).name
        if name in WANTED:
            (DEST / name).write_bytes(inner.read(member))
            print(f"  saved {DEST / name}")
    missing = WANTED - {p.name for p in DEST.iterdir()}
    if missing:
        print(f"Missing files: {missing}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
