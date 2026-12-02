#!/usr/bin/env python
"""Download the ISIC 2018 Task 1 validation images (100 dermoscopy images, CC0) and
their expert lesion masks into data/isic2018/ (about 240 MB)."""
import sys
import urllib.request
import zipfile
from pathlib import Path

BASE = "https://isic-archive.s3.amazonaws.com/challenges/2018/"
FILES = ["ISIC2018_Task1-2_Validation_Input.zip", "ISIC2018_Task1_Validation_GroundTruth.zip"]


def main(dest="data/isic2018"):
    dest = Path(dest); dest.mkdir(parents=True, exist_ok=True)
    for f in FILES:
        z = dest / f
        if not z.exists():
            print("downloading", BASE + f)
            urllib.request.urlretrieve(BASE + f, z)
        with zipfile.ZipFile(z) as zf:
            zf.extractall(dest)
        print("extracted", f)
    print("done ->", dest.resolve())


if __name__ == "__main__":
    main(*sys.argv[1:])
