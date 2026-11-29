"""Find exact and near-duplicate radiographs across the DenPAR splits (the evidence behind docs/split-audit.md).

    python scripts/find_duplicates.py --data data/DenPAR/Dataset [--max-bits 20]

Exact copies: same SHA-256. Near copies: 256-bit difference hash within --max-bits.
"""
import argparse
import hashlib
import itertools
import os
import sys

import numpy as np
from PIL import Image

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from closeup.data import SPLITS  # noqa: E402


def dhash256(path):
    a = np.asarray(Image.open(path).convert("L").resize((17, 16), Image.BILINEAR), np.int16)
    return np.packbits((a[:, 1:] > a[:, :-1]).ravel())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--max-bits", type=int, default=20)
    a = ap.parse_args()
    rows = []
    for split, folder in SPLITS.items():
        d = os.path.join(a.data, folder, "Images")
        for f in sorted(os.listdir(d)):
            p = os.path.join(d, f)
            rows.append((split, int(f.split(".")[0]), hashlib.sha256(open(p, "rb").read()).hexdigest(), dhash256(p)))
    found = 0
    for (s1, i1, h1, d1), (s2, i2, h2, d2) in itertools.combinations(rows, 2):
        bits = int(np.unpackbits(d1 ^ d2).sum())
        if h1 == h2 or bits <= a.max_bits:
            found += 1
            print(f"{s1}/{i1}  {s2}/{i2}  {'identical' if h1 == h2 else f'{bits} bits'}")
    print(f"{found} candidate pairs among {len(rows)} radiographs")


if __name__ == "__main__":
    main()
