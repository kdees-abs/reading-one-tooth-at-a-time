"""How much do two annotations of the SAME radiograph disagree? DenPAR contains a few radiographs twice (exact
duplicates, found in the split audit), each annotated separately. The median distance between matched landmarks of
the two copies is the annotation spread; the evaluation tolerance is twice that.

    python scripts/annotation_spread.py --data data/DenPAR/Dataset
"""
import argparse
import os
import sys

import numpy as np
from scipy.optimize import linear_sum_assignment

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from closeup import data as D  # noqa: E402

# (id, split) pairs of exact duplicates in the published release (docs/split-audit.md); crops are left out
PAIRS = [((164, "train"), (166, "test")), ((853, "val"), (852, "test")), ((29, "train"), (158, "val")),
         ((903, "train"), (899, "val")), ((1029, "train"), (1028, "val")), ((4, "train"), (2, "train")),
         ((315, "train"), (314, "train")), ((880, "train"), (532, "train")), ((1217, "train"), (1198, "train")),
         ((564, "train"), (3, "train")), ((1002, "val"), (113, "val")), ((1099, "train"), (1100, "train")),
         ((1256, "train"), (1257, "train"))]


def find_split(root, i):
    for s in D.SPLITS:
        if os.path.exists(os.path.join(root, D.SPLITS[s], "Images", f"{i}.jpg")):
            return s
    return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    a = ap.parse_args()
    dist = {"cej": [], "apex": []}
    used = 0
    for (i, _), (j, _) in PAIRS:
        si, sj = find_split(a.data, i), find_split(a.data, j)
        if si is None or sj is None:
            continue
        A, B = D.load(a.data, si, i), D.load(a.data, sj, j)
        if A["image"].shape != B["image"].shape or np.abs(A["image"].astype(int) - B["image"].astype(int)).mean() > 2:
            print(f"skip {i}/{j}: the two copies are not pixel-identical")
            continue
        used += 1
        for kind in dist:
            p, q = A[kind], B[kind]
            if len(p) and len(q):
                d = np.linalg.norm(p[:, None] - q[None], axis=2)
                r, c = linear_sum_assignment(d)
                dist[kind] += d[r, c].tolist()
    print(f"{used} duplicate pairs used")
    for kind, v in dist.items():
        v = np.array(v)
        print(f"{kind}: {len(v)} matched pairs, median spread {np.median(v):.1f} px "
              f"-> tolerance {2 * np.median(v):.1f} px (p75 {np.percentile(v, 75):.1f}, p90 {np.percentile(v, 90):.1f})")


if __name__ == "__main__":
    main()
