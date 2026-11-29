"""Predict, score and compare the three methods.

    python -m closeup.evaluate predict --method upright --ckpt runs/upright/best.pt --split val --data ... --out preds/
    python -m closeup.evaluate report  --preds preds/ --out results/

Protocol (identical for every method)
  * Tooth regions are the reference tooth outlines ("oracle teeth"), so the comparison isolates HOW a tooth is read,
    not how well teeth are found.
  * Every prediction is assigned to its nearest tooth; crop / upright keep only the peaks that belong to the tooth
    being read. Horizontal-flip test-time averaging for every method.
  * A prediction is correct if it lies within the tolerance of a reference landmark (one-to-one matching).
    Tolerance = twice the median disagreement between repeated annotations in DenPAR (scripts/annotation_spread.py).
  * The decision threshold of each method is chosen on the validation split only; the test split is scored once.
  * 95 % confidence intervals: bootstrap over test radiographs (2,000 resamples).
"""
import argparse
import json
import os

import numpy as np
import torch
from scipy import ndimage
from scipy.optimize import linear_sum_assignment

from . import data as D
from .model import LandmarkNet
from .train import SIZE

KINDS = ("cej", "apex")
TOL = {"cej": 13.8, "apex": 25.1}   # native pixels: 2 x median annotation spread (scripts/annotation_spread.py)
PEAK_DIST = 6                       # window pixels between two peaks
THRESHOLDS = np.round(np.arange(0.05, 0.80, 0.025), 3)


# --------------------------------------------------------------------------------------------- prediction
def peaks(prob, thr=0.05, dist=PEAK_DIST):
    """Local maxima above thr with sub-pixel refinement -> (x, y, score)."""
    mx = ndimage.maximum_filter(prob, size=2 * dist + 1, mode="constant")
    ys, xs = np.nonzero((prob == mx) & (prob > thr))
    lp = np.log(np.clip(prob, 1e-6, 1))
    out = []
    for y, x in zip(ys, xs):
        dx = dy = 0.0
        if 0 < x < prob.shape[1] - 1:
            den = lp[y, x - 1] - 2 * lp[y, x] + lp[y, x + 1]
            dx = 0.5 * (lp[y, x - 1] - lp[y, x + 1]) / den if den < 0 else 0.0
        if 0 < y < prob.shape[0] - 1:
            den = lp[y - 1, x] - 2 * lp[y, x] + lp[y + 1, x]
            dy = 0.5 * (lp[y - 1, x] - lp[y + 1, x]) / den if den < 0 else 0.0
        out.append((x + np.clip(dx, -0.5, 0.5), y + np.clip(dy, -0.5, 0.5), float(prob[y, x])))
    return np.array(out, np.float64).reshape(-1, 3)


def read_window(model, method, rad, k, view):
    """CEJ / apex probabilities in the window, averaged with a horizontal-flip reading."""
    xs = [D.render(method, rad, k, view, flip=f)[0] for f in (False, True)]
    with torch.inference_mode():
        p = torch.sigmoid(model(torch.from_numpy(np.stack(xs)))).numpy()
    return 0.5 * (p[0] + p[1][:, :, ::-1])


def predict_radiograph(model, method, rad):
    h, w = rad["image"].shape
    lab, dist = D.nearest_tooth(rad["label"])
    limit = D.ASSIGN * max(h, w)
    out = {kind: [] for kind in KINDS}
    jobs = [None] if method == "whole" else rad["teeth"]
    for k in jobs:
        view = D.make_view(method, rad, k, SIZE[method])
        prob = read_window(model, method, rad, k, view)
        for c, kind in enumerate(KINDS):
            pk = peaks(prob[c])
            if not len(pk):
                continue
            for (x, y), s in zip(view.to_native(pk[:, :2]), pk[:, 2]):
                if not (0 <= x <= w - 1 and 0 <= y <= h - 1):
                    continue
                xi, yi = int(round(x)), int(round(y))
                owner = int(lab[yi, xi]) if dist[yi, xi] <= limit else 0
                if owner == 0 or (k is not None and owner != k):
                    continue  # not on a tooth, or on a neighbour (that tooth's own window reports it)
                out[kind].append((float(x), float(y), float(s)))
    for kind in KINDS:  # overlapping windows: keep the strongest of near-identical points
        kept = []
        for p in sorted(out[kind], key=lambda p: -p[2]):
            if all((p[0] - q[0]) ** 2 + (p[1] - q[1]) ** 2 > (TOL[kind] / 2) ** 2 for q in kept):
                kept.append(p)
        out[kind] = [[round(v, 3) for v in p] for p in kept]
    return out


def cmd_predict(a):
    torch.set_num_threads(a.threads)
    model = LandmarkNet(pretrained=False)
    st = torch.load(a.ckpt, map_location="cpu", weights_only=True)
    assert st["method"] == a.method, f"checkpoint is for {st['method']}"
    model.load_state_dict(st["model"])
    model.eval()
    res = {}
    ids = D.split_ids(a.data, a.split)[: a.limit or None]
    for n, i in enumerate(ids):
        rad = D.prepare(D.load(a.data, a.split, i))
        res[i] = {"pred": predict_radiograph(model, a.method, rad),
                  "ref": {kind: rad[kind].round(3).tolist() for kind in KINDS}}
        if n % 25 == 0:
            print(f"{a.method} {a.split}: {n + 1}/{len(ids)}", flush=True)
    os.makedirs(a.out, exist_ok=True)
    json.dump(res, open(os.path.join(a.out, f"{a.method}_{a.split}.json"), "w"))


# --------------------------------------------------------------------------------------------- scoring
def match(pred, ref, tol):
    """One-to-one matching within tol -> (true positives, false positives, false negatives, errors of the matches)."""
    pred, ref = np.asarray(pred, float).reshape(-1, 2), np.asarray(ref, float).reshape(-1, 2)
    if not len(pred) or not len(ref):
        return 0, len(pred), len(ref), []
    d = np.linalg.norm(pred[:, None] - ref[None], axis=2)
    r, c = linear_sum_assignment(np.where(d <= tol, d, 1e6))
    ok = d[r, c] <= tol
    tp = int(ok.sum())
    return tp, len(pred) - tp, len(ref) - tp, d[r, c][ok].tolist()


def counts(res, kind, thr):
    """Per-radiograph (tp, fp, fn) and all match errors at threshold thr."""
    rows, errs = [], []
    for v in res.values():
        pred = [p[:2] for p in v["pred"][kind] if p[2] >= thr]
        tp, fp, fn, e = match(pred, v["ref"][kind], TOL[kind])
        rows.append((tp, fp, fn))
        errs += e
    return np.array(rows, float), errs


def prf(rows):
    tp, fp, fn = rows.sum(0)
    p, r = tp / max(tp + fp, 1), tp / max(tp + fn, 1)
    return p, r, 2 * p * r / max(p + r, 1e-9)


def best_threshold(res, kind):
    return max(THRESHOLDS, key=lambda t: prf(counts(res, kind, t)[0])[2])


def bootstrap(a_rows, b_rows=None, n=2000, seed=0):
    """95 % CI of F1 (or of F1(b) - F1(a)) over resampled radiographs."""
    rng = np.random.default_rng(seed)
    out = []
    for _ in range(n):
        ix = rng.integers(0, len(a_rows), len(a_rows))
        fa = prf(a_rows[ix])[2]
        out.append(fa if b_rows is None else prf(b_rows[ix])[2] - fa)
    return [round(float(v), 4) for v in np.percentile(out, [2.5, 97.5])]


def cmd_report(a):
    methods = [m for m in ("whole", "crop", "upright") if os.path.exists(os.path.join(a.preds, f"{m}_test.json"))]
    load = lambda m, s: {int(k): v for k, v in json.load(open(os.path.join(a.preds, f"{m}_{s}.json"))).items()}
    table, rows_of = {}, {}
    for m in methods:
        val, test = load(m, "val"), load(m, "test")
        table[m] = {}
        for kind in KINDS:
            thr = float(best_threshold(val, kind))
            rows, errs = counts(test, kind, thr)
            p, r, f = prf(rows)
            rows_of[(m, kind)] = rows
            table[m][kind] = {"threshold_from_val": thr, "precision": round(p, 4), "recall": round(r, 4),
                              "f1": round(f, 4), "f1_ci95": bootstrap(rows),
                              "median_error_px": round(float(np.median(errs)), 2) if errs else None,
                              "reference_points": int(rows[:, 0].sum() + rows[:, 2].sum())}
    # paired differences: every method is scored on the same test radiographs, in the same order
    diffs = {}
    for base, new in (("whole", "crop"), ("whole", "upright"), ("crop", "upright")):
        if base in table and new in table:
            for kind in KINDS:
                diffs[f"{new}_minus_{base}_{kind}"] = {
                    "delta_f1": round(table[new][kind]["f1"] - table[base][kind]["f1"], 4),
                    "ci95": bootstrap(rows_of[(base, kind)], rows_of[(new, kind)])}
    os.makedirs(a.out, exist_ok=True)
    out = {"split": "test", "radiographs": len(load(methods[0], "test")), "tolerance_px": TOL,
           "methods": table, "differences": diffs}
    json.dump(out, open(os.path.join(a.out, "results.json"), "w"), indent=1)
    print(json.dumps(out, indent=1))


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("predict")
    p.add_argument("--method", choices=list(SIZE), required=True)
    p.add_argument("--ckpt", required=True)
    p.add_argument("--split", choices=["val", "test"], required=True)
    p.add_argument("--data", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--threads", type=int, default=4)
    p.add_argument("--limit", type=int, default=0)
    r = sub.add_parser("report")
    r.add_argument("--preds", required=True)
    r.add_argument("--out", required=True)
    a = ap.parse_args()
    {"predict": cmd_predict, "report": cmd_report}[a.cmd](a)


if __name__ == "__main__":
    main()
