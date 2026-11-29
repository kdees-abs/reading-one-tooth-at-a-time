"""Figures for the README (DenPAR images are CC BY 4.0, Rasnayaka et al.).

    python scripts/make_figures.py --data data/DenPAR/Dataset --results results/results.json --preds preds/ --out figures/
"""
import argparse
import json
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from closeup import data as D  # noqa: E402
from closeup.train import SIZE  # noqa: E402

# reference categorical palette, slots 1-3 (validated all-pairs in light mode); inks are text tokens, not series colours
COL = {"whole": "#257de0", "crop": "#f47230", "upright": "#00b894"}
NAME = {"whole": "Whole radiograph", "crop": "Tooth crop", "upright": "Upright tooth"}
INK, INK2, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "text.color": INK, "axes.labelcolor": INK2,
                     "xtick.color": INK2, "ytick.color": INK2, "axes.edgecolor": AXIS})


def gray_of(x):
    return np.clip(x[0] * 0.229 + 0.485, 0, 1)


def pick_tooth(root, n_search=120):
    """A test radiograph with a clearly tilted, fully annotated tooth (2 CEJ + 1 apex), to show the idea."""
    best = None
    for i in D.split_ids(root, "test")[:n_search]:
        rad = D.prepare(D.load(root, "test", i))
        for k in rad["teeth"]:
            c = rad["pts"][k] - rad["pts"][k].mean(0)
            ev = np.linalg.eigvalsh(c.T @ c)
            if ev[1] / ev[0] >= 6 and (rad["cej_tooth"] == k).sum() == 2 and (rad["apex_tooth"] == k).sum() == 1:
                tilt = abs(np.rad2deg(np.arctan2(np.sin(rad["axis"][k]), np.cos(rad["axis"][k]))))
                tilt = min(tilt, 180 - tilt)
                if 18 <= tilt <= 35 and (best is None or tilt > best[0]):
                    best = (tilt, rad, k)
    return best[1], best[2]


def fig_method(root, out):
    """The three windows over the same test radiograph, reference landmarks drawn."""
    rad, k = pick_tooth(root)
    fig, axes = plt.subplots(1, 3, figsize=(10.5, 3.9), dpi=160)
    for ax, m in zip(axes, ("whole", "crop", "upright")):
        v = D.make_view(m, rad, None if m == "whole" else k, SIZE[m])
        x, _ = D.render(m, rad, None if m == "whole" else k, v)
        ax.imshow(gray_of(x), cmap="gray", vmin=0, vmax=1)
        cej = rad["cej"] if m == "whole" else rad["cej"][rad["cej_tooth"] == k]
        apex = rad["apex"] if m == "whole" else rad["apex"][rad["apex_tooth"] == k]
        for pts, c, mk in ((cej, "#ffd400", "o"), (apex, "#ff3b3b", "^")):
            q = v.to_view(pts)
            ax.scatter(q[:, 0], q[:, 1], s=26, c=c, marker=mk, edgecolors="white", linewidths=0.8)
        if m != "whole":  # outline of the tooth being read
            ax.contour(v.sample((rad["label"] == k).astype(np.float32), 1), levels=[0.5], colors="#ffffff",
                       linewidths=0.9, linestyles="--")
        ax.set_title(NAME[m], fontsize=11, color=INK)
        ax.axis("off")
    fig.text(0.5, 0.015, "Yellow circles: CEJ   ·   Red triangles: root apex   ·   same network, same training budget; "
             "only the view differs", ha="center", fontsize=8.5, color=INK2)
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    fig.savefig(os.path.join(out, "method.png"), facecolor="white")
    plt.close(fig)


def fig_results(results, out):
    r = json.load(open(results))
    methods = [m for m in ("whole", "crop", "upright") if m in r["methods"]]
    kinds = [("cej", "CEJ"), ("apex", "Root apex")]
    fig, ax = plt.subplots(figsize=(6.4, 3.6), dpi=160)
    w, gap = 0.26, 0.02
    for j, m in enumerate(methods):
        xs = np.arange(len(kinds)) + (j - (len(methods) - 1) / 2) * (w + gap)
        f = [r["methods"][m][k]["f1"] for k, _ in kinds]
        lo = [r["methods"][m][k]["f1_ci95"][0] for k, _ in kinds]
        hi = [r["methods"][m][k]["f1_ci95"][1] for k, _ in kinds]
        ax.bar(xs, f, w, color=COL[m], label=NAME[m], zorder=2)
        ax.errorbar(xs, f, yerr=[np.subtract(f, lo), np.subtract(hi, f)], fmt="none", ecolor=INK, elinewidth=1,
                    capsize=3, zorder=3)
        for x, v, h in zip(xs, f, hi):
            ax.text(x, h + 0.015, f"{v:.2f}", ha="center", va="bottom", fontsize=8.5, color=INK)
    ax.set_xticks(range(len(kinds)), [n for _, n in kinds])
    ax.set_ylabel("F1 on DenPAR test (200 radiographs)")
    ax.set_ylim(0, 1)
    ax.yaxis.grid(True, color=GRID, linewidth=0.8, zorder=0)
    ax.set_axisbelow(True)
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    ax.tick_params(axis="y", length=0)
    ax.legend(frameon=False, loc="upper left", ncol=3, fontsize=8.5, bbox_to_anchor=(0, 1.12))
    fig.text(0.99, 0.01, "error bars: 95% bootstrap CI over radiographs", ha="right", fontsize=7.5, color=INK2)
    fig.tight_layout()
    fig.savefig(os.path.join(out, "results.png"), facecolor="white")
    plt.close(fig)


def draw_examples(root, P, thr, out, n=3):
    """Three test radiographs, chosen by rule rather than by eye: the one where the upright view found the most
    extra apices, a typical one (median difference), and the one where the whole-radiograph view did best."""
    from closeup.evaluate import TOL, match
    gain = []
    for i in P["whole"]:
        def hits(m):
            pred = [p[:2] for p in P[m][i]["pred"]["apex"] if p[2] >= thr[m]["apex"]["threshold_from_val"]]
            return match(pred, P[m][i]["ref"]["apex"], TOL["apex"])[0]
        gain.append((hits("upright") - hits("whole"), i))
    g = sorted(gain, key=lambda t: (-t[0], t[1]))
    pick = [g[0][1], g[len(g) // 2][1], g[-1][1]]
    heads = ["Upright view did best", "Typical radiograph", "Whole view did best"]
    fig, axes = plt.subplots(2, n, figsize=(3.3 * n, 7.4), dpi=150)
    for c, i in enumerate(pick):
        rad = D.load(root, "test", i)
        for r, m in enumerate(("whole", "upright")):
            ax = axes[r, c]
            ax.imshow(rad["image"], cmap="gray")
            ref = np.asarray(P[m][i]["ref"]["apex"]).reshape(-1, 2)
            pred = np.asarray([p[:2] for p in P[m][i]["pred"]["apex"]
                               if p[2] >= thr[m]["apex"]["threshold_from_val"]]).reshape(-1, 2)
            ax.scatter(ref[:, 0], ref[:, 1], s=90, facecolors="none", edgecolors="#ffd400", linewidths=1.6)
            ax.scatter(pred[:, 0], pred[:, 1], s=24, c=COL[m], edgecolors="white", linewidths=0.7, marker="^")
            ax.axis("off")
            ax.set_title((heads[c] + "\n" if r == 0 else "") + NAME[m], loc="left", fontsize=9.5, color=INK)
    fig.text(0.5, 0.01, "Root apex · yellow rings: reference · triangles: prediction (threshold chosen on validation)",
             ha="center", fontsize=8.5, color=INK2)
    fig.tight_layout(rect=(0, 0.025, 1, 1))
    fig.savefig(os.path.join(out, "examples.png"), facecolor="white")
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--results")
    ap.add_argument("--preds")
    ap.add_argument("--out", default="figures")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    fig_method(a.data, a.out)
    if a.results:
        fig_results(a.results, a.out)
        if a.preds:
            P = {m: {int(k): v for k, v in json.load(open(os.path.join(a.preds, f"{m}_test.json"))).items()}
                 for m in ("whole", "upright")}
            draw_examples(a.data, P, json.load(open(a.results))["methods"], a.out)
    print("figures written to", a.out)


if __name__ == "__main__":
    main()
