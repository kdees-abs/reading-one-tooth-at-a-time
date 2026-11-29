"""DenPAR reading, the leakage-free split, and the three ways of showing a radiograph to the network.

Every method uses ONE sampling routine, `View`: a square window placed over the radiograph, optionally rotated.

    whole    the window covers the whole radiograph (angle 0)            -> one sample per radiograph
    crop     the window covers one tooth, axis-aligned                   -> one sample per tooth
    upright  the window covers one tooth, turned so its long axis is     -> one sample per tooth
             vertical (the way a clinician holds a single tooth)

Coordinates are native pixels (x, y). Only the public DenPAR dataset is used.
"""
import json
import os

import numpy as np
from PIL import Image
from scipy import ndimage

SPLITS = {"train": "Training", "val": "Validation", "test": "Testing"}

# --------------------------------------------------------------------------------------------- leakage-free split
# Audit of the published DenPAR release (docs/split-audit.md, scripts/find_duplicates.py). Exact and near duplicates
# were found with SHA-256 and a 256-bit perceptual hash; the published test split is always kept intact.
EXCLUDE = {
    33: "annotations rotated 180 degrees relative to the image",
    88: "annotations rotated 180 degrees relative to the image",
    803: "4 boxes but only 3 tooth masks",
    164: "duplicate of 166 (test) - test copy kept",
    853: "validation copy of 852 (test) - test copy kept",
    29: "duplicate of 158 (val) - val copy kept",
    903: "duplicate of 899 (val) - val copy kept",
    1029: "duplicate of 1028 (val) - val copy kept",
    4: "duplicate of 2 (train)",
    315: "duplicate of 314 (train)",
    880: "duplicate of 532 (train)",
    1217: "duplicate of 1198 (train)",
    564: "duplicate of 3 (train)",
    563: "crop of 3 (train)",
    1002: "duplicate of 113 (val) - one copy kept",
    1099: "duplicate pair 1099/1100 with grossly different apex annotations - both dropped",
    1100: "duplicate pair 1099/1100 with grossly different apex annotations - both dropped",
    1256: "duplicate pair 1256/1257 with different tooth masks - both dropped",
    1257: "duplicate pair 1256/1257 with different tooth masks - both dropped",
}

MARGIN = 0.25   # a tooth window = the tooth's box grown by this share of its longest side on every side
ASSIGN = 0.03   # a landmark belongs to its nearest tooth if within this share of the radiograph's longest side
SIGMA = 2.0     # Gaussian radius of a landmark in the network's output (window pixels)


def split_ids(root, split):
    d = os.path.join(root, SPLITS[split], "Images")
    ids = sorted(int(f.split(".")[0]) for f in os.listdir(d) if f.lower().endswith(".jpg"))
    return [i for i in ids if i not in EXCLUDE]


def load(root, split, i):
    """-> image (H x W uint8), label (H x W uint8, tooth k = mask<k>.png), cej (N x 2), apex (M x 2)."""
    base = os.path.join(root, SPLITS[split])
    img = np.asarray(Image.open(os.path.join(base, "Images", f"{i}.jpg")).convert("L"))
    h, w = img.shape
    label = np.zeros((h, w), np.uint8)
    mdir = os.path.join(base, "Masks (Tooth-wise)", str(i))
    for name in sorted(os.listdir(mdir)):
        k = int(name[4:].split(".")[0])
        label[np.asarray(Image.open(os.path.join(mdir, name)).convert("L")) > 127] = k
    kp = json.load(open(os.path.join(base, "Key Points Annotations", f"{i}.json")))
    clamp = lambda a: np.clip(np.asarray(a, np.float64).reshape(-1, 2), 0, [w - 1, h - 1])
    return {"id": i, "image": img, "label": label, "cej": clamp(kp["CEJ_Points"]), "apex": clamp(kp["Apex_Points"])}


def teeth(label, min_px=100):
    return [int(k) for k in np.unique(label) if k and (label == k).sum() >= min_px]


def nearest_tooth(label):
    """For every pixel: the nearest tooth label and the distance to it (0 inside a tooth)."""
    dist, (iy, ix) = ndimage.distance_transform_edt(label == 0, return_indices=True)
    return label[iy, ix], dist


def assign(label, pts, near=None):
    """Tooth label each point belongs to (nearest tooth within ASSIGN x longest side), or 0."""
    if len(pts) == 0:
        return np.zeros(0, int)
    lab, dist = near if near is not None else nearest_tooth(label)
    h, w = label.shape
    xi = np.clip(np.round(pts[:, 0]).astype(int), 0, w - 1)
    yi = np.clip(np.round(pts[:, 1]).astype(int), 0, h - 1)
    return np.where(dist[yi, xi] <= ASSIGN * max(h, w), lab[yi, xi], 0).astype(int)


# --------------------------------------------------------------------------------------------- geometry
def region_points(mask, n=4000):
    """(x, y) of the region's pixels, subsampled but always keeping the extremes."""
    ys, xs = np.nonzero(mask)
    p = np.stack([xs, ys], 1).astype(np.float64)
    if n and len(p) > n:
        keep = set(np.linspace(0, len(p) - 1, n).astype(int))
        keep |= {int(np.argmin(p[:, 0])), int(np.argmax(p[:, 0])), int(np.argmin(p[:, 1])), int(np.argmax(p[:, 1]))}
        p = p[sorted(keep)]
    return p


def long_axis_angle(pts):
    """Rotation (radians) that turns the long axis of a point cloud (its first principal component) vertical."""
    c = pts - pts.mean(0)
    _, v = np.linalg.eigh(c.T @ c)
    vx, vy = v[:, -1]
    return float(np.pi / 2 - np.arctan2(vy, vx))


class View:
    """A size x size window over a radiograph: rotate by `angle` about the region's centre, take the region's box grown
    by `margin`, shift it by `shift` (share of the box), scale it into the window and letterbox."""

    def __init__(self, pts, size, margin=0.0, angle=0.0, shift=(0.0, 0.0)):
        self.size = size
        self.ctr = pts.mean(0)
        self.R = np.array([[np.cos(angle), -np.sin(angle)], [np.sin(angle), np.cos(angle)]])
        r = (pts - self.ctr) @ self.R.T
        (x0, y0), (x1, y1) = r.min(0), r.max(0) + 1
        m = margin * max(x1 - x0, y1 - y0)
        bw, bh = (x1 - x0) + 2 * m, (y1 - y0) + 2 * m
        self.x0, self.y0 = x0 - m + shift[0] * bw, y0 - m + shift[1] * bh
        self.s = size / max(bw, bh)
        self.ox, self.oy = (size - bw * self.s) / 2, (size - bh * self.s) / 2

    def to_view(self, pts):
        r = (np.asarray(pts, np.float64).reshape(-1, 2) - self.ctr) @ self.R.T
        return np.stack([(r[:, 0] - self.x0) * self.s + self.ox, (r[:, 1] - self.y0) * self.s + self.oy], 1)

    def to_native(self, pts):
        q = np.asarray(pts, np.float64).reshape(-1, 2)
        r = np.stack([(q[:, 0] - self.ox) / self.s + self.x0, (q[:, 1] - self.oy) / self.s + self.y0], 1)
        return r @ self.R + self.ctr

    def sample(self, a, order=1):
        """Resample a native (rows, cols) array into the window; zeros outside the radiograph."""
        n = self.size
        ys, xs = np.mgrid[0:n, 0:n].astype(np.float64)
        p = self.to_native(np.stack([xs.ravel(), ys.ravel()], 1))
        return ndimage.map_coordinates(a.astype(np.float32), [p[:, 1].reshape(n, n), p[:, 0].reshape(n, n)],
                                       order=order, mode="constant", cval=0)


def make_view(method, rad, k=None, size=None, rng=None):
    """The window for one training / test sample. rng given -> random augmentation of the window."""
    angle, margin, shift = 0.0, MARGIN, (0.0, 0.0)
    if method == "whole":
        h, w = rad["image"].shape
        pts, margin = np.array([[0, 0], [w - 1, 0], [0, h - 1], [w - 1, h - 1]], np.float64), 0.0
    else:
        pts = rad["pts"][k]
        if method == "upright":
            angle = rad["axis"][k]
    if rng is not None:
        angle += np.deg2rad(rng.uniform(-10, 10))
        if method == "upright" and rng.random() < 0.5:
            angle += np.pi  # the long axis has no direction: the crown may point up or down
        if method == "whole":
            margin, shift = rng.uniform(-0.08, 0.08), tuple(rng.uniform(-0.04, 0.04, 2))
        else:
            margin, shift = rng.uniform(0.12, 0.40), tuple(rng.uniform(-0.06, 0.06, 2))
    return View(pts, size, margin, angle, shift)


# --------------------------------------------------------------------------------------------- network input / target
MEAN = np.array([0.485, 0.456, 0.406], np.float32)[:, None, None]
STD = np.array([0.229, 0.224, 0.225], np.float32)[:, None, None]


def network_input(gray, valid, focus, rng=None):
    """3 x n x n: [image, image, focus]. focus = where the teeth (whole) or this tooth (crop / upright) are."""
    v = valid > 0.5
    x = gray.astype(np.float32)
    lo, hi = np.percentile(x[v], [1, 99]) if v.any() else (0.0, 255.0)
    x = np.clip((x - lo) / max(hi - lo, 1e-6), 0, 1)
    if rng is not None:  # the same intensity augmentation for every method
        x = x * rng.uniform(0.85, 1.15)
        m = x[v].mean() if v.any() else 0.5
        x = np.clip((x - m) * rng.uniform(0.85, 1.15) + m, 0, 1) ** rng.uniform(0.85, 1.15)
        x = np.clip(x + rng.normal(0, 0.02, x.shape), 0, 1)
    x = x * v
    return ((np.stack([x, x, focus.astype(np.float32)]) - MEAN) / STD).astype(np.float32)


def heatmap(pts, n, sigma=SIGMA):
    hm = np.zeros((n, n), np.float32)
    r = int(np.ceil(3 * sigma))
    for x, y in np.asarray(pts).reshape(-1, 2):
        if not (0 <= x <= n - 1 and 0 <= y <= n - 1):
            continue
        x0, x1 = max(0, int(x) - r), min(n, int(x) + r + 2)
        y0, y1 = max(0, int(y) - r), min(n, int(y) + r + 2)
        g = np.exp(-((np.arange(x0, x1)[None] - x) ** 2 + (np.arange(y0, y1)[:, None] - y) ** 2) / (2 * sigma ** 2))
        hm[y0:y1, x0:x1] = np.maximum(hm[y0:y1, x0:x1], g)
    return hm


def prepare(rad):
    """Per-radiograph values every method needs: tooth pixels, long axes, which tooth each landmark belongs to."""
    near = nearest_tooth(rad["label"])
    ks = teeth(rad["label"])
    rad["teeth"] = ks
    rad["pts"] = {k: region_points(rad["label"] == k) for k in ks}
    rad["axis"] = {k: long_axis_angle(rad["pts"][k]) for k in ks}
    rad["cej_tooth"], rad["apex_tooth"] = assign(rad["label"], rad["cej"], near), assign(rad["label"], rad["apex"], near)
    return rad


def render(method, rad, k, view, rng=None, flip=False):
    """Network input and target for one window. Crop / upright: only tooth k's landmarks are targets, and the focus
    channel is that tooth's mask, randomly grown or shrunk in training (a predicted mask is never exact)."""
    n = view.size
    gray = view.sample(rad["image"], 1)
    valid = view.sample(np.ones(rad["image"].shape, np.float32), 0)
    if method == "whole":
        focus = view.sample((rad["label"] > 0).astype(np.float32), 1)
        cej, apex = rad["cej"], rad["apex"]
    else:
        focus = view.sample((rad["label"] == k).astype(np.float32), 1)
        if rng is not None:
            r = int(rng.integers(-3, 5))
            if r > 0:
                focus = ndimage.binary_dilation(focus > 0.5, iterations=r).astype(np.float32)
            elif r < 0:
                er = ndimage.binary_erosion(focus > 0.5, iterations=-r)
                focus = er.astype(np.float32) if er.any() else focus
        cej, apex = rad["cej"][rad["cej_tooth"] == k], rad["apex"][rad["apex_tooth"] == k]
    focus = np.clip(ndimage.gaussian_filter(focus, 2) * 1.5, 0, 1)
    if flip:
        gray, valid, focus = gray[:, ::-1], valid[:, ::-1], focus[:, ::-1]
    x = network_input(gray, valid, focus, rng)

    def pts(p):
        q = view.to_view(p)
        if flip:
            q[:, 0] = n - 1 - q[:, 0]
        return q

    y = np.stack([heatmap(pts(cej), n), heatmap(pts(apex), n)])
    return x, y
