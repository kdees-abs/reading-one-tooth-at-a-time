"""Train one method on the DenPAR training split; keep the checkpoint with the lowest validation loss.

    python -m closeup.train --method {whole,crop,upright} --data data/DenPAR/Dataset --out runs/<method>

All methods see about the same number of training windows (--samples), the same network, optimiser, schedule and
intensity augmentation. Only the window differs.
"""
import argparse
import json
import os
import time
import zlib

import numpy as np
import torch

from . import data as D
from .model import LandmarkNet, loss

SIZE = {"whole": 512, "crop": 384, "upright": 384}


class Windows(torch.utils.data.Dataset):
    """One item per radiograph (whole) or per tooth (crop, upright)."""

    def __init__(self, rads, method, augment, seed=0):
        self.rads, self.method, self.augment, self.seed, self.epoch = rads, method, augment, seed, 0
        self.items = [(r, None) for r in range(len(rads))] if method == "whole" else \
            [(r, k) for r, rad in enumerate(rads) for k in rad["teeth"]]

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        r, k = self.items[i]
        rng = np.random.default_rng(zlib.crc32(f"{self.seed}:{self.epoch}:{i}".encode())) if self.augment else None
        view = D.make_view(self.method, self.rads[r], k, SIZE[self.method], rng)
        x, y = D.render(self.method, self.rads[r], k, view, rng, flip=rng is not None and rng.random() < 0.5)
        return torch.from_numpy(x), torch.from_numpy(np.ascontiguousarray(y))


def load_split(root, split):
    return [D.prepare(D.load(root, split, i)) for i in D.split_ids(root, split)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--method", choices=list(SIZE), required=True)
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--samples", type=int, default=25000, help="training windows in total (sets the epochs)")
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--limit", type=int, default=0, help="debug: use only this many radiographs per split")
    a = ap.parse_args()

    torch.manual_seed(a.seed)
    torch.set_num_threads(a.threads)
    os.makedirs(a.out, exist_ok=True)
    t0 = time.time()
    tr, va = load_split(a.data, "train"), load_split(a.data, "val")
    if a.limit:
        tr, va = tr[:a.limit], va[:a.limit]
    ds, vds = Windows(tr, a.method, True, a.seed), Windows(va, a.method, False)
    epochs = max(1, round(a.samples / len(ds)))
    print(f"{a.method}: {len(tr)} train / {len(va)} val radiographs -> {len(ds)} / {len(vds)} windows, "
          f"{epochs} epochs, loaded in {time.time() - t0:.0f}s", flush=True)
    json.dump({**vars(a), "epochs": epochs, "train_windows": len(ds), "val_windows": len(vds),
               "train_ids": [r["id"] for r in tr], "val_ids": [r["id"] for r in va]},
              open(os.path.join(a.out, "run.json"), "w"), indent=1)

    model = LandmarkNet(pretrained=True)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=1e-4)
    steps_per_epoch = -(-len(ds) // a.batch)
    total, step, best = epochs * steps_per_epoch, 0, float("inf")
    vdl = torch.utils.data.DataLoader(vds, batch_size=a.batch, num_workers=a.workers)
    log = open(os.path.join(a.out, "log.jsonl"), "w")
    for ep in range(epochs):
        ds.epoch = ep
        dl = torch.utils.data.DataLoader(ds, batch_size=a.batch, shuffle=True, num_workers=a.workers,
                                         generator=torch.Generator().manual_seed(a.seed * 1000 + ep))
        model.train()
        te, run = time.time(), 0.0
        for x, y in dl:
            warm = min(1.0, (step + 1) / max(1, steps_per_epoch // 2))
            for g in opt.param_groups:  # linear warm-up, then cosine decay
                g["lr"] = a.lr * warm * 0.5 * (1 + np.cos(np.pi * step / total))
            L = loss(model(x), y)
            opt.zero_grad(set_to_none=True)
            L.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step()
            step += 1
            run += L.item() / steps_per_epoch
        model.eval()
        with torch.no_grad():
            vl = float(np.mean([float(loss(model(x), y)) for x, y in vdl]))
        rec = {"epoch": ep, "train_loss": round(run, 4), "val_loss": round(vl, 4), "sec": round(time.time() - te)}
        if vl < best:
            best = vl
            torch.save({"model": model.state_dict(), "epoch": ep, "method": a.method}, os.path.join(a.out, "best.pt"))
            rec["saved"] = True
        print(json.dumps(rec), flush=True)
        log.write(json.dumps(rec) + "\n")
        log.flush()
    print("done", a.out, flush=True)


if __name__ == "__main__":
    main()
