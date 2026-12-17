"""Train the fast drivable-area U-Net used by the website.

    python scripts/prepare_drive_data.py --bdd /data/bdd --carla /data/carla --out data/drive
    python -m carla_seg.train_drive --data data/drive --out runs/drive

Trains on a mix of real dashcam photos (BDD100K, 7,000) and CARLA simulator frames, so it
works on real uploads and on simulator video. Each "epoch" is a random sample of
--per-epoch images (75 % real, 25 % simulator); the best checkpoint by validation mean IoU
on the real validation photos is kept.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from .drive_model import DRIVE_CLASSES, IGNORE, N_DRIVE, build_drive_unet, masked_loss
from .metrics import confusion_matrix, per_class_scores, summarize


def evaluate(model, x, y, batch: int = 32) -> dict:
    cm = np.zeros((N_DRIVE, N_DRIVE), np.int64)
    for i in range(0, len(x), batch):
        pred = np.argmax(model.predict(x[i:i + batch].astype("float32"), verbose=0), -1)
        t = y[i:i + batch]
        keep = t != IGNORE
        cm += confusion_matrix(t[keep], pred[keep], N_DRIVE)
    s = per_class_scores(cm)
    return {**summarize(cm), "iou": {c: round(float(v), 4) for c, v in zip(DRIVE_CLASSES, s["iou"], strict=True)},
            "confusion_matrix": cm.tolist()}


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", default="data/drive")
    p.add_argument("--out", default="runs/drive")
    p.add_argument("--epochs", type=int, default=10)
    p.add_argument("--per-epoch", type=int, default=3000)
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--val-limit", type=int, default=400)
    p.add_argument("--seed", type=int, default=0)
    a = p.parse_args(argv)

    import tensorflow as tf

    tf.keras.utils.set_random_seed(a.seed)
    d, out = Path(a.data), Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    real_x, real_y = np.load(d / "bdd_train_x.npy", mmap_mode="r"), np.load(d / "bdd_train_y.npy", mmap_mode="r")
    sim_x, sim_y = np.load(d / "carla_train_x.npy", mmap_mode="r"), np.load(d / "carla_train_y.npy", mmap_mode="r")
    vx, vy = np.load(d / "bdd_val_x.npy")[: a.val_limit], np.load(d / "bdd_val_y.npy")[: a.val_limit]
    cvx, cvy = np.load(d / "carla_val_x.npy"), np.load(d / "carla_val_y.npy")
    rng = np.random.default_rng(a.seed)

    def epoch_batches():
        n_real = int(a.per_epoch * 0.75)
        idx = [("r", i) for i in rng.choice(len(real_x), n_real, replace=False)]
        idx += [("s", i) for i in rng.choice(len(sim_x), a.per_epoch - n_real, replace=len(sim_x) < a.per_epoch)]
        rng.shuffle(idx)
        for k in range(0, len(idx) - a.batch_size + 1, a.batch_size):
            xb = np.stack([(real_x if s == "r" else sim_x)[i] for s, i in idx[k:k + a.batch_size]]).astype("float32")
            yb = np.stack([(real_y if s == "r" else sim_y)[i] for s, i in idx[k:k + a.batch_size]])
            flip = rng.random(len(xb)) < 0.5  # same flip for image and mask
            xb[flip], yb[flip] = xb[flip][:, :, ::-1], yb[flip][:, :, ::-1]
            xb *= rng.uniform(0.75, 1.25, (len(xb), 1, 1, 1))  # brightness
            xb += rng.uniform(-20, 20, (len(xb), 1, 1, 3))  # colour cast
            yield np.clip(xb, 0, 255), yb[..., None].astype("int32")

    model = build_drive_unet()
    steps = a.per_epoch // a.batch_size
    sched = tf.keras.optimizers.schedules.CosineDecay(a.lr, a.epochs * steps, alpha=0.05)
    model.compile(optimizer=tf.keras.optimizers.Adam(sched), loss=masked_loss())

    best, history = -1.0, []
    for ep in range(1, a.epochs + 1):
        losses = [float(model.train_on_batch(xb, yb)) for xb, yb in epoch_batches()]
        real, sim = evaluate(model, vx, vy), evaluate(model, cvx, cvy)
        row = {"epoch": ep, "loss": float(np.mean(losses)), "val_real_miou": real["mean_iou"],
               "val_sim_miou": sim["mean_iou"], "val_real_iou": real["iou"]}
        history.append(row)
        print(json.dumps(row), flush=True)
        if real["mean_iou"] > best:
            best = real["mean_iou"]
            model.save(out / "drive_unet.keras")
            (out / "best_metrics.json").write_text(json.dumps({"epoch": ep, "real": real, "sim": sim}, indent=1))
        (out / "history.json").write_text(json.dumps(history, indent=1))
    print(f"best real-photo validation mean IoU {best:.3f} -> {out / 'drive_unet.keras'}")


if __name__ == "__main__":
    main()
