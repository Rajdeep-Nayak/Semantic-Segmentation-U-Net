"""Train:  python -m carla_seg.train --data /path/to/lyft-udacity-challenge --out runs/unet

Keeps the checkpoint with the best validation mean IoU (not accuracy), and writes the
split it used to <out>/split.json so evaluation runs on exactly the same test frames.
"""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict
from pathlib import Path

from .data import find_pairs, make_dataset, split_by_group
from .labels import N_CLASSES
from .losses import make_loss
from .model import build_unet


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", required=True, help="folder that contains dataA..dataE")
    p.add_argument("--out", default="runs/unet")
    p.add_argument("--image-size", type=int, default=256)
    p.add_argument("--base-filters", type=int, default=32)
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--epochs", type=int, default=60)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--dice-weight", type=float, default=1.0)
    p.add_argument("--split-by", choices=("auto", "folder", "recording"), default="auto")
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args(argv)

    import tensorflow as tf

    tf.keras.utils.set_random_seed(args.seed)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    train, val, test = split_by_group(find_pairs(args.data), by=args.split_by, seed=args.seed)
    (out / "split.json").write_text(json.dumps(
        {name: [asdict(x) for x in part] for name, part in (("train", train), ("val", val), ("test", test))},
        indent=1))
    print(f"train {len(train)}  val {len(val)}  test {len(test)} frames (no recording in two sets)")

    train_ds = make_dataset(train, args.image_size, args.batch_size, augment=True, shuffle=True, seed=args.seed)
    val_ds = make_dataset(val, args.image_size, args.batch_size)

    model = build_unet((args.image_size, args.image_size, 3), N_CLASSES, args.base_filters)
    miou = tf.keras.metrics.MeanIoU(num_classes=N_CLASSES, sparse_y_true=True, sparse_y_pred=False, name="mean_iou")
    model.compile(optimizer=tf.keras.optimizers.Adam(args.lr), loss=make_loss(N_CLASSES, args.dice_weight),
                  metrics=["accuracy", miou])
    callbacks = [
        tf.keras.callbacks.ModelCheckpoint(str(out / "best.keras"), monitor="val_mean_iou", mode="max",
                                           save_best_only=True),
        tf.keras.callbacks.ReduceLROnPlateau(monitor="val_mean_iou", mode="max", factor=0.3, patience=5,
                                             min_lr=1e-5),
        tf.keras.callbacks.EarlyStopping(monitor="val_mean_iou", mode="max", patience=12),
        tf.keras.callbacks.CSVLogger(str(out / "history.csv")),
    ]
    model.fit(train_ds, validation_data=val_ds, epochs=args.epochs, callbacks=callbacks)
    (out / "config.json").write_text(json.dumps(vars(args), indent=1))
    print(f"best model -> {out / 'best.keras'}")


if __name__ == "__main__":
    main()
