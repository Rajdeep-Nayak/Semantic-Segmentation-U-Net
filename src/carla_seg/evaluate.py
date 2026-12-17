"""Evaluate on the held-out test recordings:  python -m carla_seg.evaluate --run runs/unet

Writes <run>/metrics.json, prints a per-class table in Markdown (paste it into the
README), and saves <run>/predictions.png (input, true mask, predicted mask).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from .data import Pair, make_dataset
from .labels import CLASS_NAMES, N_CLASSES
from .metrics import confusion_matrix, per_class_scores, summarize


def markdown_table(cm: np.ndarray) -> str:
    s = per_class_scores(cm)
    total = cm.sum()
    rows = ["| Class | Share of pixels | IoU | Precision | Recall |", "|---|---|---|---|---|"]
    for c in np.argsort(-s["support"]):
        if s["support"][c] == 0:
            continue
        rows.append(f"| {CLASS_NAMES[c]} | {s['support'][c] / total:.2%} | {s['iou'][c]:.2f} | "
                    f"{s['precision'][c]:.2f} | {s['recall'][c]:.2f} |")
    return "\n".join(rows)


def save_predictions(images, masks, preds, path: Path, n: int = 3) -> None:
    import matplotlib.pyplot as plt

    n = min(n, len(images))
    fig, axes = plt.subplots(n, 3, figsize=(12, 4 * n), squeeze=False)
    for i in range(n):
        axes[i][0].imshow(images[i])
        axes[i][1].imshow(masks[i][..., 0], cmap="tab20", vmin=0, vmax=19, interpolation="nearest")
        axes[i][2].imshow(preds[i], cmap="tab20", vmin=0, vmax=19, interpolation="nearest")
        for ax, title in zip(axes[i], ("Input", "True mask", "Predicted mask"), strict=True):
            ax.set_title(title)
            ax.axis("off")
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run", default="runs/unet")
    p.add_argument("--batch-size", type=int, default=16)
    args = p.parse_args(argv)

    import tensorflow as tf

    run = Path(args.run)
    cfg = json.loads((run / "config.json").read_text())
    test = [Pair(**x) for x in json.loads((run / "split.json").read_text())["test"]]
    model = tf.keras.models.load_model(run / "best.keras", compile=False)

    cm = np.zeros((N_CLASSES, N_CLASSES), dtype=np.int64)
    examples = None  # first batch, kept for the picture
    for images, masks in make_dataset(test, cfg["image_size"], args.batch_size):
        preds = np.argmax(model.predict(images, verbose=0), axis=-1)
        cm += confusion_matrix(masks.numpy(), preds, N_CLASSES)
        if examples is None:
            examples = (images.numpy(), masks.numpy(), preds)

    summary = summarize(cm)
    s = per_class_scores(cm)
    report = {"test_frames": len(test), **summary,
              "per_class_iou": {CLASS_NAMES[c]: (None if np.isnan(v) else float(v)) for c, v in enumerate(s["iou"])},
              "confusion_matrix": cm.tolist()}
    (run / "metrics.json").write_text(json.dumps(report, indent=1))
    save_predictions(*examples, run / "predictions.png")
    print(f"test frames {len(test)} | pixel accuracy {summary['pixel_accuracy']:.3f} | "
          f"mean IoU {summary['mean_iou']:.3f} | mean Dice {summary['mean_dice']:.3f}\n")
    print(markdown_table(cm))


if __name__ == "__main__":
    main()
