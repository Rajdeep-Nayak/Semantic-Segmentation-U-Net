"""Segment one image:  python -m carla_seg.predict --model runs/unet/best.keras --image frame.png --out overlay.png"""

from __future__ import annotations

import argparse

import numpy as np


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", required=True)
    p.add_argument("--image", required=True)
    p.add_argument("--out", default="overlay.png")
    p.add_argument("--alpha", type=float, default=0.45)
    args = p.parse_args(argv)

    import matplotlib.pyplot as plt
    import tensorflow as tf

    model = tf.keras.models.load_model(args.model, compile=False)
    size = model.input_shape[1]
    image = tf.image.convert_image_dtype(tf.image.decode_png(tf.io.read_file(args.image), channels=3), tf.float32)
    small = tf.image.resize(image, (size, size))
    pred = np.argmax(model.predict(small[None], verbose=0)[0], axis=-1)
    # back to the original resolution for the overlay
    pred = tf.image.resize(pred[..., None], image.shape[:2], method="nearest").numpy()[..., 0]
    colors = plt.get_cmap("tab20")(pred / 19.0)[..., :3]
    overlay = (1 - args.alpha) * image.numpy() + args.alpha * colors
    plt.imsave(args.out, np.clip(overlay, 0, 1))
    print(f"saved {args.out}")


if __name__ == "__main__":
    main()
