"""Find image/mask pairs, split them without leakage, and build tf.data pipelines.

Leakage: the frames come from continuous driving recordings, so frame 50 and frame 51
are almost the same picture. The 2024 notebook split frames at random, which puts
near-copies of test frames into training and inflates test scores. Here whole
recordings go to one side of the split: by default each dataA..dataE folder is a
group, and inside a single folder the file-name prefix (F6 in F6-50.png) is the group.
"""

from __future__ import annotations

import random
import re
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class Pair:
    image: str
    mask: str
    group: str


def find_pairs(root: str | Path) -> list[Pair]:
    """Every CameraRGB/<name>.png with a matching CameraSeg/<name>.png under root."""
    root = Path(root)
    pairs = []
    for rgb_dir in sorted(root.rglob("CameraRGB")):
        seg_dir = rgb_dir.parent / "CameraSeg"
        folder = rgb_dir.parent.name
        for img in sorted(rgb_dir.glob("*.png")):
            mask = seg_dir / img.name
            if mask.exists():
                pairs.append(Pair(str(img), str(mask), f"{folder}/{recording_id(img.name)}"))
    if not pairs:
        raise FileNotFoundError(f"no CameraRGB/CameraSeg pairs under {root}")
    return pairs


def recording_id(filename: str) -> str:
    """'F6-50.png' -> 'F6', '02_00_000.png' -> '02_00'."""
    stem = Path(filename).stem
    m = re.match(r"^(.*)[-_]\d+$", stem)
    return m.group(1) if m else stem


def split_by_group(pairs: list[Pair], val_frac: float = 0.15, test_frac: float = 0.15,
                   by: str = "auto", seed: int = 0) -> tuple[list[Pair], list[Pair], list[Pair]]:
    """Split so that no recording (or folder) appears in more than one of train/val/test.

    by="folder": groups are dataA..dataE. by="recording": groups are recordings.
    by="auto": folder if there are at least 3 folders, else recording.
    """
    def key(p: Pair) -> str:
        folder = p.group.split("/")[0]
        if by == "folder":
            return folder
        if by == "recording":
            return p.group
        return folder if n_folders >= 3 else p.group

    n_folders = len({p.group.split("/")[0] for p in pairs})
    groups: dict[str, list[Pair]] = defaultdict(list)
    for p in pairs:
        groups[key(p)].append(p)
    names = sorted(groups)
    if len(names) < 3:
        raise ValueError(f"need at least 3 groups to split, found {len(names)}: {names}")
    random.Random(seed).shuffle(names)

    total = len(pairs)
    test, val, train = [], [], []
    for name in names:  # fill test, then val, then the rest is train
        if len(test) < test_frac * total and not (val or train):
            test += groups[name]
        elif len(val) < val_frac * total and not train:
            val += groups[name]
        else:
            train += groups[name]
    if not train or not val or not test:
        raise ValueError("split left an empty set; use smaller fractions or by='recording'")
    return train, val, test


def make_dataset(pairs: list[Pair], image_size: int = 256, batch_size: int = 16,
                 augment: bool = False, shuffle: bool = False, seed: int = 0):
    import tensorflow as tf

    def load(image_path, mask_path):
        image = tf.image.decode_png(tf.io.read_file(image_path), channels=3)
        image = tf.image.convert_image_dtype(image, tf.float32)
        image = tf.image.resize(image, (image_size, image_size), method="bilinear")
        mask = tf.image.decode_png(tf.io.read_file(mask_path), channels=3)[..., :1]  # class id in red channel
        mask = tf.image.resize(mask, (image_size, image_size), method="nearest")
        return image, tf.cast(mask, tf.int32)

    def aug(image, mask):
        flip = tf.random.uniform(()) > 0.5  # same flip for image and mask
        image = tf.cond(flip, lambda: tf.image.flip_left_right(image), lambda: image)
        mask = tf.cond(flip, lambda: tf.image.flip_left_right(mask), lambda: mask)
        image = tf.image.random_brightness(image, 0.15)
        image = tf.image.random_contrast(image, 0.8, 1.2)
        return tf.clip_by_value(image, 0.0, 1.0), mask

    ds = tf.data.Dataset.from_tensor_slices(([p.image for p in pairs], [p.mask for p in pairs]))
    ds = ds.map(load, num_parallel_calls=tf.data.AUTOTUNE).cache()
    if shuffle:
        ds = ds.shuffle(len(pairs), seed=seed)
    if augment:
        ds = ds.map(aug, num_parallel_calls=tf.data.AUTOTUNE)
    return ds.batch(batch_size).prefetch(tf.data.AUTOTUNE)
