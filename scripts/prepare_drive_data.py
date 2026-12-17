"""Build the training arrays for the drivable-area model (192x320, 5 classes).

Sources (both free to download):
- BDD100K semantic segmentation, 10K subset (real dashcam photos, 19 Cityscapes-style classes):
  https://huggingface.co/datasets/dronefreak/BDD100K-Semantic-Segmentation  (BDD100K data license)
- CARLA driving episodes (simulator frames + ground-truth segmentation, MIT license):
  https://huggingface.co/datasets/nightmare-nectarine/segmentation-carla-driving

    python scripts/prepare_drive_data.py --bdd /data/bdd --carla /data/carla --out data/drive
"""

import argparse
import glob
import os
from concurrent.futures import ProcessPoolExecutor

import h5py
import numpy as np
from PIL import Image

H, W = 192, 320
# project classes: 0 background, 1 drivable road, 2 off-road (sidewalk/terrain), 3 vehicle, 4 person, 255 ignore
BDD = np.zeros(256, np.uint8)
BDD[255] = 255
BDD[0] = 1  # road
BDD[[1, 9]] = 2  # sidewalk, terrain
BDD[[11, 12]] = 4  # person, rider
BDD[13:19] = 3  # car, truck, bus, train, motorcycle, bicycle
# CARLA uses the Cityscapes colour palette in its segmentation images
CARLA = {(128, 64, 128): 1, (157, 234, 50): 1, (244, 35, 232): 2, (152, 251, 152): 2, (81, 0, 81): 2,
         (0, 0, 142): 3, (0, 0, 70): 3, (0, 60, 100): 3, (0, 0, 230): 3, (119, 11, 32): 3, (0, 80, 100): 3,
         (220, 20, 60): 4, (255, 0, 0): 4}
CARLA_EPISODES = {"train": (["episode_0", "episode_10", "episode_25", "episode_40"], 3), "val": (["episode_70"], 5)}


def bdd_one(img: str):
    lab = img.replace("images_10k/10k", "seg_maps/labels").replace(".jpg", "_train_id.png")
    x = np.asarray(Image.open(img).convert("RGB").resize((W, H), Image.BILINEAR))
    y = BDD[np.asarray(Image.open(lab).resize((W, H), Image.NEAREST))]
    return x, y


def carla_map(seg: np.ndarray) -> np.ndarray:
    code = (seg[..., 0].astype(np.int32) << 16) | (seg[..., 1].astype(np.int32) << 8) | seg[..., 2]
    y = np.zeros(seg.shape[:2], np.uint8)
    for (r, g, b), c in CARLA.items():
        y[code == ((r << 16) | (g << 8) | b)] = c
    return y


def save(out: str, name: str, xs, ys):
    np.save(f"{out}/{name}_x.npy", np.stack(xs))
    np.save(f"{out}/{name}_y.npy", np.stack(ys))
    print(name, len(xs), flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bdd", required=True)
    ap.add_argument("--carla", required=True)
    ap.add_argument("--out", default="data/drive")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    for split in ("train", "val"):
        files = sorted(glob.glob(f"{a.bdd}/data/images_10k/10k/{split}/shard_000/*.jpg"))
        with ProcessPoolExecutor(4) as ex:
            res = list(ex.map(bdd_one, files, chunksize=64))
        save(a.out, f"bdd_{split}", [r[0] for r in res], [r[1] for r in res])
    for split, (episodes, step) in CARLA_EPISODES.items():
        xs, ys = [], []
        for e in episodes:  # consecutive frames are near-copies, so keep every `step`-th
            f = h5py.File(f"{a.carla}/{e}.hdf5", "r")
            for rgb, seg in zip(f["rgb"][::step], f["segmentation"][::step], strict=True):
                xs.append(np.asarray(Image.fromarray(rgb).resize((W, H), Image.BILINEAR)))
                ys.append(np.asarray(Image.fromarray(carla_map(seg)).resize((W, H), Image.NEAREST)))
        save(a.out, f"carla_{split}", xs, ys)


if __name__ == "__main__":
    main()
