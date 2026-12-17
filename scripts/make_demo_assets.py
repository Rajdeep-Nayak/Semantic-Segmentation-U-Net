"""Build the website's demo video, example inputs and result pictures from held-out data.

    python scripts/make_demo_assets.py --model models/drive_unet.keras --bdd /data/bdd --carla /data/carla

Uses only data the model was not trained on: BDD100K validation photos and CARLA episode 70.
"""
import argparse
import glob
import sys
from pathlib import Path

import h5py
import imageio.v2 as imageio
import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from carla_seg.drive_infer import DriveSegmenter  # noqa: E402


def upscale(frames, k=2):
    return np.stack([np.asarray(Image.fromarray(f).resize((f.shape[1] * k, f.shape[0] * k), Image.LANCZOS))
                     for f in frames])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="models/drive_unet.keras")
    ap.add_argument("--bdd", required=True)
    ap.add_argument("--carla", required=True)
    ap.add_argument("--out", default="assets")
    ap.add_argument("--photos", nargs="*", default=None, help="BDD validation ids to use")
    ap.add_argument("--count", type=int, default=8)
    ap.add_argument("--skip", type=int, default=400, help="skip the validation photos used to pick the epoch")
    a = ap.parse_args()
    out = Path(a.out)
    for sub in ("examples", "example_videos", "results"):
        (out / sub).mkdir(parents=True, exist_ok=True)
    seg = DriveSegmenter(a.model)

    # 1. demo drive: CARLA episode 70, never used for training
    rgb = h5py.File(f"{a.carla}/episode_70.hdf5", "r")["rgb"]
    clip = upscale(rgb[200:500])  # 300 frames, 20 s at 15 fps
    imageio.mimwrite(out / "example_videos" / "carla_drive.mp4", clip, fps=15, codec="libx264",
                     quality=7, pixelformat="yuv420p", macro_block_size=8)
    seg.segment_video(str(out / "example_videos" / "carla_drive.mp4"), str(out / "demo_drive.mp4"),
                      side_by_side=True)
    for i, f in enumerate((rgb[260], rgb[620])):
        Image.fromarray(upscale(f[None])[0]).save(out / "examples" / f"simulator_{i + 1}.png")

    # 2. real photos: BDD100K validation
    files = sorted(glob.glob(f"{a.bdd}/data/images_10k/10k/val/shard_000/*.jpg"))[a.skip:]
    if a.photos:
        files = [f for f in files if Path(f).stem in a.photos]
    for f in files[: a.count]:
        img = np.asarray(Image.open(f).convert("RGB"))
        drawn, _, _ = seg.segment_image(img)
        Image.fromarray(img).resize((640, 360)).save(out / "examples" / f"real_{Path(f).stem}.jpg", quality=88)
        both = np.concatenate([img, drawn], 1)
        Image.fromarray(both).resize((1280, 360)).save(out / "results" / f"real_{Path(f).stem}.jpg", quality=88)
    print("assets written to", out)


if __name__ == "__main__":
    main()
