"""Web demo: where can the car drive?  Run locally with  python app.py  (then open http://127.0.0.1:7860)."""

from __future__ import annotations

import json
import os
import sys
import tempfile
from pathlib import Path

import gradio as gr
import numpy as np

ROOT = Path(__file__).parent
sys.path.insert(0, str(ROOT / "src"))
from carla_seg.drive_infer import DriveSegmenter  # noqa: E402

try:
    # A ZeroGPU Space refuses to start unless some function carries @spaces.GPU. The model is
    # small and runs fine on the Space's CPU, so only this unused stub asks for a GPU. Visitors
    # then never use up a GPU quota (signed-out visitors get almost none).
    import spaces

    @spaces.GPU(duration=10)
    def _gpu_stub():
        return None
except ImportError:  # laptop or CPU Space
    pass

MODEL = os.environ.get("DRIVE_MODEL", str(ROOT / "models" / "drive_unet.keras"))
ASSETS = ROOT / "assets"
seg = DriveSegmenter(MODEL)
metrics = json.loads((ROOT / "models" / "drive_metrics.json").read_text())

LEGEND = """
<div class="legend">
  <span><i style="background:#28dc5a"></i>Drivable road: the car can go here</span>
  <span><i style="background:#ff9614"></i>Off-road (sidewalk, grass): do not drive</span>
  <span><i style="background:#eb2323"></i>Vehicle</span>
  <span><i style="background:#e628dc"></i>Person</span>
  <span><i style="background:none;border:2px solid #555;border-radius:0"></i>
    Path ahead, checked for the CLEAR / CAUTION / STOP banner</span>
</div>
"""
CSS = """
.legend{display:flex;flex-wrap:wrap;gap:14px;font-size:14px;margin:4px 0 8px}
.legend i{display:inline-block;width:14px;height:14px;border-radius:3px;margin-right:6px;vertical-align:-2px}
#hero h1{margin-bottom:0}
"""


def run_image(image):
    if image is None:
        raise gr.Error("Upload a photo first.")
    out, rep, shares = seg.segment_image(image)
    summary = (f"### {rep.status}\n"
               f"- Road ahead that is drivable: **{rep.drivable_share:.0%}**\n"
               f"- Obstacle in the path: **{rep.obstacle or 'none'}**\n"
               f"- Whole picture: drivable {shares['drivable']:.0%} · off-road {shares['off_road']:.0%} · "
               f"vehicles {shares['vehicle']:.0%} · people {shares['person']:.1%}")
    return out, summary


def run_video(path, progress=gr.Progress()):  # noqa: B008 (Gradio injects progress this way)
    if not path:
        raise gr.Error("Upload a video first.")
    dst = tempfile.NamedTemporaryFile(suffix=".mp4", delete=False).name
    stats = seg.segment_video(path, dst, max_seconds=20, progress=progress)
    n = max(stats["frames"], 1)
    summary = (f"Processed **{stats['frames']} frames** (first 20 s max). "
               f"CLEAR {stats['CLEAR'] / n:.0%} · CAUTION {stats['CAUTION'] / n:.0%} · STOP {stats['STOP'] / n:.0%} "
               f"of the time.")
    return dst, summary


def metrics_md() -> str:
    real, sim = metrics["real"], metrics["sim"]
    cm = np.array(sim["confusion_matrix"])
    person_share = cm[4].sum() / cm.sum()
    sim_note = (f"The simulator drive has almost no people ({person_share:.2%} of pixels), so its Person score "
                "rests on a handful of pixels.\n\n") if person_share < 0.005 else ""
    rows = "\n".join(f"| {c} | {real['iou'][c]:.2f} | {sim['iou'][c]:.2f} |" for c in real["iou"])
    return f"""
Measured on photos the model never saw in training: **{metrics['real_images']} real dashcam photos** (BDD100K
validation) and **{metrics['sim_images']} simulator frames** from a CARLA drive that was not used for training.

| | Real photos | Simulator |
|---|---|---|
| Pixel accuracy | {real['pixel_accuracy']:.1%} | {sim['pixel_accuracy']:.1%} |
| **Mean IoU** | **{real['mean_iou']:.2f}** | **{sim['mean_iou']:.2f}** |

| Class | IoU, real | IoU, simulator |
|---|---|---|
{rows}

{sim_note}
IoU = overlap between predicted and true area divided by their union (1.0 is perfect). Mean IoU is the headline
number because pixel accuracy looks high even when small things like people are missed.
"""


def examples(folder: str, exts=(".jpg", ".png", ".mp4")):
    return [str(p) for p in sorted((ASSETS / folder).glob("*")) if p.suffix.lower() in exts]


with gr.Blocks(title="Where can the car drive? U-Net road segmentation") as demo:
    gr.Markdown("# Where can the car drive?\n"
                "A U-Net looks at every pixel of a dashboard-camera frame and marks the road the car can use, "
                "the ground it must avoid, and the vehicles and people in the way. Runs on a plain CPU.",
                elem_id="hero")
    gr.HTML(LEGEND)

    with gr.Tab("Live demo"):
        gr.Markdown("A car driving through the CARLA simulator. Left: the camera. Right: what the model sees, "
                    "frame by frame.")
        gr.Video(str(ASSETS / "demo_drive.mp4"), autoplay=True, loop=True, label="Demo drive", height=420)

    with gr.Tab("Try a photo"):
        with gr.Row():
            img_in = gr.Image(type="numpy", label="Upload a road photo (dashcam view works best)", elem_id="img_in")
            img_out = gr.Image(type="numpy", label="Where to go (green) and where not")
        img_md = gr.Markdown()
        gr.Button("Find the drivable road", variant="primary").click(run_image, img_in, [img_out, img_md])
        gr.Examples(examples("examples"), img_in, [img_out, img_md], fn=run_image, cache_examples=False,
                    label="Or try one of these")

    with gr.Tab("Try a video"):
        with gr.Row():
            vid_in = gr.Video(label="Upload a driving video (first 20 seconds are used)", elem_id="vid_in")
            vid_out = gr.Video(label="Video with drivable area", autoplay=True)
        vid_md = gr.Markdown()
        gr.Button("Process video", variant="primary").click(run_video, vid_in, [vid_out, vid_md])
        gr.Examples(examples("example_videos"), vid_in, label="Or try this clip")

    with gr.Tab("Results"):
        gr.Markdown(metrics_md())
        gr.Markdown("### Model output on photos it never saw (left: photo, right: prediction)")
        for path in examples("results", (".png", ".jpg")):
            gr.Image(path, show_label=False, interactive=False, buttons=["fullscreen"])

    with gr.Tab("How it works"):
        gr.Markdown((ROOT / "docs" / "how_it_works.md").read_text())

if __name__ == "__main__":
    # No server_name here: Gradio reads GRADIO_SERVER_NAME, which Hugging Face Spaces sets to 0.0.0.0.
    # ssr_mode=False: Spaces turns on server-side rendering by default, and there the page
    # came up without its scripts and styles (only the footer showed). Plain client rendering works.
    demo.queue(max_size=8).launch(css=CSS, theme=gr.themes.Soft(), ssr_mode=False)
