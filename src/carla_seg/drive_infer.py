"""Run the drivable-area model on photos and videos and draw the result.

Colours on the output:
    green   drivable road: where the car can go
    orange  off-road ground (sidewalk, terrain): where it must not go
    red     vehicles
    magenta people
A banner at the top says whether the lane ahead of the car is clear.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .drive_model import INPUT_SHAPE

COLORS = np.array([
    (0, 0, 0),        # background: left as is
    (40, 220, 90),    # drivable: green
    (255, 150, 20),   # off-road: orange
    (235, 35, 35),    # vehicle: red
    (230, 40, 220),   # person: magenta
], dtype=np.float32)
ALPHA = np.array([0.0, 0.45, 0.45, 0.55, 0.6], dtype=np.float32)


@dataclass
class FrameReport:
    drivable_share: float   # share of the "path ahead" zone that is drivable road
    obstacle: str | None    # "vehicle" / "person" if one is inside the path ahead
    status: str             # CLEAR / CAUTION / STOP


def path_zone(h: int, w: int) -> np.ndarray:
    """Trapezoid in front of the car (bottom centre of the frame): the lane it is about to drive into."""
    ys, xs = np.mgrid[0:h, 0:w]
    top, bottom = int(h * 0.55), int(h * 0.92)
    t = np.clip((ys - top) / max(bottom - top, 1), 0, 1)  # 0 at top, 1 at bottom
    half = (0.07 + 0.25 * t) * w  # narrow far away, wide close to the car
    return (ys >= top) & (ys <= bottom) & (np.abs(xs - w / 2) <= half)


def remove_ego_hood(classes: np.ndarray) -> np.ndarray:
    """The camera car's own bonnet looks like a vehicle at the bottom of the frame.

    BDD100K leaves it unlabelled, so the model never learned it is "ours". A wide, flat vehicle blob
    that lies entirely in the bottom quarter of the frame and reaches its last tenth is the hood:
    mark it background. A real car close ahead would stick up higher than that.
    """
    import cv2

    vehicle = (classes == 3).astype(np.uint8)
    n, labels, stats, _ = cv2.connectedComponentsWithStats(vehicle, connectivity=8)
    h, w = classes.shape
    out = classes.copy()
    for i in range(1, n):
        x, y, bw, bh, _ = stats[i]
        if y >= 0.75 * h and y + bh >= 0.9 * h and bw > 0.4 * w:
            out[labels == i] = 0
    return out


class DriveSegmenter:
    def __init__(self, model_path: str):
        import tensorflow as tf

        self.tf = tf
        self.model = tf.keras.models.load_model(model_path, compile=False)
        self.h, self.w = INPUT_SHAPE[:2]

    def predict(self, frames: np.ndarray) -> np.ndarray:
        """frames: (N, H, W, 3) uint8 at any size -> class map (N, H, W) at the same size."""
        tf = self.tf
        small = tf.image.resize(frames.astype("float32"), (self.h, self.w), method="bilinear")
        logits = self.model(small, training=False)
        # resize class scores (not labels) back up, so edges stay smooth
        logits = tf.image.resize(logits, frames.shape[1:3], method="bilinear")
        classes = tf.argmax(logits, -1).numpy().astype(np.uint8)
        return np.stack([remove_ego_hood(c) for c in classes])

    @staticmethod
    def report(classes: np.ndarray) -> FrameReport:
        zone = path_zone(*classes.shape)
        inside = classes[zone]
        drivable = float((inside == 1).mean()) if inside.size else 0.0
        vehicle = float((inside == 3).mean())
        person = float((inside == 4).mean())
        obstacle = "person" if person > 0.01 else "vehicle" if vehicle > 0.04 else None
        if person > 0.01 or vehicle > 0.15 or drivable < 0.35:
            status = "STOP"
        elif obstacle or drivable < 0.7:
            status = "CAUTION"
        else:
            status = "CLEAR"
        return FrameReport(drivable, obstacle, status)

    @staticmethod
    def draw(frame: np.ndarray, classes: np.ndarray, report: FrameReport | None = None,
             show_zone: bool = True) -> np.ndarray:
        import cv2

        a = ALPHA[classes][..., None]
        out = frame.astype(np.float32) * (1 - a) + COLORS[classes] * a
        out = np.clip(out, 0, 255).astype(np.uint8)
        h, w = classes.shape
        if show_zone:
            edge = path_zone(h, w).astype(np.uint8)
            contours, _ = cv2.findContours(edge, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            cv2.drawContours(out, contours, -1, (255, 255, 255), max(1, w // 400), cv2.LINE_AA)
        if report is not None:
            color = {"CLEAR": (40, 200, 90), "CAUTION": (255, 170, 0), "STOP": (230, 40, 40)}[report.status]
            text = f"{report.status}  |  road ahead {report.drivable_share:.0%}"
            if report.obstacle:
                text += f"  |  {report.obstacle} in path"
            scale = max(0.45, w / 1400)
            (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, scale, 2)
            pad = int(10 * scale / 0.6)
            cv2.rectangle(out, (0, 0), (tw + 2 * pad, th + 2 * pad), color, -1)
            cv2.putText(out, text, (pad, th + pad), cv2.FONT_HERSHEY_SIMPLEX, scale, (255, 255, 255), 2, cv2.LINE_AA)
        return out

    def segment_image(self, image: np.ndarray) -> tuple[np.ndarray, FrameReport, dict]:
        image = np.asarray(image)[..., :3]
        classes = self.predict(image[None])[0]
        rep = self.report(classes)
        shares = {name: float((classes == i).mean()) for i, name in
                  enumerate(("background", "drivable", "off_road", "vehicle", "person"))}
        return self.draw(image, classes, rep), rep, shares

    def segment_video(self, src: str, dst: str, max_seconds: float = 20.0, max_width: int = 960,
                      batch: int = 8, side_by_side: bool = False, progress=None) -> dict:
        """Write an H.264 MP4 (plays in every browser). Long videos are cut to max_seconds."""
        import cv2
        import imageio.v2 as imageio

        reader = imageio.get_reader(src)
        meta = reader.get_meta_data()
        fps = float(meta.get("fps") or 25.0)
        max_frames = int(max_seconds * fps)
        n = meta.get("nframes") or 0  # ffmpeg reports inf when it does not know
        total = min(max_frames, int(n)) if np.isfinite(n) and n > 0 else max_frames
        writer = imageio.get_writer(dst, fps=fps, codec="libx264", quality=7, pixelformat="yuv420p",
                                    macro_block_size=8)
        counts = {"CLEAR": 0, "CAUTION": 0, "STOP": 0}
        buf, done = [], 0

        def flush():
            nonlocal done
            frames = np.stack(buf)
            for f, c in zip(frames, self.predict(frames), strict=True):
                rep = self.report(c)
                counts[rep.status] += 1
                drawn = self.draw(f, c, rep)
                writer.append_data(np.concatenate([f, drawn], 1) if side_by_side else drawn)
            done += len(buf)
            buf.clear()
            if progress:
                progress(min(done / max(total, 1), 1.0), desc=f"{done} frames")

        for i, frame in enumerate(reader):
            if i >= max_frames:
                break
            frame = np.asarray(frame)[..., :3]
            if frame.shape[1] > max_width:
                s = max_width / frame.shape[1]
                frame = cv2.resize(frame, (max_width, int(frame.shape[0] * s) // 2 * 2), interpolation=cv2.INTER_AREA)
            buf.append(frame)
            if len(buf) == batch:
                flush()
        if buf:
            flush()
        writer.close()
        reader.close()
        return {"frames": done, "fps": fps, **counts}
