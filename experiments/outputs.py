"""Save numbered PNGs, a labeled contact sheet, and an MP4 at the measured 10 FPS."""

import json
import os
from pathlib import Path

import cv2
import imageio.v2 as imageio
import numpy as np
from PIL import Image, ImageDraw, ImageOps

from experiments.paper_batch import NUMBER, SCENE, output_dir, window_starts
from experiments.resolution import HEIGHT, WIDTH, HIGH_RES, SIZE

BASE = Path("experiments/outputs")
PILOT = BASE / "01_streetnvs_waymo-049_3m-left_matched-24_832x480"
LONG = BASE / "02_streetnvs_waymo-049_lane-drive_198_832x480"
DRONE = BASE / "03_streetnvs_waymo-049_elevation_81_832x480"
ORBIT = BASE / "04_streetnvs_waymo-049_ego-orbit-360_81_832x480"
SHALLOW = BASE / "05_streetnvs_waymo-049_elevation-20m-10deg_198_832x480"
if HIGH_RES:
    SHALLOW = BASE / f"06_streetnvs_waymo-049_elevation-10m-10deg_198_{SIZE}"
STREETCRAFTER = Path(
    "../street_crafter/experiments/outputs/original-pretrained_waymo-049_author-3m-left_1024x576/frames"
)


def window(camera, start):
    if NUMBER and camera == "low_drone":
        return output_dir(NUMBER) / "windows" / f"{start:06d}-{start+80:06d}"
    root = {"bev": DRONE, "low_drone": SHALLOW, "shallow": SHALLOW, "orbit": ORBIT, "lane": PILOT if start == 80 else LONG}[
        camera
    ]
    return root / "windows" / f"{start:06d}-{start+80:06d}"


def sheet(paths, dest, labels=None):
    indices = np.linspace(0, len(paths) - 1, min(6, len(paths))).round().astype(int)
    canvas = Image.new("RGB", (3 * 320, 2 * 210), (24, 24, 24))
    pen = ImageDraw.Draw(canvas)
    for i, idx in enumerate(indices):
        path = paths[idx]
        x, y = (i % 3) * 320, (i // 3) * 210
        with Image.open(path) as im:
            canvas.paste(ImageOps.contain(im, (320, 184)), (x, y))
        label = f"Waymo {SCENE:03d}   |   frame {int(path.stem)}"
        if labels is not None:
            label += f"   |   {labels[idx]}"
        pen.text((x + 4, y + 187), label, fill="white")
    canvas.save(dest, quality=90)


def lidar_preview(camera, generated=None):
    """Show the LiDAR input and optional generated RGB at three matching camera poses."""
    data = Path("experiments/work") / f"{camera}-080"
    cameras = json.loads((data / "camera_data.json").read_text())["49"]
    poses = np.asarray(cameras[camera]["c2w_per_frame"])
    ego = np.asarray(cameras["0"]["ego_cam_poses"])
    if camera in ("bev", "shallow", "low_drone"):
        values = np.linalg.solve(ego, poses)[:, 2, 3]
        offsets, description, root = (0, 40, 80), "height", (DRONE if camera == "bev" else SHALLOW)
    else:
        recorded = ego @ np.asarray(cameras["0"]["extrinsics"])
        values = np.linalg.norm(poses[:, :3, 3] - recorded[:, :3, 3], axis=1)
        offsets, description, root = (0, 10, 20), "left shift", PILOT
    width, height = 440, 254
    row_height = height + 38
    canvas = Image.new(
        "RGB", (width * 3, row_height * (2 if generated else 1)), (24, 24, 24)
    )
    draw = ImageDraw.Draw(canvas)
    cap = cv2.VideoCapture(str(data / "rgb.mp4"))
    try:
        for column, offset in enumerate(offsets):
            cap.set(cv2.CAP_PROP_POS_FRAMES, offset)
            ok, guide = cap.read()
            if not ok:
                raise ValueError(f"Missing {camera} guide at frame {80 + offset}")
            x = width * column
            rgb = Image.fromarray(cv2.cvtColor(guide, cv2.COLOR_BGR2RGB))
            canvas.paste(
                rgb.resize((width, height), Image.Resampling.BILINEAR), (x, 34)
            )
            pose = f"frame {80 + offset}  |  {description} {values[offset]:.1f} m"
            draw.text((x + 8, 11), f"LiDAR guide  |  {pose}", fill="white")
            if generated:
                with Image.open(generated[offset]) as frame:
                    canvas.paste(
                        frame.resize((width, height), Image.Resampling.LANCZOS),
                        (x, row_height + 34),
                    )
                draw.text(
                    (x + 8, row_height + 11), f"StreetNVS RGB  |  {pose}", fill="white"
                )
    finally:
        cap.release()
    root.mkdir(parents=True, exist_ok=True)
    name = "lidar-vs-generated.jpg" if generated else "lidar-guides.jpg"
    canvas.save(root / name, quality=93)


def comparison_row(path, rgb):
    img = Image.new("RGB", (1024, 324), (24, 24, 24))
    with Image.open(STREETCRAFTER / path.name) as old:
        img.paste(ImageOps.contain(old, (512, 288)), (0, 36))
    img.paste(ImageOps.contain(rgb, (512, 288)), (512, 36))
    draw = ImageDraw.Draw(img)
    draw.text(
        (8, 11),
        f"StreetCrafter diffusion   1024 x 576   |   {int(path.stem)}",
        fill="white",
    )
    draw.text(
        (520, 11),
        f"StreetNVS diffusion   832 x 480   |   {int(path.stem)}",
        fill="white",
    )
    return img


def video(paths, dest, comparison=False):
    partial = dest.with_suffix(".partial.mp4")
    with imageio.get_writer(
        partial,
        fps=10,
        codec="libx264",
        quality=9,
        macro_block_size=1,
        ffmpeg_params=["-threads", "1"],
    ) as writer:
        for path in paths:
            with Image.open(path) as im:
                rgb = im.convert("RGB")
            if comparison:
                rgb = comparison_row(path, rgb)
            writer.append_data(np.asarray(rgb))
    reader = cv2.VideoCapture(str(partial))
    count = 0
    try:
        assert abs(reader.get(cv2.CAP_PROP_FPS) - 10) < 0.01
        while True:
            ok, img = reader.read()
            if not ok:
                break
            assert img.shape[:2] == ((324, 1024) if comparison else (HEIGHT, WIDTH))
            count += 1
    finally:
        reader.release()
    if count != len(paths):
        raise ValueError(f"{dest}: {count} of {len(paths)} frames")
    partial.replace(dest)


def publish_window(camera, start, frames):
    w = window(camera, start)
    dst = w / "frames"
    dst.mkdir(parents=True, exist_ok=True)
    paths = []
    for i, im in enumerate(frames, start):
        assert im.size == (WIDTH, HEIGHT)
        p = dst / f"{i:06d}.png"
        partial = p.with_suffix(".partial.png")
        im.save(partial)
        partial.replace(p)
        paths.append(p)
    if len(paths) != 81:
        raise ValueError(f"Decoded {len(paths)} of 81 frames in window {start}")
    sheet(paths, w / "inspection.jpg")
    video(paths, w / "video.mp4")
    print(f"Window inspection: {w/'inspection.jpg'}", flush=True)


def preview(paths, filename):
    # GIFs are shareable previews. Preserve the elapsed time of the sampled frames.
    picked = paths[:: max(1, len(paths) // 18)]
    images = []
    for p in picked:
        with Image.open(p) as im:
            images.append(im.resize((320, 184), Image.Resampling.LANCZOS))
    previews = Path("experiments/previews")
    previews.mkdir(exist_ok=True)
    ids = [int(p.stem) for p in picked] + [int(paths[-1].stem) + 1]
    images[0].save(
        previews / filename,
        save_all=True,
        append_images=images[1:],
        duration=[(j - i) * 100 for i, j in zip(ids, ids[1:])],
        loop=0,
    )


def finish(name):
    if name == "paper":
        from bisect import bisect_right
        count = int(os.environ["STREETNVS_FRAME_COUNT"])
        starts = window_starts(count)
        paths = [
            window("low_drone", starts[bisect_right(starts, frame) - 1])
            / "frames" / f"{frame:06d}.png"
            for frame in range(count)
        ]
        root = output_dir(NUMBER)
        sheet(paths, root / "inspection.jpg")
        video(paths, root / "video.mp4")
        preview(paths, f"paper-{NUMBER:02d}.gif")
        print(f"Verified {count} frames: {root / 'video.mp4'}", flush=True)
        return
    root = {"pilot": PILOT, "long": LONG, "drone": DRONE, "shallow": SHALLOW, "orbit": ORBIT}[name]
    if name == "shallow" and HIGH_RES:
        camera = "low_drone"
        source = Path(os.getenv("STREETNVS_SCENE", "../street_crafter/data/waymo/049"))
        approach = root / "recorded-approach"
        approach.mkdir(parents=True, exist_ok=True)
        paths = []
        for frame in range(80):
            path = approach / f"{frame:06d}.png"
            with Image.open(source / f"images/{frame:06d}_0.png") as original:
                original.convert("RGB").resize((WIDTH, HEIGHT), Image.Resampling.BILINEAR).save(path)
            paths.append(path)
        paths.extend(
            window(camera, 80 if i < 117 else 117) / "frames" / f"{i:06d}.png"
            for i in range(80, 198)
        )
    elif name in ("long", "shallow"):
        camera = "lane" if name == "long" else ("low_drone" if HIGH_RES else "shallow")
        # The second window starts from the real front pose at 80. For the last
        # window its initial image is the generated view at 117 from that window.
        paths = [
            window(camera, 0 if i < 80 else 80 if i < 117 else 117)
            / "frames"
            / f"{i:06d}.png"
            for i in range(198)
        ]
    else:
        start, end = (100, 124) if name == "pilot" else (80, 161)
        w = window({"pilot": "lane", "drone": "bev", "shallow": "shallow", "orbit": "orbit"}[name], 80)
        paths = [w / "frames" / f"{i:06d}.png" for i in range(start, end)]
    root.mkdir(parents=True, exist_ok=True)
    sheet(paths, root / "inspection.jpg")
    if name == "shallow":
        lidar_preview(camera, paths[80:161])
    if name == "drone":
        lidar_preview("bev", paths)
    if name in ("long", "shallow"):
        sheet(
            [paths[i] for i in (79, 80, 81, 116, 117, 118)], root / "window-joins.jpg"
        )
    if name == "orbit":
        sheet(
            [paths[i] for i in (0, 20, 40, 60, 70, 80)],
            root / "orbit-angles.jpg",
            labels=[
                "0° rear",
                "90° right",
                "180° front",
                "270° left",
                "315° rear-left",
                "360° rear",
            ],
        )
    video(paths, root / "video.mp4")
    if name == "pilot" and STREETCRAFTER.is_dir():
        # Three matched timestamps with the native aspect ratio of each generation.
        comparison = Image.new("RGB", (1024, 3 * 324))
        for row, path in enumerate((paths[0], paths[len(paths) // 2], paths[-1])):
            with Image.open(path) as rgb:
                comparison.paste(comparison_row(path, rgb), (0, row * 324))
        comparison.save(root / "streetcrafter-vs-streetnvs.jpg", quality=94)
        video(paths, root / "streetcrafter-vs-streetnvs.mp4", comparison=True)
    preview(paths, f"highres-{SIZE}.gif" if HIGH_RES else f"{name}.gif")
    print(f"Verified {len(paths)} frames: {root/'video.mp4'}", flush=True)


if __name__ == "__main__":
    import sys

    guide_cameras = {"drone-guides": "bev", "lane-guides": "lane", "shallow-guides": "shallow"}
    if sys.argv[1] in guide_cameras:
        lidar_preview(guide_cameras[sys.argv[1]])
    else:
        finish(sys.argv[1])
