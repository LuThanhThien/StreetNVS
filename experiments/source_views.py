"""Export synchronized recorded camera views for the selected output timestamps."""

import argparse
from pathlib import Path
import os
import tempfile

import av
import cv2
import imageio.v2 as imageio
import numpy as np

CAMERAS = [
    (1, "Front left"),
    (0, "Front"),
    (2, "Front right"),
    (3, "Side left"),
    (4, "Side right"),
]


def verified(path, count):
    if not path.is_file():
        return False
    try:
        with av.open(str(path)) as container:
            stream = container.streams.video[0]
            stream.thread_count = 1
            return (
                stream.average_rate == 10
                and sum(1 for _ in container.decode(stream)) == count
            )
    except (OSError, ValueError):
        return False


def publish(root, first, last, climb):
    source = Path(os.getenv("STREETNVS_SCENE", "../street_crafter/data/waymo/049"))
    count = last - first + 1
    root.mkdir(parents=True, exist_ok=True)
    target = root / "00-input-cameras.mp4"
    if verified(target, count):
        return
    with tempfile.TemporaryDirectory(dir=root) as tmp:
        partial = Path(tmp) / target.name
        with imageio.get_writer(
            partial,
            fps=10,
            codec="libx264",
            quality=8,
            macro_block_size=1,
            ffmpeg_params=["-threads", "1"],
        ) as writer:
            for frame in range(first, last + 1):
                canvas = np.zeros((560, 1152, 3), dtype=np.uint8)
                for index, (camera, label) in enumerate(CAMERAS):
                    path = source / "images" / f"{frame:06d}_{camera}.png"
                    image = cv2.imread(str(path), cv2.IMREAD_REDUCED_COLOR_2)
                    if image is None:
                        raise ValueError(f"Missing source camera image: {path}")
                    scale = min(384 / image.shape[1], 252 / image.shape[0])
                    image = cv2.resize(
                        image, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA
                    )
                    x, y = index % 3 * 384, index // 3 * 280
                    left = x + (384 - image.shape[1]) // 2
                    top = y + (252 - image.shape[0]) // 2
                    canvas[top : top + image.shape[0], left : left + image.shape[1]] = (
                        image
                    )
                    cv2.putText(
                        canvas,
                        label,
                        (x + 8, y + 272),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.58,
                        (255, 255, 255),
                        1,
                        cv2.LINE_AA,
                    )
                captions = [
                    f"Waymo {source.name}  |  Recorded cameras",
                    f"Frame {frame}  |  {(frame-first)/10:.1f} s",
                ]
                if climb is not None:
                    captions.append(f"Drone climb begins at {(climb-first)/10:.1f} s")
                for row, line in enumerate(captions):
                    cv2.putText(
                        canvas,
                        line,
                        (780, 385 + row * 35),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.6,
                        (255, 255, 255),
                        1,
                        cv2.LINE_AA,
                    )
                writer.append_data(cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB))
        if not verified(partial, count):
            raise ValueError(f"Could not verify {count} frames in {partial}")
        partial.replace(target)
    print(f"Verified source cameras: {target}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("first", type=int)
    parser.add_argument("last", type=int)
    parser.add_argument("--climb", type=int)
    args = parser.parse_args()
    cv2.setNumThreads(1)
    publish(args.root, args.first, args.last, args.climb)
