"""Recreate the recorded/front-versus-drone inspection sheets for runs 05 and 06."""

from pathlib import Path
import os

import av
from PIL import Image, ImageDraw, ImageOps

BASE = Path("experiments/outputs")

FRAMES = (80, 120, 160)


def comparison(dst, scene, generated, *, large=False, final=False):
    width, height = (600, 435) if large else (400, 300)
    canvas = Image.new("RGB", (3 * width, 2 * height), (24,) * 3 if large else (25,) * 3)
    pen = ImageDraw.Draw(canvas)
    for column, frame in enumerate(FRAMES):
        with Image.open(scene / "images" / f"{frame:06d}_0.png") as recorded:
            for row, image in enumerate((recorded, generated[frame])):
                tile = ImageOps.contain(image, (width, 400 if large else 263))
                x, y = column * width, row * height
                canvas.paste(tile, (x + (width - tile.width) // 2, y + 30))
                label = ("Recorded front camera", "Final experiment 06 MP4" if final else "Generated drone view")[row]
                caption = f"{label}  |  frame {frame}"
                if large:
                    suffix = " s" if final else " s in full drive"
                    caption = f"{label}   |   frame {frame}   |   {frame/10:.1f}{suffix}"
                pen.text((x + 8, y + 8), caption, fill="white")
    canvas.save(dst / "recorded-vs-drone.jpg", quality=95 if large else 94)


def main():
    scene = Path(os.getenv("STREETNVS_SCENE", "../street_crafter/data/waymo/049"))
    for number in (5, 6):
        root, = BASE.glob(f"{number:02d}_*")
        first = root / "windows/000080-000160"
        generated = {}
        for frame in FRAMES:
            window = first if number == 6 or frame < 117 else root / "windows/000117-000197"
            with Image.open(window / "frames" / f"{frame:06d}.png") as image:
                generated[frame] = image.copy()
        comparison(first if number == 6 else root, scene, generated, large=number == 6)
        if number == 6:
            with av.open(str(root / "video.mp4")) as video:
                video.streams.video[0].thread_count = 1
                decoded = {i: f.to_image() for i, f in enumerate(video.decode(video=0)) if i in FRAMES}
            comparison(root, scene, decoded, large=True, final=True)


if __name__ == "__main__":
    main()
