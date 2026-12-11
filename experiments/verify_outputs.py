"""Check the generated output folders, timestamps, image sizes and file inventory."""

import argparse
from pathlib import Path

import av
from PIL import Image

from experiments.paper_batch import window_starts

COUNTS = (24, 198, 81, 81, 198, 198, 199, 198, 198)
STARTS = ((80,), (0, 117), (80,), (0, 80), (0, 80, 117), (80, 117))
EXTRAS = {
    1: ("lidar-guides.jpg", "streetcrafter-vs-streetnvs.jpg"),
    2: ("window-joins.jpg",),
    3: ("lidar-guides.jpg", "lidar-vs-generated.jpg"),
    4: ("orbit-angles.jpg",),
    5: ("lidar-guides.jpg", "lidar-vs-generated.jpg", "recorded-vs-drone.jpg", "window-joins.jpg"),
    6: ("lidar-vs-generated.jpg", "recorded-vs-drone.jpg", "window-joins.jpg",
        "windows/000080-000160/recorded-vs-drone.jpg"),
}


def video(path, size, count):
    actual = 0
    with path.open("rb") as stream_file, av.open(stream_file) as container:
        stream = container.streams.video[0]
        stream.thread_count = 1
        if stream.average_rate != 10 or (stream.width, stream.height) != size:
            raise ValueError(f"Wrong rate or dimensions in {path}")
        for frame in container.decode(stream):
            if frame.pts * frame.time_base * 10 != actual:
                raise ValueError(f"Incorrect timestamp at frame {actual} in {path}")
            actual += 1
    if actual != count:
        raise ValueError(f"Expected {count} frames, decoded {actual} in {path}")


def images(folder, first, count, size):
    names = [f"{i:06d}.png" for i in range(first, first + count)]
    if sorted(p.name for p in folder.glob("*.png")) != names:
        raise ValueError(f"Incomplete or unexpected PNG sequence in {folder}")
    for name in names:
        with Image.open(folder / name) as image:
            if image.size != size:
                raise ValueError(f"Incorrect dimensions in {folder / name}")
            image.verify()


def verify(number):
    root, = Path("experiments/outputs").glob(f"{number:02d}_*")
    size = (1024, 576) if number >= 6 else (832, 480)
    count = COUNTS[number-1]
    video(root / "00-input-cameras.mp4", (1152, 560), count)
    video(root / "video.mp4", size, count)
    if number == 1:
        video(root / "streetcrafter-vs-streetnvs.mp4", (1024, 324), count)
    if number == 6:
        images(root / "recorded-approach", 0, 80, size)
    if number >= 6:
        video(root / "synchronized-novel-and-five-cameras.mp4", (1920, 1080), count)
    for name in ("inspection.jpg", *EXTRAS.get(number, ())):
        with Image.open(root / name) as image:
            image.verify()
    starts = STARTS[number-1] if number <= 6 else window_starts(count)
    for start in starts:
        window = root / "windows" / f"{start:06d}-{start+80:06d}"
        images(window / "frames", start, 81, size)
        with Image.open(window / "inspection.jpg") as image:
            image.verify()
        video(window / "video.mp4", size, 81)
    print(f"{number:02d}: verified {count} timestamps and {len(starts)} windows", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("experiments", type=int, nargs="*", metavar="1..9")
    for number in parser.parse_args().experiments or range(1, 10):
        if number not in range(1, 10):
            parser.error("Experiment number must be between 1 and 9")
        verify(number)
