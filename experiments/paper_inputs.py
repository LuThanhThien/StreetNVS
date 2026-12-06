"""Extract the five synchronized source images from each Waymo TFRecord frame."""

import argparse
import json
from pathlib import Path

from data_processing.tfrecord import records
from experiments.paper_batch import SCENES
from waymo_open_dataset import dataset_pb2


def extract(tfrecord, output, context):
    dst = output / "images"
    dst.mkdir(parents=True, exist_ok=True)
    timestamps = []
    for index, payload in enumerate(records(tfrecord)):
        frame = dataset_pb2.Frame.FromString(payload)
        if frame.context.name != context or (
            timestamps and frame.timestamp_micros <= timestamps[-1]
        ):
            raise ValueError(f"Context or timestamp mismatch at frame {index}")
        if sorted(image.name for image in frame.images) != [1, 2, 3, 4, 5]:
            raise ValueError(f"Incomplete camera set at frame {index}")
        for camera in frame.images:
            # Match the official extractor's convention: original JPEG bytes, .png suffix.
            path = dst / f"{index:06d}_{camera.name - 1}.png"
            path.write_bytes(camera.image)
        timestamps.append(frame.timestamp_micros)
    if len(timestamps) < 81:
        raise ValueError(f"Only {len(timestamps)} frames in {tfrecord}")
    manifest = output / "camera-frames.json"
    partial = manifest.with_suffix(".partial")
    partial.write_text(
        json.dumps(dict(context=context, timestamps_us=timestamps), indent=2)
    )
    partial.replace(manifest)
    print(
        f"{output.name}: {len(timestamps)} complete five-camera timestamps", flush=True
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("raw", type=Path, help="Parent of NNN/v1/segment-*.tfrecord")
    parser.add_argument("output", type=Path)
    parser.add_argument("experiment", type=int, choices=SCENES)
    args = parser.parse_args()
    scene, context = SCENES[args.experiment]
    name = f"{scene:03d}"
    extract(
        args.raw / name / "v1" / f"segment-{context}_with_camera_labels.tfrecord",
        args.output / name,
        context,
    )
