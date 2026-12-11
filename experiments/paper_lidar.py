"""Prepare the same stride-10 LiDAR inputs from a complete Waymo v1 recording."""

import argparse
from contextlib import ExitStack
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory

from experiments.paper_batch import SCENES


def components(record, context, directory):
    import pyarrow as pa
    import pyarrow.parquet as pq
    from waymo_open_dataset import dataset_pb2
    from waymo_open_dataset.v2.perception.compat_v1 import context as calibration
    from waymo_open_dataset.v2.perception.compat_v1 import interfaces, lidar, pose
    from data_processing.tfrecord import records

    extractors = {
        "lidar": lidar.LiDARComponentExtractor(),
        "lidar_pose": lidar.LiDARPoseComponentExtractor(),
        "lidar_camera_projection": lidar.LiDARCameraProjectionComponentExtractor(),
    }
    writers = {}
    with ExitStack() as stack:

        def write(name, values):
            for value in values:
                if name not in writers:
                    dst = directory / name / f"{context}.parquet"
                    dst.parent.mkdir(parents=True)
                    writers[name] = stack.enter_context(
                        pq.ParquetWriter(dst, value.schema())
                    )
                writers[name].write_table(
                    pa.Table.from_pylist(
                        [value.to_flatten_dict()], schema=value.schema()
                    )
                )

        for index, payload in enumerate(records(record)):
            frame = dataset_pb2.Frame.FromString(payload)
            if frame.context.name != context:
                raise ValueError(f"Unexpected Waymo context at frame {index}")
            write(
                "vehicle_pose",
                pose.VehiclePoseFrameExtractor()(interfaces.FrameComponentSrc(frame)),
            )
            if index % 10:
                continue
            if index == 0:
                for c in frame.context.laser_calibrations:
                    write(
                        "lidar_calibration",
                        calibration.LiDARCalibrationComponentExtractor()(
                            interfaces.LiDARCalibrationComponentSrc(frame, c)
                        ),
                    )
            for laser in frame.lasers:
                src = interfaces.LiDARComponentSrc(frame, laser)
                for name, extractor in extractors.items():
                    write(name, extractor(src))


def prepare(raw, processed, number):
    scene, context = SCENES[number]
    destination = processed / f"{scene:03d}"
    if (destination / "processing.json").exists():
        saved = json.loads((destination / "processing.json").read_text())
        if saved.get("context") == context and saved.get("status") == "complete":
            return
        raise ValueError(f"Existing incomplete or incompatible scene: {destination}")
    from data_processing.cameras import parse_seq_rawdata
    from data_processing.lidar import save_lidar

    record = (
        raw / destination.name / "v1" / f"segment-{context}_with_camera_labels.tfrecord"
    )
    processed.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=processed) as tmp:
        staged = Path(tmp) / destination.name
        staged.mkdir()
        parse_seq_rawdata(str(record), str(staged))
        parquet = Path(tmp) / "components"
        components(record, context, parquet)
        save_lidar(str(parquet), str(record), str(staged), frame_stride=10)
        count = len(list((staged / "images").glob("*_0.png")))
        frames = sorted(
            p.stem
            for p in (staged / "lidar/background").glob("*.ply")
            if p.stem.isdigit()
        )
        if frames != [f"{i:06d}" for i in range(0, count, 10)]:
            raise ValueError("Missing stride-10 background cloud")
        (staged / "processing.json").write_text(
            json.dumps(
                dict(
                    context=context,
                    scene_id=scene,
                    frame_count=count,
                    lidar_stride=10,
                    status="complete",
                ),
                indent=2,
            )
        )
        staged.rename(destination)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("raw", type=Path)
    p.add_argument("processed", type=Path)
    p.add_argument("number", choices=SCENES, type=int)
    args = p.parse_args()
    os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
    os.environ.setdefault("TF_NUM_INTRAOP_THREADS", "1")
    os.environ.setdefault("TF_NUM_INTEROP_THREADS", "1")
    prepare(args.raw, args.processed, args.number)
