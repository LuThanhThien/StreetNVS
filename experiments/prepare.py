"""Prepare StreetNVS conditioning windows from an extracted Waymo scene."""

import argparse
import csv
import json
import os
from pathlib import Path
import shutil
from types import SimpleNamespace

import cv2
import numpy as np
import torch
from data_processing.export import run_ffmpeg
from data_processing.geometry import (
    get_lane_shift_direction,
    load_calibration,
    load_ego_poses,
)
from data_processing.render import (
    Renderer,
    create_bev_camera_pose,
    create_elevate_camera_pose,
)

from experiments.paper_batch import NUMBER, SCENE, WORK, window_starts
N = 81
DEFAULT_SCENE = Path("../street_crafter/data/waymo/049")
DRONE_HEIGHT = {"shallow": 20, "low_drone": 10}
STARTS = {"lane": (80, 0, 117), "bev": (80,), "shallow": (0, 80, 117), "low_drone": (80, 117), "orbit": (0, 80)}
ORBIT_HEIGHT = 8.0
ORBIT_RADIUS = 12.0


def orbit_pose(frame, ego, front):
    # The approach ends at exactly the starting camera of the full orbit.
    pitch = np.degrees(np.arctan2(ORBIT_HEIGHT, ORBIT_RADIUS))
    if frame < 80:
        progress = 0.5 - 0.5 * np.cos(np.pi * frame / 80)
        return create_elevate_camera_pose(
            ego, front, progress, ORBIT_HEIGHT, pitch, -ORBIT_RADIUS
        )
    angle = 2 * np.pi * min(frame - 80, 80) / 80
    c, s = np.cos(angle), np.sin(angle)
    yaw = np.eye(4)
    yaw[:2, :2] = ((c, -s), (s, c))
    return create_bev_camera_pose(ego @ yaw, ORBIT_HEIGHT, -ORBIT_RADIUS, pitch)


class WaymoRenderer(Renderer):
    """Use upstream visibility, actor alignment, sampling and rasterization for both paths."""

    def _pose_for_frame(self, traj, frame, count, ego_pose, ego_poses, front):
        if traj == "orbit":
            return orbit_pose(frame, ego_pose, front)
        if traj == "shallow" or (NUMBER and traj == "low_drone"):
            return super()._pose_for_frame(
                "bev", min(frame, N - 1), N, ego_pose, ego_poses, front
            )
        if traj in ("bev", "low_drone"):
            return super()._pose_for_frame(
                "bev", min(max(frame - 80, 0), N - 1), N, ego_pose, ego_poses, front
            )
        # Return to the real camera at frame 80, the authors' I2V anchor for the comparison.
        # Hold exactly the StreetCrafter 3 m left shift over all 24 compared poses.
        if frame < 80:
            fraction = min(frame / 20, 1.0, (80 - frame) / 20)
        else:
            fraction = min((frame - 80) / 20, 1.0)
        shifted = ego_pose.copy()
        shifted[:3, 3] -= (
            3.0
            * (0.5 - 0.5 * np.cos(np.pi * fraction))
            * get_lane_shift_direction(ego_poses, frame)
        )
        return shifted @ front

    def _save_depth_outputs(self, maps, directory, cam, low, high):
        for start in (window_starts(len(maps)) if NUMBER else STARTS[cam]):
            window = maps[start : start + N]
            dst = Path(directory) / f"depth-{start}"
            dst.mkdir(exist_ok=True)
            lo = min(float(m[m > 0].min()) for m in window if np.any(m > 0))
            hi = max(float(m.max()) for m in window)
            super()._save_depth_outputs(window, str(dst), cam, lo, hi)


def prepare(source, camera):
    source = source.resolve()
    if source.name != f"{SCENE:03d}" or os.getenv("PYTHONHASHSEED") != "0":
        raise ValueError("Selected scene directory and PYTHONHASHSEED=0 are required")
    ego, exposures = load_ego_poses(str(source))
    exts, ks = load_calibration(str(source))
    assert exposures.shape[:2] == (5, len(ego))
    if not NUMBER:
        assert len(ego) == 198
    WORK.mkdir(parents=True, exist_ok=True)
    target = WORK / f"rendered-{camera}"
    if not (target / "complete").exists():
        args = SimpleNamespace(
            processed=source.parent,
            output=target,
            num_frames=len(ego),
            trajectories=[camera],
            ratio=0.01,
            point_scale=0.02,
            stride=10,
            gpu=0,
            bev_height=DRONE_HEIGHT.get(camera, 60),
            bev_pitch=10 if camera in DRONE_HEIGHT else 60,
            bev_backward=-5,
            lane_shift=7,
        )
        WaymoRenderer(args).render_one(SCENE)
        (target / "complete").touch()
    record = json.loads((target / "camera_data.json").read_text())["trajectories"][
        camera
    ]
    if camera in DRONE_HEIGHT:
        poses = np.asarray(record["c2w_per_frame"])
        held_start = 160 if camera == "low_drone" and not NUMBER else 80
        relative = np.linalg.solve(exposures[0, held_start:], poses[held_start:])
        if camera == "low_drone":
            first = 0 if NUMBER else 80
            np.testing.assert_allclose(poses[first], exposures[0, first] @ exts[0], atol=1e-6)
        np.testing.assert_allclose(relative[:, :3, 3], np.tile([-5, 0, DRONE_HEIGHT[camera]], (len(relative), 1)), atol=1e-6)
        pitch = np.rad2deg(np.arcsin(-relative[:, 2, 2]))
        np.testing.assert_allclose(pitch, 10, atol=1e-5)
        print(f"Verified held poses: {DRONE_HEIGHT[camera]} m high, 10 degrees down, 5 m behind", flush=True)
    for start in (window_starts(len(ego)) if NUMBER else STARTS[camera]):
        dest = WORK / f"{camera}-{start:03d}"
        if (dest / "ready").is_file():
            continue
        ref = dest / "references"
        ref.mkdir(parents=True, exist_ok=True)
        # Preserve the upstream per-window depth normalization, mask polarity and H.264 export.
        for kind in ("rgb", "mask", "depth"):
            root = target / f"depth-{start}" if kind == "depth" else target
            first = 0 if kind == "depth" else start
            filters = (
                f"trim=start_frame={first}:end_frame={first+N},setpts=PTS-STARTPTS"
            )
            if kind == "mask":
                filters += ",negate"
            run_ffmpeg(
                ["-i", root / f"render_{kind}_{camera}.mp4", "-vf", filters],
                dest / f"{kind}.mp4",
                N,
            )
        shutil.copyfile(
            target / f"depth-{start}/depth_normalization_{camera}.json",
            dest / "depth_normalization.json",
        )
        shutil.copyfile(source / f"images/{start:06d}_0.png", ref / "front.png")
        common = dict(
            scene_id=SCENE,
            start_frame=start,
            end_frame=start + N,
            prompt="The video depicts a view of a street",
        )
        rows = [
            dict(
                **common,
                camera_id=camera,
                video="",
                cond_reference_image="references/front.png",
                cond_video="rgb.mp4",
                cond_video_mask="mask.mp4",
                cond_video_depth="depth.mp4",
            )
        ]
        poses = record["c2w_per_frame"][start : start + N]
        cameras = {camera: dict(record, c2w_per_frame=poses, num_frames=N)}
        for cid in range(5):
            name = f"references/camera_{cid}.mp4"
            run_ffmpeg(
                [
                    "-f",
                    "image2",
                    "-framerate",
                    "10",
                    "-start_number",
                    str(start),
                    "-c:v",
                    "mjpeg",
                    "-i",
                    source / f"images/%06d_{cid}.png",
                    "-vf",
                    "scale=-2:576",
                ],
                dest / name,
                N,
            )
            rows.append(dict(**common, camera_id=cid, video=name))
            cameras[str(cid)] = dict(
                intrinsics=ks[cid].tolist(),
                extrinsics=exts[cid].tolist(),
                ego_poses=ego[start : start + N].tolist(),
                ego_cam_poses=exposures[cid, start : start + N].tolist(),
            )
        if camera == "lane" and start == 80:
            for frame in range(100, 124):
                ref_pose = exposures[0, frame].copy()
                ref_pose[:3, 3] -= 3 * get_lane_shift_direction(ego, frame)
                np.testing.assert_allclose(
                    poses[frame - start], ref_pose @ exts[0], rtol=0, atol=1e-7
                )
        (dest / "camera_data.json").write_text(json.dumps({str(SCENE): cameras}))
        tmp = dest / "metadata.tmp"
        with tmp.open("w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=rows[0].keys())
            writer.writeheader()
            writer.writerows(rows)
        tmp.replace(dest / "metadata_cond.csv")
        (dest / "ready").touch()
        print(f"Prepared {dest}: {N} frames, five cameras", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("camera", choices=STARTS)
    parser.add_argument("--scene", type=Path, default=DEFAULT_SCENE)
    options = parser.parse_args()
    cv2.setNumThreads(1)
    torch.set_num_threads(1)
    prepare(options.scene, options.camera)
