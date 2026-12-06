"""Prepare reference videos or run the three full paper-scene drone trajectories."""

import argparse
import fcntl
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

from experiments.paper_batch import SCENES, output_dir, window_starts


def call(python, module, args, env):
    subprocess.run([python, "-m", module, *map(str, args)], env=env, check=True)


def run(number, source, count, env, python, prep):
    root = output_dir(number)
    work = Path("experiments/work") / f"paper-{number:02d}-{source.name}"
    if not (source / "lidar/background").is_dir():
        raise FileNotFoundError(
            f"Prepare camera poses, tracks and LiDAR for {source} before rendering"
        )
    call(prep, "experiments.prepare", ["low_drone", "--scene", source], env)
    size = env["STREETNVS_EXPERIMENT_SIZE"]
    # This exact serialized embedding was independently generated for both 049 and 010.
    # Reuse it only with the pinned default weights and the fixed released prompt.
    prompt = work / "text.pt"
    if not prompt.exists() and "STREETNVS_BASE" not in env:
        for source_prompt in (Path("experiments/work/text.pt"), Path("experiments/work/paper-07-010/text.pt")):
            if not source_prompt.is_file():
                continue
            with source_prompt.open("rb") as stream:
                digest = hashlib.file_digest(stream, "sha256").hexdigest()
            if digest == "ba650dd0a5bbb28ee53ef87e5a7a516a4d94dea3568eff7a020d241a2ba37cf9":
                partial = prompt.with_suffix(".tmp")
                shutil.copyfile(source_prompt, partial)
                partial.replace(prompt)
                print("Reused verified prompt embedding", flush=True)
                break
    previous = None
    for start in window_starts(count):
        folder = root / "windows" / f"{start:06d}-{start+80:06d}"
        state = work / f"state-low_drone-{size}-{start:03d}"
        anchor = (
            ["--anchor", previous / "frames" / f"{start:06d}.png"] if previous else []
        )
        for stage, ready in [
            ("text", work / "text.pt"),
            ("condition", state / "condition.pt"),
            ("denoise", state / "sample.pt"),
            ("decode", folder / "video.mp4"),
        ]:
            if ready.is_file() and ready.stat().st_size:
                continue
            args = [stage, "low_drone", start]
            if stage == "condition":
                args.extend(anchor)
            call(python, "experiments.infer", args, env)
        previous = folder
    call(python, "experiments.outputs", ["paper"], env)
    call(python, "experiments.surround_video", [root, source, "--climb", 0], env)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=["preview", "run"])
    p.add_argument(
        "sources", type=Path, help="Parent of the three numbered scene directories"
    )
    p.add_argument("numbers", type=int, nargs="*", help="Default: 7 8 9 in that order")
    args = p.parse_args()
    python = os.getenv("STREETNVS_PYTHON", sys.executable)
    prep = os.getenv("STREETNVS_PREP_PYTHON", python)
    jobs = []
    for number in args.numbers or SCENES:
        scene, context = SCENES[number]
        source = args.sources.resolve() / f"{scene:03d}"
        manifest = source / "camera-frames.json"
        if manifest.exists():
            meta = json.loads(manifest.read_text())
            if meta["context"] != context:
                raise ValueError(f"Wrong context for {source}")
            count = len(meta["timestamps_us"])
        else:
            meta = json.loads((source / "processing.json").read_text())
            if meta["context"] != context:
                raise ValueError(f"Wrong context for {source}")
            count = meta["frame_count"]
        env = dict(
            os.environ,
            STREETNVS_PAPER_EXPERIMENT=str(number),
            STREETNVS_SCENE=str(source),
            STREETNVS_EXPERIMENT_SIZE="1024x576",
            STREETNVS_FRAME_COUNT=str(count),
            OPENBLAS_NUM_THREADS="1",
            OMP_NUM_THREADS="1",
            MKL_NUM_THREADS="1",
            PYTHONHASHSEED="0",
            PYTHONUNBUFFERED="1",
            PYTORCH_ALLOC_CONF="expandable_segments:True",
            CUDNN_CONV_WSCAP_DBG="128",
        )
        call(
            python,
            "experiments.source_views",
            [output_dir(number), 0, count - 1, "--climb", 0],
            env,
        )
        jobs.append((number, source, count, env))
    if args.stage == "run":
        lock_path = Path("experiments/work/gpu.lock")
        lock_path.parent.mkdir(parents=True, exist_ok=True)
        with lock_path.open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            for job in jobs:
                run(*job, python, prep)


if __name__ == "__main__":
    main()
