# Reproduce the StreetNVS Waymo experiments

## Reproduce the output folders

Use Linux or WSL2, an NVIDIA CUDA GPU, a CUDA 12.8 compiler (`nvcc` on PATH), a compatible C++ compiler, Git, curl and Python 3.11. Run the following commands in Bash. Keep the same StreetNVS checkout for setup and generation. The model downloader selects fixed checkpoint revisions. The batch downloader verifies all three paper recordings against SHA-256 digests.

```bash
git clone --branch experiment https://github.com/LuThanhThien/StreetNVS.git
cd StreetNVS
bash scripts/setup.sh
source scripts/env.sh
bash data_processing/setup.sh
.venv/bin/python scripts/download_models.py --output models
```

**Experiments 07–09 only.** The following command downloads the three recordings, builds all three five-camera previews first, then renders, generates, stitches and verifies each scene. It also writes the synchronized comparison with the drone view in the center. Existing completed stages can be resumed by running the same command again.

```bash
bash experiments/reproduce.sh paper
```

**Experiments 01–09, including the historical comparison files.** Experiments 01–06 also use the authors’ processed 049 archive. Two files in experiment 01 use an external set of 24 StreetCrafter-generated PNGs. Prepare that sibling repository once. The example below assumes its `streetcrafter` conda environment and original pretrained diffusion checkpoint have been installed following its pinned [environment and weights instructions](https://github.com/LuThanhThien/street_crafter/blob/428000325c5b9d24b19fe3385a7cd8e8ee87f8ab/experiments/README.md). If the archive or the PNGs are already available on another machine, copying them into these same locations also works.

```bash
git clone https://github.com/LuThanhThien/street_crafter.git ../street_crafter
git -C ../street_crafter checkout --detach 428000325c5b9d24b19fe3385a7cd8e8ee87f8ab
git -C ../street_crafter submodule update --init --recursive
mkdir -p ../street_crafter/data/waymo
archive=../street_crafter/data/waymo/049.zip
.runtime/bootstrap/bin/uv tool run --from gdown==5.2.0 gdown 189An6dMOsRDwUWUEO0r6LBMC4iIdaq17 -O "$archive"
echo "8cf0db23586e50bb7979ea78ec1886afff9c8acda4b8b251b1622604d9f1a5ce  $archive" | sha256sum -c -
python3 -m zipfile -e "$archive" ../street_crafter/data/waymo
(cd ../street_crafter && conda run --no-capture-output -n streetcrafter bash experiments/run_native_waymo_049.sh)
bash experiments/reproduce.sh all
```

The runner decodes the outputs to verify their dimensions, frame counts and timestamps, and checks each window’s numbered PNGs. To recheck just the three new folders, run `.venv/bin/python -m experiments.verify_outputs 7 8 9`.

Use `bash experiments/reproduce.sh 049` to regenerate only 01–06 with their comparisons. All three entry points write under `experiments/outputs/`. For 07–09 each directory contains `00-input-cameras.mp4`, `video.mp4`, `inspection.jpg`, `synchronized-novel-and-five-cameras.mp4` and three `windows/<first>-<last>/` directories. Each window contains 81 source-numbered PNGs in `frames/`, its own video and an inspection sheet. GPU kernels, image libraries and encoders can affect pixels and encoded bytes across machines. To transfer byte-identical results, archive the completed output tree on the generating machine and verify the archive on the destination.

```bash
tar -cf streetnvs-outputs.tar experiments/outputs
sha256sum streetnvs-outputs.tar > streetnvs-outputs.tar.sha256
# After copying both files to the destination checkout:
sha256sum -c streetnvs-outputs.tar.sha256 && tar -xf streetnvs-outputs.tar
```

## Experiments 01–06

| Experiment | Requested output at 10 FPS | Camera |
| --- | --- | --- |
| 01 · Matched lane shift | 24 frames, 100–123 | Exactly the same camera-to-world transforms as the StreetCrafter 3 m left experiment |
| 02 · Long lane drive | 198 distinct recorded timestamps, 19.8 s | Shift left, return to the recorded front pose at frame 80, then shift left again |
| 03 · Drone view | 81 frames, 80–160 | Authors’ BEV path from the front camera to 60 m high, pitched down 60°, 5 m back |
| 04 · Full ego-centered orbit | 81 frames, 80–160 | One 360° turn, 12 m radius and 8 m height relative to the moving vehicle |
| 05 · Forward drone view | 198 frames, 19.8 s at 832×480 | Rise to 20 m, pitch 10° down and hold 5 m behind the moving vehicle |
| 06 · Higher-resolution forward drone view | 198 frames, 19.8 s at 1024×576 | Rise to 10 m, pitch 10° down and hold 5 m behind the moving vehicle. Recorded lead-in for frames 0–79, then start the generated ascent at the exact front-camera image used by experiment 03 (frame 80) and continue through frame 197 |

The authors' novel-view example uses 832×480, 81 frames, BF16, five reference cameras, 20 steps, CFG 5, seed 42 and an untiled VAE. The 24-frame comparison is an excerpt from an 81-frame inference window starting at frame 80. The camera reaches the 3 m offset at frame 100. StreetCrafter generated its clip at 1024×576 with a different reference image, field of view and LiDAR conditioning. This is a same-pose visual comparison. [StreetNVS release](https://github.com/StreetNVS/StreetNVS/tree/fd002eafa62589bd84d44f87e4fc8461fcec3354) · [StreetCrafter experiment](https://github.com/LuThanhThien/street_crafter/tree/experiment/experiments)

## Setup

```bash
bash scripts/setup.sh
source scripts/env.sh
source .venv/bin/activate
python scripts/download_models.py --output models
bash data_processing/setup.sh
```

The laptop uses PyTorch 2.9.1+cu128 for inference and an existing `streetcrafter` environment with the CUDA point rasterizer for preprocessing. The loader pages the original checkpoint through GPU memory. The upstream tokenizer, camera encoder, diffusion blocks, scheduler and VAE use the released settings. On the 4 GiB GPU, high-resolution VAE convolutions compute 16 output rows at a time during encoding and four during decoding, reading neighboring input rows across each boundary. A CPU check against the original convolution covered BF16, FP32, temporal history and stride 2. The decoder carries its original temporal feature cache in host memory between layers and converts each native causal chunk to RGB as it finishes. Sparse RGB, visibility and depth use the released renderer, 1% point retention, stride 10, point scale 0.02 and sequence-wise depth normalization. Block loading is adapted from the [previous laptop implementation](https://github.com/LuThanhThien/novel-view-flow-lab/blob/4fc2a87b058ecd7f63b21e8375e3910d8c3cd45d/scripts/street/block_reader.py).

## Run

```bash
# Defaults: .venv/bin/python for both stages; scene in the sibling StreetCrafter repository.
bash experiments/run.sh all

# Individual outputs, in order.
bash experiments/run.sh pilot
bash experiments/run.sh long
bash experiments/run.sh drone
bash experiments/run.sh orbit
bash experiments/run.sh shallow
# Queue experiment 06 behind a running experiment 05, or run it after 05 finishes.
bash experiments/highres.sh

# Laptop environment overrides.
export STREETNVS_PYTHON="$HOME/.cache/streetnvs-waymo049/venv/bin/python"
export STREETNVS_PREP_PYTHON="$HOME/miniconda/envs/streetcrafter/bin/python"
export STREETNVS_SCENE=../street_crafter/data/waymo/049
nice -n 8 bash experiments/run.sh all
```

Each experiment in `experiments/outputs/` gets a `video.mp4` and an `inspection.jpg`. Each completed model window is available immediately under `windows/<first>-<last>/`, with 81 full-resolution, source-numbered PNGs in `frames/`. Experiment 01 also writes a labeled `streetcrafter-vs-streetnvs.jpg` contact sheet and `streetcrafter-vs-streetnvs.mp4` when the earlier StreetCrafter PNGs are available. The long video uses windows starting at 0, 80 and 117. It reuses experiment 01 for its middle window, seeds the final window with its generated image at frame 117 and retains each timestamp once. Open `window-joins.jpg` in experiment 02 to inspect frames on both sides of its two joins. Experiment 04 first generates a lead-in from the recorded front camera to the rear elevated pose, then uses its final generated image as the orbit's initial frame. The exported orbit starts elevated, looks at the moving ego origin throughout and returns to the same relative pose. Open `orbit-angles.jpg` in experiment 04 to inspect the turn. The five onboard cameras supply limited evidence for rear views and the exterior of the recording car. Stage durations and restartable latents are in `experiments/work/`.

The laptop runner evaluates both guidance branches while each transformer block is resident on the GPU. It broadcasts timestep modulation across the patches of a frame. At the first denoising step of each process, it checks both output tensors against the original sequential passes and keeps the sequential results for that step. Subsequent steps use paired guidance when the tensors match and memory permits. Set `STREETNVS_PAIRED_CFG=0` before launching to use the original two-pass calculation. When the denoiser file exceeds physical RAM, the reader releases each block’s file-cache pages after copying the weights into its reusable host buffer. The queue also reuses the verified fixed-prompt embedding across paper scenes.

## Measured on the RTX 3050 Laptop (4 GiB)

| Experiment 01 stage | Time |
| --- | ---: |
| Text encoding, including positive and empty prompts | 30 s |
| Five-camera references and RGB, mask and depth encoding | 1 min 58 s |
| 20 denoising steps with classifier-free guidance | 16 min 10 s |
| Decode 81 frames, write PNGs, inspection sheet and window MP4 | 7 min 06 s |
| **Total timed successful stages** | **25 min 45 s** |

The 24-frame excerpt was available about 38 minutes after lane preparation started, including the memory retries and shared input preparation. The successful stages delivered 81 window frames in 19.1 seconds per frame including the opening image, or 0.052 frames/s. Playback is 10 FPS. Peak PyTorch allocation was 3.16 GiB during decode. StreetCrafter's native 24-target-frame experiment took 64 min 34 s for denoising and about 59 min for decoding/export. StreetNVS completed denoising about 4.0× faster per window and the timed stages about 4.8× faster. The two methods use different resolutions, window sizes, input views and conditioning.

![StreetNVS Waymo 049, matched 3 m left-camera frames 100–123](previews/pilot.gif)

Compare `streetcrafter-vs-streetnvs.jpg` in the experiment 01 output. Both generations retain the traffic island and lead vehicle. The sign markings are clearer in StreetCrafter at frame 112. The two views have visibly different framing, and the wider StreetNVS view includes more sky.

### 02 · Long lane drive

![Waymo 049 lane drive, 198 frames](previews/long.gif)

The 10 FPS MP4 contains 198 frames at 832×480 (19.8 s). The two additional 81-frame windows took 53 min 50 s across conditioning, denoising and decoding/export. Including the reused middle window, the three windows took 79 min 35 s across their timed stages. The local output includes `inspection.jpg` and `window-joins.jpg`.

### 03 · Drone elevation

![Waymo 049 drone elevation, 81 frames](previews/drone.gif)

The 8.1 s MP4 rises from the recorded front camera to 60 m above the ego origin, pitched down 60° and 5 m behind it. The median and traffic remain visible as the camera rises. The three timed stages took 40 min 58 s with the cached prompt: 1 min 48 s for conditioning, 18 min 43 s for denoising and 20 min 27 s for decoding and window export. Open `lidar-vs-generated.jpg` for the LiDAR guides and generated RGB at frames 80, 120 and 160.

```bash
# Regenerate the LiDAR-only inspection images from the prepared clips.
python -m experiments.outputs lane-guides
python -m experiments.outputs drone-guides
```


### 04 · Full orbit

[Watch the full-orbit preview](previews/orbit.gif).

The exported MP4 contains 81 frames at 832×480 and 10 FPS (8.1 s). The camera path circles the moving ego origin once. In the six views in `orbit-angles.jpg`, the road fills most of the image and the recording vehicle is not recognizable at the center. The orbit resumed from the step-14 checkpoint. Its saved denoising timer covers the resumed portion only. Decoding and window export took 4 min 55 s.

### 05 and 06 · Forward drone views

The 832×480 run in 05 climbs to 20 m. [Experiment 05 preview](previews/shallow.gif) · [Experiment 06 preview](previews/highres-1024x576.gif). The 1024×576 run in 06 uses a recorded lead-in over frames 0–79 and begins its generated climb to 10 m at frame 80. The high-resolution runner processes each transformer feed-forward layer in token groups and uses overlapping VAE tiles at decode to fit a 4 GiB GPU. The center-versus-five-camera companion export for 06 can be reproduced with:

```bash
python -m experiments.surround_video experiments/outputs/06_streetnvs_waymo-049_elevation-10m-10deg_198_1024x576 ../street_crafter/data/waymo/049 --climb 80
```

### 07–09 · Full paper-scene drone runs

These three drives appear in the [StreetNVS novel-view gallery](https://streetnvs.github.io/website/). The first camera image of each recording was matched against the corresponding gallery input. All unique five-camera timestamps are retained at 10 FPS. The generated camera starts at the front camera at frame 0, rises smoothly to 10 m by frame 80, and holds 10° downward pitch and a 5 m rear offset. Resolution is 1024×576. Inference uses 81-frame windows with the generated image at the next start as its anchor; the export keeps one copy of each timestamp.

| Experiment preview | Scene | Waymo validation context | Frames | Playback |
| --- | --- | --- | ---: | ---: |
| [07](previews/paper-07.gif) | 010 | `10868756386479184868_3000_000_3020_000` | 199 | 19.9 s |
| [08](previews/paper-08.gif) | 003 | `10289507859301986274_4200_000_4220_000` | 198 | 19.8 s |
| [09](previews/paper-09.gif) | 002 | `10247954040621004675_2180_000_2200_000` | 198 | 19.8 s |

Complete the upstream inference and data setup first. Place each original Waymo v1.4.3 validation TFRecord at `RAW_ROOT/NNN/v1/segment-CONTEXT_with_camera_labels.tfrecord` (NNN is the three-digit scene). For example, with Waymo dataset access, from the repository root:

```bash
python - <<'PY'
from pathlib import Path
import subprocess
from experiments.paper_batch import SCENES
for scene, context in SCENES.values():
    dest = Path("data/paper-raw") / f"{scene:03d}" / "v1"
    dest.mkdir(parents=True, exist_ok=True)
    name = f"segment-{context}_with_camera_labels.tfrecord"
    subprocess.run(["gcloud", "storage", "cp", f"gs://waymo_open_dataset_v_1_4_3/individual_files/validation/{name}", str(dest / name)], check=True)
PY
bash experiments/paper_schedule.sh data/paper-raw data/paper-cache
```

The queue writes **all three** `00-input-cameras.mp4` files before generating novel views. Each reference frame shows the five cameras from a single validated TFRecord frame. Individual jobs use the official Waymo v1-to-v2 component readers to obtain the LiDAR scans, calibration, projection and vehicle poses from that same file. LiDAR preprocessing reads indices 0, 10, 20, …, matching the renderer's stride. The new scenes use independent work directories and the shared GPU lock. Outputs for each job include the generated video and its synchronized six-view comparison.

To stop after the reference videos, run only the following commands. On machines with separate environments, set `STREETNVS_DATA_PYTHON` for the Waymo readers, `STREETNVS_PREP_PYTHON` for the CUDA point rasterizer and `STREETNVS_PYTHON` for inference. The setup defaults use `.venv-data/bin/python` and `.venv/bin/python`.

```bash
for n in 7 8 9; do
  .venv-data/bin/python -m experiments.paper_inputs data/paper-raw data/paper-cache/preview "$n"
done
.venv/bin/python -m experiments.paper_queue preview data/paper-cache/preview
```
