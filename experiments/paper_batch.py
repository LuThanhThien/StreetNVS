"""Waymo recordings shown in the StreetNVS novel-view gallery, in queue order."""

import os
from pathlib import Path

SCENES = {
    7: (10, "10868756386479184868_3000_000_3020_000"),
    8: (3, "10289507859301986274_4200_000_4220_000"),
    9: (2, "10247954040621004675_2180_000_2200_000"),
}

NUMBER = int(os.environ.get("STREETNVS_PAPER_EXPERIMENT", 0))
SCENE = SCENES[NUMBER][0] if NUMBER else 49
WORK = Path("experiments/work")
if NUMBER:
    WORK = WORK / f"paper-{NUMBER:02d}-{SCENE:03d}"


def output_dir(number):
    scene, _ = SCENES[number]
    return (
        Path("experiments/outputs")
        / f"{number:02d}_streetnvs_waymo-{scene:03d}_elevation-10m-10deg_1024x576"
    )


def window_starts(count):
    if count < 81:
        raise ValueError("At least 81 complete timestamps are required")
    return sorted({*range(0, count - 80, 80), count - 81})
