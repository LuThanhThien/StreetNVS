"""Spatial configuration of the current StreetNVS experiment process."""

import os

SIZE = os.environ.get("STREETNVS_EXPERIMENT_SIZE", "832x480")
WIDTH, HEIGHT = map(int, SIZE.split("x"))
if min(WIDTH, HEIGHT) <= 0 or WIDTH % 32 or HEIGHT % 32:
    raise ValueError(f"StreetNVS requires positive dimensions divisible by 32: {SIZE}")
HIGH_RES = SIZE != "832x480"
