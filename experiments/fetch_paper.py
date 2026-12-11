"""Download the three original Waymo TFRecords and verify their SHA-256 digests."""

import argparse
from hashlib import file_digest
from pathlib import Path
import subprocess

from experiments.paper_batch import SCENES

REVISION = "8a6fccd2b022077308c167a4d3c6f646d6e5e65b"
BASE = f"https://huggingface.co/datasets/AnnaZhang/waymo_open_dataset_v_1_4_3/resolve/{REVISION}/individual_files/validation"
DIGESTS = {
    7: "857f40f74eec5018946eb36a97ff9083e3e332485e5e0b5fe8a7da80913c1ed5",
    8: "e5e9f0ec000dab037a4a86e417520f6a2ddc65f69ef31e5b04bcc2fc3dd0bca6",
    9: "e32151b6219da0adb2043a548f8fbab4800ecb6995edf938be3e9f49327e6a4f",
}


def fetch(root):
    for number, (scene, context) in SCENES.items():
        target = root / f"{scene:03d}/v1/segment-{context}_with_camera_labels.tfrecord"
        target.parent.mkdir(parents=True, exist_ok=True)
        path = target
        if not target.exists():
            path = target.with_suffix(".partial")
            subprocess.run(
                ["curl", "--fail", "--location", "--retry", "4", "--continue-at", "-",
                 "--output", str(path), f"{BASE}/{target.name}?download=true"],
                check=True,
            )
        with path.open("rb") as stream:
            if file_digest(stream, "sha256").hexdigest() != DIGESTS[number]:
                raise ValueError(f"SHA-256 mismatch at {path}")
        if path != target:
            path.replace(target)
        print(f"Verified {target}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("raw_root", type=Path)
    fetch(parser.parse_args().raw_root)
