"""Convert training patch-bank archives to memory-mapped NPY arrays."""
import argparse
import json
from pathlib import Path

import numpy as np


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--bank", type=Path, required=True)
    args = parser.parse_args()
    for line in args.manifest.read_text(encoding="utf-8").splitlines():
        record = json.loads(line)
        if record["split"] != "train":
            continue
        stem = args.bank / record["subject_key"]
        with np.load(stem.with_suffix(".npz"), allow_pickle=False) as bank:
            for key in ("images", "regions"):
                np.save(str(stem) + "." + key + ".npy", bank[key], allow_pickle=False)


if __name__ == "__main__":
    main()
