"""Build a larger training patch bank without changing subject splits or validation patches."""
import argparse
import shutil
from pathlib import Path

import numpy as np

from tumor_segmentation_3d import load_brats_manifest, load_prepared_case


def expand(args):
    records = load_brats_manifest(args.manifest, args.data_root)
    args.output.mkdir(parents=True, exist_ok=True)
    for record in records:
        if record["split"] == "test":
            continue
        subject = record["subject_key"]
        destination = args.output / (subject + ".npz")
        if destination.exists():
            continue
        if record["split"] == "validation":
            shutil.copyfile(args.source / destination.name, destination)
            continue
        prepared, _ = load_prepared_case(
            Path(record["image_path"]), Path(record["metadata_path"]), label_path=Path(record["label_path"])
        )
        image, regions = prepared["image"], prepared["regions"]
        size = args.patch_size
        shape = np.asarray(image.shape[1:])
        if np.any(shape < size):
            raise ValueError(f"Volume too small for patch size: {subject}")
        foreground = np.argwhere(regions[0] > 0)
        rng = np.random.default_rng(np.random.SeedSequence((args.seed, int(subject.split("_")[1]))))
        images, labels = [], []
        for _ in range(args.patches):
            if len(foreground) and rng.random() < 0.75:
                center = foreground[int(rng.integers(len(foreground)))]
                start = center - size // 2 + rng.integers(-size // 3, size // 3 + 1, size=3)
                start = np.clip(start, 0, shape - size)
            else:
                start = np.array([rng.integers(0, int(n - size) + 1) for n in shape])
            crop = (slice(None),) + tuple(slice(int(s), int(s) + size) for s in start)
            images.append(image[crop].copy())
            labels.append(regions[crop].astype(np.uint8))
        temporary = destination.with_suffix(".tmp.npz")
        np.savez(temporary, images=np.stack(images), regions=np.stack(labels))
        temporary.replace(destination)
        print(f"Expanded {subject}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--patches", type=int, default=32)
    parser.add_argument("--patch-size", type=int, default=48)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if args.patches < 1 or args.patch_size < 16 or args.patch_size % 8:
        parser.error("Use a positive patch count and a patch size divisible by 8.")
    expand(args)
