"""Prepare a subject-disjoint research cohort and normalized patch banks from the Kaggle MSD mirror."""
import argparse
import json
import random
import re
from pathlib import Path
from zipfile import ZipFile

import nibabel as nib
import numpy as np

from prepare_datasets import assign_subject_splits
from train_brats_3d import _crop_and_augment
from tumor_segmentation_3d import MODALITIES, preprocess_modality_dict


def prepare(args):
    root = args.output.resolve()
    bank_root = root / "patch-bank"
    bank_root.mkdir(parents=True, exist_ok=True)
    with ZipFile(args.archive) as archive:
        names = set(archive.namelist())
        dataset = json.loads(archive.read("Task01_BrainTumour/dataset.json"))
        if dataset["modality"] != {"0": "FLAIR", "1": "T1w", "2": "t1gd", "3": "T2w"}:
            raise ValueError("Unexpected source modality ordering.")
        if dataset["labels"] != {"0": "background", "1": "edema", "2": "non-enhancing tumor", "3": "enhancing tumour"}:
            raise ValueError("Unexpected source label mapping.")
        subjects = sorted(
            match[1] for name in names
            if (match := re.fullmatch(r"Task01_BrainTumour/imagesTr/(BRATS_\d+)\.nii", name))
            and f"Task01_BrainTumour/labelsTr/{match[1]}.nii" in names
        )
        if len(subjects) < 3:
            raise ValueError("No paired NIfTI cases found.")
        random.Random(args.seed).shuffle(subjects)
        if args.cases:
            subjects = subjects[:args.cases]
        splits = assign_subject_splits([{"subject_key": s} for s in subjects], seed=args.seed)
        manifest = []
        for number, subject in enumerate(subjects, 1):
            split = splits[subject]
            directory = root / split / subject
            directory.mkdir(parents=True, exist_ok=True)
            image_path, label_path = directory / "image.nii", directory / "label.nii"
            metadata_path = directory / "metadata.json"
            bank_path = bank_root / (subject + ".npz")
            if not (image_path.exists() and label_path.exists() and metadata_path.exists()
                    and (split == "test" or bank_path.exists())):
                prefix = "Task01_BrainTumour/"
                image = nib.Nifti1Image.from_bytes(archive.read(prefix + f"imagesTr/{subject}.nii"))
                label = nib.Nifti1Image.from_bytes(archive.read(prefix + f"labelsTr/{subject}.nii"))
                if (len(image.shape) != 4 or image.shape[-1] != 4 or image.shape[:3] != label.shape
                        or not np.allclose(image.affine, label.affine, atol=1e-4, rtol=0)
                        or image.header.get_xyzt_units()[0] != "mm"
                        or label.header.get_xyzt_units()[0] != "mm"):
                    raise ValueError(f"Invalid image geometry for {subject}")
                raw = np.asarray(image.dataobj)
                stack = raw[..., [1, 2, 3, 0]]
                values = np.asarray(label.dataobj)
                if not np.isin(values, [0, 1, 2, 3]).all() or not np.isfinite(stack).all():
                    raise ValueError(f"Invalid data for {subject}")
                mapped = np.array([0, 2, 1, 4], dtype=np.uint8)[values.astype(np.uint8)]
                image_out = nib.Nifti1Image(stack, image.affine, header=image.header.copy())
                label_out = nib.Nifti1Image(mapped, label.affine, header=label.header.copy())
                label_out.set_data_dtype(np.uint8)
                nib.save(image_out, image_path)
                nib.save(label_out, label_path)
                metadata_path.write_text(json.dumps({"modalities_in_channel_order": list(MODALITIES)}), encoding="utf-8")
                if split != "test":
                    prepared = preprocess_modality_dict(
                        {name: stack[..., i] for i, name in enumerate(MODALITIES)},
                        image_out, label_array=mapped, label_affine=label.affine,
                    )
                    rng = np.random.default_rng(np.random.SeedSequence((args.seed, int(subject.split("_")[1]))))
                    patches = [
                        _crop_and_augment(prepared["image"], prepared["regions"], (args.patch_size,) * 3,
                                          rng, augment=False)
                        for _ in range(args.patches)
                    ]
                    np.savez(bank_path, images=np.stack([p[0] for p in patches]),
                             regions=np.stack([p[1] for p in patches]).astype(np.uint8))
                    del prepared, patches
                del image, label, raw, stack, values, mapped, image_out, label_out
            manifest.append({
                "dataset": "MSD-Task01-BrainTumour", "subject_key": subject, "session_id": "ses-01",
                "task": "tumor", "split": split, "label_kind": "brats_124",
                "label_provenance": "MSD Task01 expert labels remapped 1->2, 2->1, 3->4",
                "image_path": image_path.relative_to(root).as_posix(),
                "label_path": label_path.relative_to(root).as_posix(),
                "metadata_path": metadata_path.relative_to(root).as_posix(),
            })
            print(f"Prepared {number}/{len(subjects)} {subject} ({split})", flush=True)
    (root / "manifest.jsonl").write_text("".join(json.dumps(r) + "\n" for r in manifest), encoding="utf-8")
    (root / "ATTRIBUTION.txt").write_text(
        "Medical Segmentation Decathlon Task01 BrainTumour, release 2.0, CC BY-SA 4.0.\n"
        "https://medicaldecathlon.com/\n"
        "Kaggle mirror https://www.kaggle.com/datasets/thisisrick25/medical-segmentation-decathlon-brain-tumour\n"
        "Adaptations: reordered channels, remapped labels, subject splits, normalized patch sampling.\n"
        "Antonelli et al., The Medical Segmentation Decathlon, Nature Communications (2022), "
        "https://doi.org/10.1038/s41467-022-30695-9\n", encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--cases", type=int, default=96, help="0 uses all paired subjects.")
    parser.add_argument("--patch-size", type=int, default=48)
    parser.add_argument("--patches", type=int, default=8)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if args.cases < 0 or args.cases in (1, 2) or args.patches < 1 or args.patch_size < 16 or args.patch_size % 8:
        parser.error("Use 0 or at least 3 cases, positive patches and a patch size divisible by 8.")
    prepare(args)
