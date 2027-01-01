"""Prepare a small research subset of MSD Task01_BrainTumour.

Explicit invocation downloads selected files from the public benchmark archive
using HTTP ranges. Dataset metadata declares CC-BY-SA 4.0. Retain attribution
and share adaptations under the applicable license. This is a pilot subset,
not a substitute for a properly powered external evaluation.
"""

import argparse
import http.client
import json
import re
import tarfile
import time
import urllib.error
import urllib.request
from pathlib import Path

import nibabel as nib
import numpy as np

URL = "https://msd-for-monai.s3-us-west-2.amazonaws.com/Task01_BrainTumour.tar"


def fetch_range(offset: int, size: int) -> bytes:
    request = urllib.request.Request(URL, headers={"Range": f"bytes={offset}-{offset + size - 1}"})
    for attempt in range(5):
        try:
            with urllib.request.urlopen(request, timeout=60) as response:
                if response.status != 206:
                    raise RuntimeError("The archive server did not honor the byte range.")
                data = response.read()
            if len(data) != size:
                raise http.client.IncompleteRead(data, size - len(data))
            return data
        except (OSError, urllib.error.URLError, http.client.HTTPException):
            if attempt == 4:
                raise
            time.sleep(2 ** attempt)
    raise RuntimeError("Archive range download failed.")


def find_cases(count: int, index_path: Path) -> dict[str, dict]:
    offset, images, labels = 0, {}, {}
    if index_path.exists():
        state = json.loads(index_path.read_text(encoding="utf-8"))
        offset, images, labels = state["offset"], state["images"], state["labels"]
    while len(labels) < count:
        header = fetch_range(offset, 512)
        if not any(header):
            raise RuntimeError("Archive ended before enough paired cases were found.")
        member = tarfile.TarInfo.frombuf(header, "utf-8", "surrogateescape")
        match = re.fullmatch(r"Task01_BrainTumour/(imagesTr|labelsTr)/(BRATS_\d+)\.nii\.gz", member.name)
        if match:
            kind, case = match.groups()
            if kind == "imagesTr" and len(images) < count:
                images[case] = [offset + 512, member.size]
            elif kind == "labelsTr" and case in images:
                labels[case] = [offset + 512, member.size]
        offset += 512 + ((member.size + 511) // 512) * 512
        index_path.write_text(json.dumps({"offset": offset, "images": images, "labels": labels}), encoding="utf-8")
        if len(images) == count and len(labels) == count:
            break
    return {case: {"image": images[case], "label": labels[case]} for case in images}


def prepare(output: Path, count: int) -> None:
    if count < 3:
        raise ValueError("At least three cases are required for subject-level splits.")
    output.mkdir(parents=True, exist_ok=True)
    cases = find_cases(count, output / "archive-index.json")
    manifest = []
    for case, ranges in cases.items():
        directory = output / case
        directory.mkdir(exist_ok=True)
        image_path, label_path = directory / "source-image.nii.gz", directory / "source-label.nii.gz"
        for key, path in (("image", image_path), ("label", label_path)):
            if not path.exists():
                offset, size = ranges[key]
                path.write_bytes(fetch_range(offset, size))
        image, label = nib.load(image_path), nib.load(label_path)
        if len(image.shape) != 4 or image.shape[3] != 4 or image.shape[:3] != label.shape:
            raise ValueError(f"Unexpected image or label dimensions for {case}.")
        if image.header.get_xyzt_units()[0] != "mm" or label.header.get_xyzt_units()[0] != "mm":
            raise ValueError(f"Expected millimeter spatial units for {case}.")
        if not np.allclose(image.affine, label.affine, atol=1e-4, rtol=0):
            raise ValueError(f"Image and label geometry differ for {case}.")
        channels = {"FLAIR": 0, "T1": 1, "T1ce": 2, "T2": 3}
        modalities = {}
        for name, channel in channels.items():
            path = directory / f"{name}.nii.gz"
            volume = nib.Nifti1Image(np.asarray(image.dataobj[..., channel], dtype=np.float32), image.affine)
            volume.header.set_xyzt_units("mm")
            nib.save(volume, path)
            modalities[name] = path.relative_to(output).as_posix()
        values = np.asarray(label.dataobj)
        if not set(np.unique(values)).issubset({0, 1, 2, 3}):
            raise ValueError(f"Unexpected label values for {case}.")
        mapped = np.zeros(values.shape, dtype=np.uint8)
        for original, target in ((1, 2), (2, 1), (3, 4)):
            mapped[values == original] = target
        mapped_path = directory / "brats-label.nii.gz"
        mapped_image = nib.Nifti1Image(mapped, label.affine)
        mapped_image.header.set_xyzt_units("mm")
        nib.save(mapped_image, mapped_path)
        manifest.append({
            "dataset": "MSD-Task01-BrainTumour", "subject_key": case, "session_id": "ses-01",
            "task": "tumor", "modalities": modalities,
            "label_path": mapped_path.relative_to(output).as_posix(), "label_kind": "brats_124",
            "label_provenance": "MSD Task01 BrainTumour expert labels; remapped 1->2, 2->1, 3->4",
        })
        print(f"Prepared {case}", flush=True)
    (output / "manifest.jsonl").write_text("".join(json.dumps(r) + "\n" for r in manifest), encoding="utf-8")
    (output / "ATTRIBUTION.txt").write_text(
        "Medical Segmentation Decathlon, Task01 BrainTumour, release 2.0.\n"
        "Source: https://medicaldecathlon.com/ and " + URL + "\n"
        "Dataset license: CC BY-SA 4.0 https://creativecommons.org/licenses/by-sa/4.0/\n"
        "Adaptations: selected subset, separated MRI channels, remapped labels to BraTS 0/1/2/4.\n"
        "Citation: Antonelli et al., The Medical Segmentation Decathlon, Nature Communications (2022).\n",
        encoding="utf-8",
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--cases", type=int, default=8)
    args = parser.parse_args()
    prepare(args.output.resolve(), args.cases)
