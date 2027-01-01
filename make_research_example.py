"""Generate the local viewer example from the public MSD BRATS_370 research case."""
from pathlib import Path

from mesh_reconstruction import build_patient_scene_meshes

ROOT = Path(__file__).resolve().parent
EXAMPLE = ROOT / ".runtime/kaggle-msd-training/example"
OUTPUT = ROOT / "frontend/public/research-example"

if __name__ == "__main__":
    OUTPUT.mkdir(parents=True, exist_ok=True)
    build_patient_scene_meshes(
        output_dir=OUTPUT,
        brain_mask_path=EXAMPLE / "brain_envelope.nii.gz",
        tumor_mask_path=EXAMPLE / "prediction.nii.gz",
    )
    (OUTPUT / "ATTRIBUTION.txt").write_text(
        "Public research example: Medical Segmentation Decathlon Task01 BrainTumour, BRATS_370.\n"
        "https://medicaldecathlon.com/ — CC BY-SA 4.0.\n"
        "Tumour predictions from the local research checkpoint. Brain context estimated by OASIS-30 affine registration.\n"
        "Research visualization only. Not a diagnosis.\n", encoding="utf-8"
    )
    print(f"Local research example generated at {OUTPUT}")
