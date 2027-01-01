import nibabel as nib
import numpy as np

from brain_envelope import save_brain_envelope
from mesh_reconstruction import build_patient_scene_meshes


def test_brain_context_and_tumour_share_patient_geometry(tmp_path):
    affine = np.diag([0.8, 1.0, 1.5, 1.0])
    affine[:3, 3] = [12, -20, 5]
    brain = np.zeros((24, 24, 24), dtype=bool)
    brain[2:22, 2:22, 2:22] = True
    tumour = np.zeros(brain.shape, dtype=np.uint8)
    tumour[8:13, 8:13, 8:13] = 4
    source = nib.Nifti1Image(np.zeros(brain.shape, np.float32), affine)
    source.header.set_xyzt_units("mm")
    brain_path, tumour_path = tmp_path / "brain.nii.gz", tmp_path / "tumour.nii.gz"
    save_brain_envelope(brain, source, brain_path)
    image = nib.Nifti1Image(tumour, affine)
    image.header.set_xyzt_units("mm")
    nib.save(image, str(tumour_path))
    scene = build_patient_scene_meshes(output_dir=tmp_path / "scene",
                                       brain_mask_path=brain_path, tumor_mask_path=tumour_path)
    assert {s["id"] for s in scene["structures"]} == {"anatomy_0", "tumor_4"}
    assert np.allclose(scene["source_affine"], affine)
    assert nib.load(str(brain_path)).header.get_xyzt_units()[0] == "mm"
