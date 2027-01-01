"""Estimate an MRI brain envelope by affine registration of the OASIS template.

This is an approximate research context surface, not a segmentation of named
structures. The output is always resampled onto the uploaded T1 voxel grid.
"""
from pathlib import Path
import os

import nibabel as nib
import numpy as np

TEMPLATE_DIR = Path(__file__).parent / "OASIS-30_Atropos_template" / "OASIS-30_Atropos_template"


def template_paths():
    return (
        Path(os.getenv("BRAIN_TEMPLATE_IMAGE", str(TEMPLATE_DIR / "T_template0_BrainCerebellum.nii.gz"))),
        Path(os.getenv("BRAIN_TEMPLATE_MASK", str(TEMPLATE_DIR / "T_template0_BrainCerebellumMask.nii.gz"))),
    )


def estimate_brain_envelope(t1_path: Path) -> tuple[np.ndarray, nib.spatialimages.SpatialImage]:
    """Register the template to T1 and return a binary mask in source space."""
    import SimpleITK as sitk

    template_path, mask_path = template_paths()
    if not template_path.is_file() or not mask_path.is_file():
        raise ValueError("Brain context template files are unavailable.")
    source = nib.load(str(t1_path))
    if len(source.shape) != 3 or source.header.get_xyzt_units()[0] != "mm":
        raise ValueError("Brain context requires a 3D T1 volume with millimetre units.")
    fixed = sitk.ReadImage(str(t1_path), sitk.sitkFloat32)
    lps_affine = np.eye(4)
    lps_affine[:3, :3] = np.asarray(fixed.GetDirection()).reshape(3, 3) @ np.diag(fixed.GetSpacing())
    lps_affine[:3, 3] = fixed.GetOrigin()
    ras_affine = np.diag([-1.0, -1.0, 1.0, 1.0]) @ lps_affine
    if not np.allclose(ras_affine, source.affine, atol=1e-3, rtol=0):
        raise ValueError("T1 geometry differs between image readers; brain context was not generated.")
    moving = sitk.ReadImage(str(template_path), sitk.sitkFloat32)
    mask = sitk.ReadImage(str(mask_path), sitk.sitkUInt8) > 0
    mask = sitk.Resample(mask, moving, sitk.Transform(), sitk.sitkNearestNeighbor, 0, sitk.sitkUInt8)
    initial = sitk.CenteredTransformInitializer(
        fixed, moving, sitk.Euler3DTransform(), sitk.CenteredTransformInitializerFilter.GEOMETRY
    )

    def register(transform, shrink, smoothing):
        registration = sitk.ImageRegistrationMethod()
        registration.SetNumberOfThreads(min(4, os.cpu_count() or 1))
        registration.SetMetricAsMattesMutualInformation(numberOfHistogramBins=32)
        registration.SetMetricMovingMask(mask)
        registration.SetMetricSamplingStrategy(registration.RANDOM)
        registration.SetMetricSamplingPercentage(0.15, seed=42)
        registration.SetInterpolator(sitk.sitkLinear)
        registration.SetOptimizerAsRegularStepGradientDescent(
            learningRate=0.5, minStep=0.001, numberOfIterations=100,
            relaxationFactor=0.5, gradientMagnitudeTolerance=1e-8,
        )
        registration.SetOptimizerScalesFromPhysicalShift()
        registration.SetShrinkFactorsPerLevel(shrink)
        registration.SetSmoothingSigmasPerLevel(smoothing)
        registration.SmoothingSigmasAreSpecifiedInPhysicalUnitsOn()
        registration.SetInitialTransform(transform, inPlace=False)
        return registration.Execute(fixed, moving)

    rigid = register(initial, [4, 2], [2, 1])
    rigid_transform = sitk.Euler3DTransform(rigid.GetBackTransform())
    affine = sitk.AffineTransform(3)
    affine.SetCenter(rigid_transform.GetCenter())
    affine.SetMatrix(rigid_transform.GetMatrix())
    affine.SetTranslation(rigid_transform.GetTranslation())
    transform = register(affine, [4, 2, 1], [2, 1, 0])
    warped = sitk.Resample(mask, fixed, transform, sitk.sitkNearestNeighbor, 0, sitk.sitkUInt8)
    data = np.transpose(sitk.GetArrayFromImage(warped), (2, 1, 0)).astype(bool)
    voxel_mm3 = abs(float(np.linalg.det(source.affine[:3, :3])))
    volume = int(data.sum()) * voxel_mm3
    if data.shape != source.shape or not 300_000 <= volume <= 2_500_000:
        raise ValueError(f"Registered brain envelope has implausible volume ({volume:.0f} mm3, "
                         f"shape {data.shape} vs {source.shape}); review the T1 and registration.")
    return data, source


def save_brain_envelope(mask, source, path: Path):
    image = nib.Nifti1Image(mask.astype(np.uint8), source.affine, source.header.copy())
    image.set_data_dtype(np.uint8)
    nib.save(image, str(path))
