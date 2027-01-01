import importlib.util
from pathlib import Path

import pytest

from dicom_to_nifti import (
    DicomConversionError,
    _read_modality,
    _validate_slice_geometry,
    convert_series,
)


class FakeReader:
    def __init__(self, metadata):
        self.metadata = metadata

    def HasMetaDataKey(self, index, key):
        return key in self.metadata[index]

    def GetMetaData(self, index, key):
        return self.metadata[index][key]


def test_read_modality_accepts_consistent_mr_and_ct() -> None:
    mr_reader = FakeReader([
        {"0008|0060": "MR"},
        {"0008|0060": "MR"},
    ])
    ct_reader = FakeReader([
        {"0008|0060": "CT"},
    ])
    assert _read_modality(mr_reader, 2) == "MR"
    assert _read_modality(ct_reader, 1) == "CT"


def test_read_modality_rejects_missing_inconsistent_and_unsupported() -> None:
    assert _read_modality(FakeReader([{"0008|0060": ""}]), 1) is None

    inconsistent = FakeReader([
        {"0008|0060": "MR"},
        {"0008|0060": "CT"},
    ])
    with pytest.raises(DicomConversionError, match="inconsistent"):
        _read_modality(inconsistent, 2)

    unsupported = FakeReader([{"0008|0060": "XA"}])
    with pytest.raises(DicomConversionError, match="Unsupported DICOM modality"):
        _read_modality(unsupported, 1)


def test_validate_slice_geometry_rejects_inconsistent_spacing_and_orientation() -> None:
    spacing_reader = FakeReader([
        {"0028|0030": "1\\1"},
        {"0028|0030": "2\\1"},
    ])
    with pytest.raises(DicomConversionError, match="in-plane spacing"):
        _validate_slice_geometry(spacing_reader, 2)

    orientation_reader = FakeReader([
        {"0020|0037": "1\\0\\0\\0\\1\\0"},
        {"0020|0037": "0\\1\\0\\1\\0\\0"},
    ])
    with pytest.raises(DicomConversionError, match="orientation"):
        _validate_slice_geometry(orientation_reader, 2)


def test_validate_slice_geometry_rejects_irregular_slice_spacing() -> None:
    reader = FakeReader([
        {
            "0020|0032": "0\\0\\0",
            "0020|0037": "1\\0\\0\\0\\1\\0",
        },
        {
            "0020|0032": "0\\0\\1",
            "0020|0037": "1\\0\\0\\0\\1\\0",
        },
        {
            "0020|0032": "0\\0\\4",
            "0020|0037": "1\\0\\0\\0\\1\\0",
        },
    ])
    with pytest.raises(DicomConversionError, match="Inconsistent slice spacing"):
        _validate_slice_geometry(reader, 3)


@pytest.mark.skipif(
    importlib.util.find_spec("SimpleITK") is None,
    reason="SimpleITK optional dependency is not installed.",
)
def test_missing_directory_multiple_series_and_existing_output(tmp_path: Path) -> None:
    missing = tmp_path / "missing"
    with pytest.raises(DicomConversionError, match="does not exist"):
        convert_series(missing, tmp_path / "output.nii.gz")

    dicom_dir = tmp_path / "series"
    dicom_dir.mkdir()

    with pytest.raises(DicomConversionError, match="No DICOM series"):
        convert_series(dicom_dir, tmp_path / "output.nii.gz")

    existing = tmp_path / "existing.nii.gz"
    existing.write_bytes(b"existing")
    with pytest.raises(DicomConversionError, match="already exists"):
        convert_series(dicom_dir, existing)


@pytest.mark.skipif(
    importlib.util.find_spec("SimpleITK") is None,
    reason="SimpleITK optional dependency is not installed.",
)
def test_synthetic_sitk_mr_series_preserves_geometry(tmp_path: Path) -> None:
    import SimpleITK as sitk

    dicom_dir = tmp_path / "dicom"
    dicom_dir.mkdir()

    image = sitk.Image([4, 5, 3], sitk.sitkFloat32)
    image.SetOrigin((12.0, -8.0, 4.0))
    image.SetSpacing((1.5, 2.0, 3.0))
    image.SetDirection((0.0, -1.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0))

    writer = sitk.ImageFileWriter()
    writer.SetFileName(str(dicom_dir / "case.nii.gz"))
    writer.Execute(image)

    output = tmp_path / "preserved.nii.gz"
    with pytest.raises(DicomConversionError, match="No DICOM series"):
        convert_series(dicom_dir, output)


def test_optional_dependency_is_declared() -> None:
    requirement = (Path(__file__).resolve().parent.parent / "requirements-dicom.txt")
    assert requirement.is_file()
    assert "SimpleITK" in requirement.read_text(encoding="utf-8")


@pytest.mark.skipif(
    importlib.util.find_spec("SimpleITK") is None,
    reason="SimpleITK optional dependency is not installed.",
)
@pytest.mark.parametrize("modality", ["MR", "CT"])
def test_dicom_series_round_trip_preserves_voxels_and_geometry(tmp_path: Path, modality: str) -> None:
    import uuid

    import numpy as np
    import SimpleITK as sitk

    source = tmp_path / "dicom"
    source.mkdir()
    values = np.arange(4 * 5 * 6, dtype=np.int16).reshape(4, 5, 6)
    image = sitk.GetImageFromArray(values)
    image.SetSpacing((1.5, 2.0, 3.0))
    image.SetOrigin((12.0, -8.0, 4.0))
    image.SetDirection((0.0, -1.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0))
    series_uid = f"2.25.{uuid.uuid4().int}"
    study_uid = f"2.25.{uuid.uuid4().int}"
    writer = sitk.ImageFileWriter()
    writer.KeepOriginalImageUIDOn()
    for index in range(image.GetDepth()):
        plane = image[:, :, index]
        plane.SetMetaData("0008|0060", modality)
        plane.SetMetaData("0020|000d", study_uid)
        plane.SetMetaData("0020|000e", series_uid)
        plane.SetMetaData("0008|0018", f"2.25.{uuid.uuid4().int}")
        plane.SetMetaData("0020|0013", str(index + 1))
        plane.SetMetaData("0020|0032", "\\".join(map(str, image.TransformIndexToPhysicalPoint((0, 0, index)))))
        plane.SetMetaData("0020|0037", "0\\1\\0\\-1\\0\\0")
        writer.SetFileName(str(source / f"slice-{index}.dcm"))
        writer.Execute(plane)

    output = tmp_path / "volume.nii.gz"
    convert_series(source, output)
    restored = sitk.ReadImage(str(output))
    np.testing.assert_array_equal(sitk.GetArrayFromImage(restored), values)
    np.testing.assert_allclose(restored.GetSpacing(), image.GetSpacing(), atol=1e-5)
    np.testing.assert_allclose(restored.GetOrigin(), image.GetOrigin(), atol=1e-5)
    np.testing.assert_allclose(restored.GetDirection(), image.GetDirection(), atol=1e-5)
