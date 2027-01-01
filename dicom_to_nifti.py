"""Convert one local DICOM CT or MR series to a 3D NIfTI volume for research.

Requires the optional SimpleITK dependency. The utility preserves the selected
series geometry, but it does not de-identify, register, or align separate
acquisitions, and it does not create segmentation-model compatibility.

Install the optional dependency with:
    python -m pip install -r requirements-dicom.txt
"""

import argparse
import math
from pathlib import Path


SUPPORTED_MODALITIES = {"CT", "MR"}


class DicomConversionError(ValueError):
    pass


def _get_reader_metadata(reader, index: int) -> dict[str, str]:
    keys = (
        "0008|0060",
        "0020|1041",
        "0020|9057",
        "0020|9056",
        "0020|0032",
        "0020|0037",
        "0028|0030",
        "0028|0010",
        "0028|0011",
    )
    result: dict[str, str] = {}
    for key in keys:
        if reader.HasMetaDataKey(index, key):
            result[key] = reader.GetMetaData(index, key).strip()
    return result


def _read_modality(reader, slice_count: int) -> str | None:
    modalities: set[str] = set()
    for index in range(slice_count):
        metadata = _get_reader_metadata(reader, index)
        value = metadata.get("0008|0060", "").strip().upper()
        if value:
            modalities.add(value)
    if not modalities:
        return None
    if len(modalities) != 1:
        raise DicomConversionError(
            f"Unsupported or inconsistent modality metadata across slices: {sorted(modalities)}."
        )
    modality = next(iter(modalities))
    if modality not in SUPPORTED_MODALITIES:
        raise DicomConversionError(
            f"Unsupported DICOM modality {modality!r}. "
            "This converter supports CT and MR research series only."
        )
    return modality


def _validate_slice_geometry(reader, slice_count: int) -> None:
    """Detect slice inconsistencies that SimpleITK may otherwise hide in one series."""
    if slice_count < 2:
        raise DicomConversionError("A 3D volume requires at least two slices.")

    sizes: set[tuple[int, int]] = set()
    spacing_xy: set[tuple[float, float]] = set()
    orientations: list[tuple[float, ...]] = []
    positions: list[tuple[float, float, float]] = []

    for index in range(slice_count):
        metadata = _get_reader_metadata(reader, index)
        position = metadata.get("0020|0032")
        orientation = metadata.get("0020|0037")
        spacing = metadata.get("0028|0030")
        rows = metadata.get("0028|0010")
        columns = metadata.get("0028|0011")
        if rows and columns:
            try:
                sizes.add((int(float(rows)), int(float(columns))))
            except ValueError:
                pass
        if position:
            try:
                values = tuple(float(value) for value in position.split("\\")[:3])
                if len(values) == 3:
                    positions.append(values)
            except ValueError:
                pass
        if orientation:
            try:
                values = tuple(float(value) for value in orientation.split("\\")[:6])
                if len(values) == 6:
                    orientations.append(values)
            except ValueError:
                pass
        if spacing:
            try:
                values = tuple(float(value) for value in spacing.split("\\")[:2])
                if len(values) == 2:
                    spacing_xy.add(values)
            except ValueError:
                pass

    if len(sizes) > 1:
        raise DicomConversionError(
            f"Inconsistent image dimensions across slices: {sorted(sizes)}."
        )
    if len(spacing_xy) > 1:
        reference = next(iter(spacing_xy))
        if any(
            not math.isclose(value[0], reference[0], rel_tol=1e-4, abs_tol=1e-4)
            or not math.isclose(value[1], reference[1], rel_tol=1e-4, abs_tol=1e-4)
            for value in spacing_xy
        ):
            raise DicomConversionError(
                f"Inconsistent in-plane spacing across slices: {sorted(spacing_xy)}."
            )
    if len(orientations) > 1:
        reference = orientations[0]
        if any(
            not all(
                math.isclose(value, reference[index], rel_tol=1e-4, abs_tol=1e-4)
                for index, value in enumerate(orientation)
            )
            for orientation in orientations[1:]
        ):
            raise DicomConversionError(
                "Inconsistent image orientation across slices. "
                "The series must be checked or registered before use."
            )
    if len(positions) >= 2:
        distances = [
            math.sqrt(sum((positions[index][axis] - positions[index - 1][axis]) ** 2 for axis in range(3)))
            for index in range(1, len(positions))
        ]
        if len(distances) >= 2:
            reference = sum(distances) / len(distances)
            if reference <= 0:
                raise DicomConversionError("Slice positions do not define a usable 3D volume.")
            if any(
                not math.isclose(distance, reference, rel_tol=0.05, abs_tol=1e-3)
                for distance in distances
            ):
                raise DicomConversionError(
                    "Inconsistent slice spacing across the series. "
                    "The volume may be irregular or require resampling/registration."
                )


def convert_series(directory: Path, output: Path, series_id: str | None = None) -> None:
    try:
        import SimpleITK as sitk
    except ImportError as error:
        raise DicomConversionError(
            "SimpleITK is required for DICOM conversion. "
            "Install it with: python -m pip install -r requirements-dicom.txt"
        ) from error

    if not directory.is_dir():
        raise DicomConversionError("The DICOM directory does not exist.")
    if not (output.name.lower().endswith('.nii') or output.name.lower().endswith('.nii.gz')):
        raise DicomConversionError("The output must end in .nii or .nii.gz.")
    if output.exists():
        raise DicomConversionError("The output already exists. Choose a new filename.")
    ids = list(sitk.ImageSeriesReader.GetGDCMSeriesIDs(str(directory)) or [])
    if not ids:
        raise DicomConversionError("No DICOM series found in the directory.")
    if series_id is None:
        if len(ids) != 1:
            raise DicomConversionError(
                "Multiple DICOM series found. Select one with --series-id: " + ', '.join(ids)
            )
        series_id = ids[0]
    if series_id not in ids:
        raise DicomConversionError(
            f"The requested series ID {series_id!r} was not found."
        )
    filenames = sitk.ImageSeriesReader.GetGDCMSeriesFileNames(str(directory), series_id)
    if len(filenames) < 2:
        raise DicomConversionError("A 3D volume requires at least two slices.")
    reader = sitk.ImageSeriesReader()
    reader.SetFileNames(filenames)
    reader.MetaDataDictionaryArrayUpdateOn()
    reader.LoadPrivateTagsOff()
    try:
        image = reader.Execute()
    except (RuntimeError, ValueError, OSError) as error:
        raise DicomConversionError(f"SimpleITK could not read the selected series: {error}") from error
    if image.GetDimension() != 3 or image.GetSize()[2] < 2:
        raise DicomConversionError("The selected series is not a 3D volume.")

    modality = _read_modality(reader, len(filenames))
    if modality is None:
        raise DicomConversionError(
            "DICOM modality metadata (0008,0060) is missing. "
            "Conversion requires an explicit CT or MR classification."
        )
    _validate_slice_geometry(reader, len(filenames))

    output.parent.mkdir(parents=True, exist_ok=True)
    try:
        sitk.WriteImage(image, str(output), True)
    except (RuntimeError, ValueError, OSError) as error:
        raise DicomConversionError(f"Could not write the NIfTI output: {error}") from error


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('directory', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('--series-id')
    args = parser.parse_args()
    try:
        convert_series(args.directory, args.output, args.series_id)
    except DicomConversionError as error:
        parser.exit(1, f'Conversion failed: {error}\n')
    except (RuntimeError, OSError) as error:
        parser.exit(1, f'Conversion failed: {error}\n')
    print(
        f'Wrote {args.output}. '
        "The result preserves the selected series geometry; separate acquisitions "
        "require explicit registration, and CT or MR conversion does not imply "
        "compatibility with an MRI-trained inference model."
    )


if __name__ == '__main__':
    main()
