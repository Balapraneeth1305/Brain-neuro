# Reproducible 3D research training

This guide covers the separate MONAI 3D BraTS tumour and anatomical segmentation trainers. They are research pipelines, not clinically validated systems. Training requires authorized local images and labels; this repository does not download datasets or provide compatible trained 3D checkpoints. Dataset sources and access terms are described in [DATASETS.md](DATASETS.md).

## Data and label contracts

Use an authorized JSONL manifest and preserve its exact prepared copy with the run. `prepare_datasets.py` validates image/label geometry, writes a channel-last image stack and metadata sidecar, and assigns deterministic subject-level `train`, `validation`, and `test` splits (default seed `42`, approximately 70/15/15). It requires at least three unique subjects and places at least one subject in each split. Reuse a stable pseudonymous `subject_key` for every session and known repeat appearance of a person; otherwise cross-release leakage cannot be detected. Keep manifests and imaging outside source control.

### BraTS tumour model

- **Inputs:** one co-registered 3D NIfTI per MRI sequence: `T1`, `T1ce`, `T2`, and `FLAIR`, in that exact order. Spatial shape and affine must agree; input geometry must declare millimeters.
- **Labels:** genuine BraTS `brats_124` references with values `{0, 1, 2, 4}` (`0` background, `1` NCR/NET, `2` edema, `4` enhancing tumour). Output is three overlapping regions: `WT={1,2,4}`, `TC={1,4}`, `ET={4}`.
- **Provenance:** use the authorized BraTS release and retain its citation and expert-label provenance. Do not substitute anatomical labels, derived pseudo-labels, or the legacy 2D checkpoint.
- **Labeled splits:** the prepared manifest loader requires an existing `label_path` for every record, including `test`. Use labeled cases for train, validation, and held-out test; an official challenge partition whose labels are withheld cannot serve as this pipeline's test split. Training uses train/validation, and the evaluator uses test.
- **Missing sequences:** modality dropout defaults to `0`. Incomplete inputs are supported only when a checkpoint was trained with a positive `--modality-dropout-prob`; the saved checkpoint must declare that contract.

Example raw manifest record (paths are relative to `--input-root`):

```json
{"dataset":"BraTS2020","subject_key":"sub-001","session_id":"ses-01","task":"tumor","modalities":{"T1":"case/T1.nii.gz","T1ce":"case/T1ce.nii.gz","T2":"case/T2.nii.gz","FLAIR":"case/FLAIR.nii.gz"},"label_path":"case/seg.nii.gz","label_kind":"brats_124","label_provenance":"expert"}
```

### Anatomical model

- **Inputs:** one T1-weighted 3D MRI volume. For a 4D prepared image, the metadata sidecar must identify its T1 channel.
- **Labels:** `freesurfer_aseg`, `synthseg`, `manual_anatomical`, or `atlas_propagated`. The model has 26 classes: background plus selected FreeSurfer aseg IDs `{2,3,4,7,8,10,11,12,13,16,17,18,26,41,42,43,46,47,49,50,51,52,53,54,58}`. Other label IDs are ignored by the loss, not converted to background.
- **Provenance:** by default training accepts only provenance marked `expert`, `manual`, `manual ground truth`, or `expert ground truth`. `--allow-derived-labels` is an explicit opt-in for authorized derived labels; resulting scores measure agreement with those pseudo-labels, not expert accuracy. Use one dataset per anatomy manifest; the loader rejects mixed-dataset manifests.

Example raw manifest record using a derived label (the opt-in is required at training time):

```json
{"dataset":"OASIS-1","subject_key":"sub-001","session_id":"ses-01","task":"anatomy","modalities":{"T1":"case/T1.nii.gz"},"label_path":"case/aseg.mgz","label_kind":"freesurfer_aseg","label_provenance":"FreeSurfer-derived"}
```

Do not represent BraTS tumour masks as anatomical labels or treat generated/atlas-propagated labels as manual ground truth.

### Mindboggle-101 subject-space preparation

Use `prepare_anatomical_pairs.py` for Mindboggle T1 images paired with labels already registered into the same subject's patient space. It accepts exactly one 3D T1 and one label volume per record, requires matching shape/affine and millimeter units, then reuses the anatomy training/inference preprocessing (canonical orientation, 1 mm resampling, cubic MRI interpolation, nearest-neighbor label interpolation, and the shared T1 z-score). The source data are read-only; prepared images, labels, and metadata are written to a new output directory.

The raw manifest must include a stable pseudonymous `subject_key`, exact source and label provenance, schema, and human-verified license attestations. `verified: true` records that the operator checked the exact files and terms; it is not an automatic legal determination or a substitute for access approval.

Mindboggle-101 DKT31 cortical IDs (`1002`, `1003`, `1005`–`1031`, `1034`, `1035` and their `2000`-series right-hemisphere counterparts) are not equivalent to the application's broad aseg cortex classes and are excluded, not coerced into another class. Known non-target aseg/wmparc IDs are also excluded. Supported source IDs are mapped only through the existing application table; unknown IDs fail by default. `--allow-unknown-labels` is an explicit opt-in that leaves those voxels ignored and records them in `label_audit.json`.

OASIS-TRT-20 labels are optional **derived pseudo-labels**, not expert ground truth. They must already have been registered into the paired Mindboggle T1 subject space using nearest-neighbor interpolation. The wrapper does not perform registration; it requires the saved transform file(s), method, the cited compressed atlas SHA-256, a verified Apache-2.0 source record, and an explicit attestation that cross-dataset terms permit the intended use. OASIS access restrictions and Mindboggle terms must be checked for the exact releases before creating or distributing adaptations. Keep OASIS-TRT labels in a separate preparation run from Mindboggle manual labels, and pass `--allow-derived-labels` to training only after confirming the use is permitted.

Example Mindboggle manual-label input manifest record:

```json
{"dataset":"Mindboggle-101","subject_key":"mb-sub-001","session_id":"ses-01","task":"anatomy","modalities":{"T1":"sub-001/T1.nii.gz"},"label_path":"sub-001/dkt_aseg.nii.gz","label_kind":"manual_anatomical","label_provenance":"manual","label_source":"Mindboggle-101","label_schema":"mindboggle101_dkt31_aseg","image_license":{"spdx_id":"CC-BY-4.0","reference":"https://osf.io/nhtur/","verified":true},"label_license":{"spdx_id":"CC-BY-4.0","reference":"https://osf.io/nhtur/","verified":true}}
```

For OASIS-TRT-20 propagated labels, use `label_kind: "atlas_propagated"`, `label_source: "OASIS-TRT-20"`, `label_schema: "oasis_trt20_dkt31_cma"`, the OASIS-TRT label license record, `source_atlas_sha256: "e270e68eaa2d627a49b84e99a382ef782177d0935ffc122b7cc5bf561cd9f2c7"`, `oasis_cross_dataset_terms_verified: true`, and a `registration` object containing `method`, existing `transform_paths`, and `"label_interpolation": "nearest"`. The hash is the cited upstream compressed file's hash; the wrapper checks the manifest attestation but cannot prove the provenance of a transformed label volume.

## Preprocessing and train/inference consistency

For both workflows, prepare data with `--normalization none`. This avoids applying a second normalization before model preprocessing.

**BraTS:** preparation stores `T1, T1ce, T2, FLAIR` as channel-last data and records that order in metadata. Training loads cases through `load_prepared_case`; individual-modality inference loads them through `load_individual_modality_paths`. Both call the same `preprocess_modality_dict`: closest-RAS canonicalization, 1 mm isotropic resampling (trilinear MRI, nearest-neighbor labels), then zero-preserving per-modality z-score over nonzero voxels. Prepared-stack inference checks that metadata order exactly matches the four-channel contract.

**Anatomy:** training and evaluation use `_prepare_pair`; inference uses the same T1 channel selector, closest-RAS canonicalization, 1 mm isotropic resampling (cubic MRI, nearest-neighbor labels), and per-volume nonzero z-score while preserving zero background. Anatomical inference returns masks in the source image grid/geometry.

Focused tests compare the actual preprocessed tensors used by the training/evaluation and inference paths on synthetic volumes. Augmentation is applied after preprocessing and only during training; it does not alter inference normalization.

## Python and hardware

Use Python 3.11 and a dedicated environment per model. The checked-in `requirements-brats3d.txt` and `requirements-anatomical.txt` pin CPU-only `torch==2.6.0+cpu` and the direct model dependencies. These manifests are the reproducible baseline:

```powershell
py -3.11 -m venv .venv-brats3d
.\.venv-brats3d\Scripts\python.exe -m pip install -r requirements-brats3d.txt

py -3.11 -m venv .venv-anatomical
.\.venv-anatomical\Scripts\python.exe -m pip install -r requirements-anatomical.txt
```

Both trainers have a CPU path (`--cpu` forces it) and use CUDA automatically when a CUDA-enabled PyTorch build is available. The checked-in dependency files are CPU-only; installing either file does not enable GPU training. The Colab notebooks install package ranges and rely on their runtime's PyTorch build, so they are convenience workflows rather than fully locked CUDA environments. For GPU runs, use a PyTorch/CUDA build compatible with the host driver and MONAI version, and archive its exact `torch`/CUDA versions, GPU model, Python version, and `pip freeze` output. Do not infer compatibility from a successful package install alone.

There is no measured minimum GPU VRAM, system RAM, or training time in this repository. Defaults are 128³ patches and batch size 1; the BraTS model has four input channels and the anatomy model one. Start with a short pilot on the target hardware and monitor memory. `--cache-volumes` preloads/resamples all training volumes into host RAM and should only be enabled when the full cache fits comfortably. `--amp` applies only to CUDA training.

Seeds control split assignment and the trainers' random-number generators, but bit-for-bit determinism across hardware, CUDA/cuDNN versions, and kernels is not guaranteed. Record the source revision, prepared manifest, dataset release/terms, seed, full command, package freeze, and hardware/runtime details with each run.

The BraTS trainer uses a MONAI 3D U-Net with channels `(32, 64, 128, 256)`, two residual units, AdamW, a cosine learning-rate schedule, and a 0.5 Dice / 0.5 BCE loss by default. It samples foreground-biased patches, applies random axis flips and mild foreground intensity scale/shift, and optionally applies modality dropout. The anatomical trainer uses a one-channel, 26-class MONAI 3D U-Net with channels `(16, 32, 64, 128)`, two residual units, AdamW, and equal-weight multiclass Dice plus cross-entropy; ignored label IDs (`255`) are excluded from both losses. It samples a recognized foreground-centered patch 75% of the time, flips paired MRI/labels with left-right label-ID remapping, and applies mild scale/shift to nonzero T1 intensities. Each epoch records full-volume validation Dice by structure; the best checkpoint is selected by validation macro Dice.

The anatomy CLI automatically uses CUDA when a CUDA-enabled PyTorch build is installed and available; `--cpu` forces CPU execution. The checked-in anatomy requirements are CPU-only. There is no measured minimum GPU VRAM, host RAM, or full-training runtime. The default patch is `128³` with batch size 1; memory grows with patch volume, batch size, and U-Net channel widths. Start with the small CPU smoke test below, then use a short pilot on the target GPU and monitor both GPU memory and host RAM. Leave `--cache-volumes` off unless the complete preprocessed training cohort fits comfortably in RAM. CPU smoke settings validate code and checkpoint compatibility only; they are not a practical full-training recommendation.

## End-to-end workflow

Create each prepared output directory as a new path outside the raw input root. The generic preparer below is suitable for BraTS and other authorized datasets that meet its schema. For the licensed Mindboggle anatomy workflow, use `prepare_anatomical_pairs.py` so source-license and label-schema attestations are validated:

```powershell
py -3.11 prepare_datasets.py `
  --manifest C:\data\brats.jsonl `
  --input-root C:\data `
  --output-root C:\prepared-brats `
  --seed 42 `
  --normalization none

py -3.11 prepare_datasets.py `
  --manifest C:\data\anatomy.jsonl `
  --input-root C:\data `
  --output-root C:\prepared-anatomy `
  --seed 42 `
  --normalization none
```

Validate anatomical pairs and split assignments without creating output files:

```powershell
py -3.11 prepare_anatomical_pairs.py `
  --manifest C:\data\mindboggle_anatomy.jsonl `
  --input-root C:\data `
  --output-root C:\prepared-mindboggle-anatomy `
  --seed 42 `
  --dry-run
```

After reviewing the dry-run label and geometry audit, prepare the data by omitting `--dry-run`. The output contains `manifest.jsonl`, separate `train.jsonl`, `validation.jsonl`, and `test.jsonl` manifests, per-subject metadata, `label_audit.json`, and `preparation.json`. Each known subject and all its sessions are assigned to one split. The command requires at least three unique subjects and refuses an output directory that already exists or is inside the source root. Use the combined `manifest.jsonl` with the trainer/loader, which verifies all three splits; the individual split manifests are for inspection and downstream workflows that explicitly accept a single split.

Actual preparation command after the dry-run succeeds:

```powershell
py -3.11 prepare_anatomical_pairs.py `
  --manifest C:\data\mindboggle_anatomy.jsonl `
  --input-root C:\data `
  --output-root C:\prepared-mindboggle-anatomy `
  --seed 42
```

No Mindboggle-101 subject files are currently present in this repository, so this command has not produced a real cohort manifest here. Do not substitute the local OASIS-30 template/atlas pair as subject-level training cases.

Check the generated manifest and sidecars before training: all three splits must be present, subject keys must not leak across splits, geometry must be valid, channel metadata must match the model contract, and label provenance/terms must be understood. Do not tune or select checkpoints using the test split.

Run the focused preprocessing and manifest tests in the appropriate environment:

```powershell
.\.venv-brats3d\Scripts\python.exe -m pip install pytest==8.3.5
.\.venv-brats3d\Scripts\python.exe -m pytest -q tests\test_tumor_segmentation_3d.py tests\test_prepare_datasets.py

.\.venv-anatomical\Scripts\python.exe -m pip install pytest==8.3.5
.\.venv-anatomical\Scripts\python.exe -m pytest -q tests\test_anatomical_segmentation.py tests\test_anatomical_dataset_preparation.py tests\test_prepare_datasets.py
.\.venv-anatomical\Scripts\python.exe -m pytest -q tests\test_anatomical_training.py
```

The last test performs a one-epoch CPU smoke run on three tiny synthetic subjects, verifies that the saved checkpoint loads through the application loader, and runs the held-out full-volume per-structure evaluator. It does not use patient data or establish model accuracy.

Train the pinned CPU baseline with explicit defaults:

```powershell
.\.venv-brats3d\Scripts\python.exe train_brats_3d.py `
  --manifest C:\prepared-brats\manifest.jsonl `
  --data-root C:\prepared-brats `
  --output C:\model-output\brats_3d_unet.pt `
  --epochs 100 --batch-size 1 --patch-size 128 128 128 `
  --patches-per-volume 2 --learning-rate 0.0001 --dice-weight 0.5 `
  --val-interval 5 --modality-dropout-prob 0 --workers 0 --seed 42 --cpu

.\.venv-anatomical\Scripts\python.exe train_anatomical.py `
  --manifest C:\prepared-mindboggle-anatomy\manifest.jsonl `
  --data-root C:\prepared-mindboggle-anatomy `
  --output C:\research-models\anatomical\anatomical_unet.pt `
  --epochs 100 --batch-size 1 --patch-size 128 128 128 `
  --patches-per-volume 4 --learning-rate 0.0001 --workers 0 --seed 42 --cpu
```

Append `--allow-derived-labels` to the anatomy command only after confirming the dataset terms and recording that these are pseudo-labels. For CUDA runs, use an environment built with a compatible CUDA-enabled PyTorch version, remove `--cpu`, and add `--amp` only if CUDA is available.

The anatomy trainer defaults to `research_checkpoints\anatomical_unet.pt`, which is ignored by Git and separate from the application's root-level `anatomical_unet.pt` default. Keep training outputs in a research-only directory; do not copy or mount a checkpoint into production defaults unless explicitly intended. The best checkpoint contains its architecture and label mapping, training configuration/history through the selected epoch, validation metrics, manifest hash, data provenance, and runtime details. Alongside it, the trainer writes a JSON metadata sidecar and a complete per-epoch `*_history.json` containing train loss and validation Dice by structure.

For each run, save the exact environment, source revision, prepared manifest hash, and command log. Keep the manifest itself in the authorized project storage:

```powershell
New-Item -ItemType Directory -Force C:\model-output | Out-Null
git rev-parse HEAD | Set-Content C:\model-output\source-revision.txt
.\.venv-brats3d\Scripts\python.exe -m pip freeze | Set-Content C:\model-output\brats3d-pip-freeze.txt
Get-FileHash C:\prepared-brats\manifest.jsonl -Algorithm SHA256 |
  Format-List | Out-File C:\model-output\brats3d-manifest-hash.txt
.\.venv-brats3d\Scripts\python.exe -c "import torch; print(torch.__version__, torch.version.cuda, torch.cuda.is_available())" |
  Set-Content C:\model-output\brats3d-torch-runtime.txt
```

Capture the full training command in the run record too; the checkpoint sidecar does not contain every command-line hyperparameter or the manifest contents.

Each trainer evaluates validation data during training and saves the best checkpoint by validation macro Dice, with model configuration/provenance JSON and an epoch history file. Evaluate the held-out test split once after training:

```powershell
.\.venv-brats3d\Scripts\python.exe evaluate_brats_3d.py `
  --manifest C:\prepared-brats\manifest.jsonl `
  --data-root C:\prepared-brats `
  --checkpoint C:\model-output\brats_3d_unet.pt `
  --output C:\model-output\brats_3d_test_metrics.json --cpu

.\.venv-anatomical\Scripts\python.exe evaluate_anatomical.py `
  --manifest C:\prepared-mindboggle-anatomy\manifest.jsonl `
  --data-root C:\prepared-mindboggle-anatomy `
  --checkpoint C:\research-models\anatomical\anatomical_unet.pt `
  --output C:\model-output\anatomical_test_metrics.json --cpu
```

This evaluates full held-out volumes and reports per-subject and per-structure Dice, IoU, precision, recall, HD95, ASSD, and physical volume error. Review per-subject/per-structure results, not only the macro mean; empty structures can have undefined surface metrics. Never use test subjects for checkpoint selection. Anatomy scores against derived labels are agreement scores only. Keep the test metrics, checkpoint, sidecar, history, prepared manifest, run command, and environment record together.

## Reproducibility limits

The scripts do not enforce deterministic GPU kernels, and a seed alone does not guarantee bitwise-identical weights. The Python dependency manifests pin direct packages but do not lock every transitive package; retain `pip freeze` for the realized environment. The notebooks currently use package ranges and host-managed PyTorch, so record the runtime. No training run, dataset access, model-performance claim, or clinical validation is implied by these instructions.
