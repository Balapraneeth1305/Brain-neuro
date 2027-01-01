# Brain MRI datasets and preparation

An explicitly invoked public MSD pilot preparation utility and its attribution,
label mapping and limitations are documented in [TRAINING_PILOT_RESULTS.md](TRAINING_PILOT_RESULTS.md).

**Reviewed: 2026-12-21.** The standard preparation pipeline uses local manifests. The optional MSD pilot utility downloads a small public subset only when explicitly invoked. Obtain other datasets from their official sources and review their current terms. Do not commit access-controlled imaging to source control.

## Dataset roles and provenance

| Resource | Origin, format, labels, and access | Appropriate use |
| --- | --- | --- |
| **BraTS 2020** | Official [CBICA BraTS 2020 data page](https://www.med.upenn.edu/cbica/brats2020/data.html) describes multi-institutional pre-operative glioma MRI, provided as `.nii.gz`. Each case has T1, post-contrast T1 (T1Gd/T1ce), T2, and T2-FLAIR; the release is skull-stripped, co-registered, and interpolated to 1 mm³. Expert-approved tumor labels use `0=background`, `1=NCR/NET`, `2=edema`, `4=ET`. The [official registration/data request page](https://www.med.upenn.edu/cbica/brats2020/registration.html) requires an approved CBICA IPP account and data request. It says research use is allowed when the challenge is appropriately referenced; it does not state an SPDX license or grant a blanket redistribution right. Cite the required publications and follow the challenge conditions. | Primary supervised **tumor** segmentation dataset. Train the tumor model using BraTS labels only. It is not a normal-brain anatomical parcellation dataset. Validation data from the portal has no ground-truth labels; test data is controlled to challenge participants. |
| **OASIS-1** | Official [OASIS-1 page](https://sites.wustl.edu/oasisbrains/home/oasis-1/) describes 416 participants and 434 sessions, with repeated T1-weighted MRI scans. The page links raw archives and separately distributed FreeSurfer outputs; its landing page does not promise one image extension across all packages, so check the release factsheet/data dictionary. Access is through the [OASIS request page](https://sites.wustl.edu/oasisbrains/home/access/). Its agreement restricts use to non-commercial academic research absent written permission, prohibits re-identification and redistribution, requires safeguards and acknowledgement/citation, and requires secure destruction/return when the project ends or OASIS requests it. | Useful for **anatomical** segmentation development or evaluation. FreeSurfer-derived maps are algorithm-generated labels, not expert manual ground truth. Keep label provenance explicit. Not a tumor-label source. |
| **OASIS-2** | Official [OASIS-2 page](https://sites.wustl.edu/oasisbrains/home/oasis-2/) describes 150 participants, 373 longitudinal sessions, and repeated T1-weighted scans. Access and terms are managed through OASIS; see the request page above. The official access form says “Do not combine datasets”; confirm the permitted scope with OASIS before pooling OASIS releases. | Anatomical/longitudinal research only. Keep all sessions from a participant in one split. No BraTS-style tumor labels. |
| **OASIS-3** | Official [OASIS-3 page](https://sites.wustl.edu/oasisbrains/home/oasis-3/) describes longitudinal multimodal MR (including T1w, T2w, FLAIR, ASL, SWI, TOF, fMRI, and DTI), PET and CT; many MR sessions include FreeSurfer-produced volumetric segmentations. Access is controlled through OASIS/NITRC after review. As of the review date, the official page says OASIS-3/4 access requests are closed for the holiday period and directs users to check again in 2027. The OASIS agreement and no-redistribution/security requirements apply. | Anatomical segmentation, multimodal research, and longitudinal analyses where access terms permit. FreeSurfer maps are derived labels, not manually adjudicated ground truth. CT/PET availability does not make OASIS a tumor-segmentation dataset. |
| **USCBrain Atlas** | The [USCBrain_atlas GitHub repository](https://github.com/ajoshiusc/USCBrain_atlas) describes itself as source code for making the atlas; its code repository declares **GPL-2.0**. Its code references HCP resting-state data and cortical surface parcellation. The repository does not establish a license for an independently distributed atlas artifact or for the underlying HCP participant data. Obtain any atlas files and data-use permissions from their authoritative source and inspect their own terms. | A possible **cortical atlas/parcellation reference**, not a BraTS tumor dataset and not, by itself, a ready-to-train subject MRI/ground-truth cohort. Do not use the code license as evidence that atlas data or HCP data can be redistributed. |
| **MONAI wholeBrainSeg_Large_UNEST_segmentation (pretrained PyTorch/MONAI model; not a dataset)** | The [MONAI/wholeBrainSeg_Large_UNEST_segmentation](https://huggingface.co/MONAI/wholeBrainSeg_Large_UNEST_segmentation) Model Zoo bundle is released under **Apache-2.0** (MONAI Consortium). It segments **133 whole-brain anatomical classes** from a single T1-weighted MRI resampled to 1 mm isotropic resolution using 96 × 96 × 96 sliding-window patches. **Prerequisite / limitation:** inputs must be preprocessed with bias-field correction / intensity harmonization and **affine-registered to MNI305 space**; it is not contrast-agnostic and requires inverting the registration to return patient-space masks. | Strong public **pretrained PyTorch/MONAI** baseline for T1-weighted whole-brain parcellation when you can run MNI305 affine registration. Use its predictions as research segmentations or weak labels unless validated on your target cohort against expert annotations. |
| **SynthSeg (pretrained anatomical segmenter; not a dataset)** | The [official SynthSeg repository](https://github.com/BBillot/SynthSeg) describes contrast- and resolution-robust brain segmentation and cortical parcellation (including SynthSeg 2.0 `synthseg_parc_2.0.h5` / `synthseg_robust_2.0.h5`). It documents MRI inputs and an optional `--ct` path for Hounsfield-scaled CT. The repository and distributed pretrained model weights are released under **Apache-2.0**. Note that SynthSeg runs in **TensorFlow/Keras** rather than PyTorch/MONAI. Its outputs are anatomical segmentations, not tumor labels. The README notes that outputs are at 1 mm isotropic resolution and documents `--resample` for aligned visualization. | Recommended contrast-agnostic pretrained baseline for anatomical segmentation on heterogeneous clinical MRI (and, with its documented CT mode, anatomical CT segmentation). Use it to generate predictions or weak labels, not as expert ground truth and not as a tumor detector. Validate its outputs on the target population and retain its output-space geometry. |
| **Existing local HDF5 files and notebook provenance** | The checked-in notebook records downloading `awsaf49/brats2020-training-data` from Kaggle and its captured Kaggle metadata says `CC0-1.0`. This is a third-party repackaging, not the official CBICA distribution. The repository also contains three `volume_41_slice_*.h5` files and a checkpoint; their individual origin and any preprocessing/affine history cannot be independently recovered from those files in this audit. A Kaggle-side license label alone does not establish rights to the upstream scans or derivative files. | Do not treat these files as the authoritative BraTS source or as orientation-preserving 3D volumes. The new pipeline rejects HDF5 and requires a geometry-bearing 3D medical image. Verify provenance and rights before reuse or redistribution. |

### Official sources and citations

- [BraTS challenge index](https://www.med.upenn.edu/cbica/brats/) links current and archived challenge instances.
- [BraTS 2020 data description](https://www.med.upenn.edu/cbica/brats2020/data.html) and [registration/data request](https://www.med.upenn.edu/cbica/brats2020/registration.html).
- [OASIS project](https://sites.wustl.edu/oasisbrains/), [data access terms](https://sites.wustl.edu/oasisbrains/home/access/), and the dataset-specific pages above.
- [USCBrain atlas code and license](https://github.com/ajoshiusc/USCBrain_atlas).
- [MONAI wholeBrainSeg_Large_UNEST_segmentation bundle](https://huggingface.co/MONAI/wholeBrainSeg_Large_UNEST_segmentation) (Apache-2.0, T1w MRI, 133 classes, MNI305 prerequisite).
- [SynthSeg code, models, prediction instructions, and citations](https://github.com/BBillot/SynthSeg).

Use the citations specified by each dataset. Do not infer the license of data from a model's software license, a mirror's metadata, or the license of code used to process the data.

## Which data trains which model

1. **Tumor model:** use BraTS scans and BraTS expert tumor labels. The common BraTS label IDs are preserved (`1`, `2`, `4`); do not silently relabel them or merge them with anatomical classes.
2. **Anatomical model:** use T1-weighted scans paired with explicitly identified anatomical labels. OASIS FreeSurfer segmentations are useful as *derived/pseudo-labels* if the applicable OASIS terms permit that research. SynthSeg can provide a pretrained inference baseline or pseudo-labels, but its predictions are not independent reference truth.
3. **USCBrain:** use only as a separately licensed atlas/reference where the atlas is applicable. Registration can propagate atlas ROIs to a subject image, but those propagated ROIs are atlas-derived labels, not expert subject-specific annotations.
4. **Do not train one three-channel tumor output head on anatomy labels.** If a future model shares an encoder across tasks, use separate task-specific heads/losses and omit the labels unavailable for each sample.

## Combining cohorts and registration

BraTS 2020 is already skull-stripped and registered to a common template at 1 mm³. OASIS data are acquired across subjects, sessions, and protocols; do not assume matching shape, orientation, voxel spacing, or affine. USCBrain atlas coordinates are a separate reference space.

- Training and evaluating anatomy and tumor models separately does not require pooling their images or labels.
- For a common voxelwise model or direct atlas comparison, register each OASIS/atlas image to the selected reference space and save the transform. Resample intensities with an appropriate continuous interpolator and labels with **nearest-neighbor** interpolation only.
- Preserve the original image, affine, spacing, orientation, transform, and resampling provenance. Do not overwrite source volumes or treat a matching array shape as proof of alignment.
- Ask OASIS whether the proposed cross-release or cross-dataset combination is permitted. Its access form explicitly warns against combining datasets.

## Manifest and pipeline

The pipeline accepts local 3D NIfTI (`.nii`, `.nii.gz`) and FreeSurfer MGH/MGZ (`.mgh`, `.mgz`) inputs. OASIS release archives can have different encodings; convert unsupported inputs only with a documented, geometry-preserving conversion. It does not download data, convert DICOM, infer missing geometry, or silently register/resample. Each JSONL record represents one subject/session and lists all aligned modalities plus one label file. Example schema (replace every placeholder with an authorized local path and pseudonymous key; this is not a dataset record):

```json
{"dataset":"BraTS2020","subject_key":"<stable-pseudonymous-subject-key>","session_id":"<session>","task":"tumor","modalities":{"T1":"<case>\\T1.nii.gz","T1ce":"<case>\\T1ce.nii.gz","T2":"<case>\\T2.nii.gz","FLAIR":"<case>\\FLAIR.nii.gz"},"label_path":"<case>\\seg.nii.gz","label_kind":"brats_124","label_provenance":"expert"}
{"dataset":"OASIS-1","subject_key":"<stable-pseudonymous-subject-key>","session_id":"<session>","task":"anatomy","modalities":{"T1":"<case>\\T1.nii.gz"},"label_path":"<case>\\aseg.mgz","label_kind":"freesurfer_aseg","label_provenance":"FreeSurfer-derived"}
```

`subject_key` must be a stable, non-identifying key: all sessions and any known cross-release appearances of the same person must use the same key. Do not use names, dates of birth, medical record numbers, or other direct identifiers. Verify the input cohort's own data-use terms before creating derivatives.

Install the image I/O dependency using the project's normal environment, then run:

```powershell
py -3.11 -m pip install -r requirements.txt
py -3.11 prepare_datasets.py `
  --manifest C:\data\manifest.jsonl `
  --input-root C:\data `
  --output-root C:\prepared-brain-data `
  --seed 42 `
  --normalization none
```

The output directory must not already exist and must be outside the input root. The script creates `train/`, `validation/`, and `test/` subdirectories, 4D channel-last NIfTI image stacks, integer label volumes, JSON geometry/provenance sidecars, and a `manifest.jsonl`. Tumor channels are ordered `T1`, `T1ce`, `T2`, `FLAIR`. Anatomical channels are ordered by modality name.

The default normalization is `none`; this avoids changing data distributions implicitly and must be aligned with the model's training preprocessing. `--normalization zscore_nonzero` is an explicit per-volume, per-modality option and is recorded in sidecars. It is not interchangeable with the current notebook's slice-wise min–max normalization.

The pipeline checks 3D shape, finite values, invertible affine, positive voxel spacing, cross-modality and image/label spatial agreement, integer label values, and the BraTS `0/1/2/4` label set. It rejects mismatched geometry rather than silently resampling. It preserves the effective affine and axis directions, records source form matrices/codes and spacing, and writes the stacked image and label using the same affine. It does not decide whether a pseudo-label is clinically correct.

Splits are deterministic and assigned by `subject_key` (default seed 42, approximately 70/15/15). All sessions for a subject stay together. The same key must be reused if a person is known to appear in more than one release; otherwise no software can detect that cross-release leakage. For very small cohorts, the script requires at least three unique subjects and forces at least one subject into each split.

This is a preparation pipeline, not a training/inference migration. The existing notebook and API consume custom 2D HDF5 slices, so they cannot directly consume these geometry-preserving 3D NIfTI outputs. Add and validate a model-specific volume/slice loader before training or serving with the new outputs; do not convert the new volumes to 2D HDF5 while discarding their geometry.

## 3D anatomical segmentation model

The project now includes a separate, research-only anatomical path:

- [Colab notebook](notebooks/anatomical_segmentation_colab.ipynb): mount private Drive storage, inspect data provenance/splits, run utility tests, train, evaluate the held-out test subjects, and perform inference. It downloads packages only, **not imaging datasets or labels**. Its package ranges and host-managed PyTorch runtime are not a locked CUDA environment; see [TRAINING_WORKFLOW.md](TRAINING_WORKFLOW.md) for the pinned CPU baseline and run-record requirements.
- [anatomical_segmentation.py](anatomical_segmentation.py): NIfTI validation, T1 selection, RAS canonicalization, 1 mm isotropic resampling (cubic MRI interpolation; nearest-neighbor labels), nonzero-voxel z-score normalization, label mapping, volumetric and surface-distance metrics (Dice, IoU, precision, recall, absolute volume error in mm³, symmetric HD95 and ASSD in mm), source-grid restoration (including `MGHImage` → NIfTI-1 headers with `mm` units), and PLY mesh + `meshes_manifest.json` export.
- [train_anatomical.py](train_anatomical.py): MONAI 3D U-Net with PyTorch Dice + cross-entropy loss (plus optional `--cache-volumes` for Colab speed and `--amp` for CUDA mixed precision). Other nonzero FreeSurfer aseg labels are ignored by the loss rather than mislabeled as background. The label map currently targets bilateral cerebral white matter/cortex, lateral ventricles, cerebellum white matter/cortex, thalamus, caudate, putamen, pallidum, hippocampus, amygdala, accumbens area, and brain stem (plus background). Output masks retain their original FreeSurfer aseg IDs.
- [infer_anatomical.py](infer_anatomical.py): safe checkpoint loading (`weights_only=True`), sliding-window inference, inverse resampling into the input grid with source affine/header retained, a JSON sidecar (`<stem>.json`, stripping `.nii.gz`) with per-structure voxel counts, volumes in mm³, and RAS centroids, and optional per-structure PLY surfaces plus `meshes_manifest.json`.
- [evaluate_anatomical.py](evaluate_anatomical.py): evaluates the held-out test subjects only and reports per-subject and per-structure Dice, IoU, precision, recall, symmetric HD95 (mm), ASSD (mm), and absolute volume error (mm³) on the resampled 1 mm isotropic grid.

Install the isolated 3D model dependencies (kept separate from the API container's dependencies):

```powershell
py -3.11 -m pip install -r requirements-anatomical.txt
```

Train from the prepared anatomy manifest and data root:

```powershell
py -3.11 train_anatomical.py `
  --manifest C:\prepared-brain-data\manifest.jsonl `
  --data-root C:\prepared-brain-data `
  --output C:\model-output\anatomical_unet.pt `
  --epochs 100 `
  --patch-size 128 128 128
```

By default, training refuses labels whose provenance is not explicitly manual/expert. For authorized FreeSurfer/SynthSeg/atlas-derived labels, pass `--allow-derived-labels` only after confirming the data terms and accepting that the model learns pseudo-label conventions. This is not a suitable route to claim expert-validated anatomical accuracy. The checkpoint stores its architecture, normalization, target spacing, label IDs, and provenance; a JSON sidecar is saved beside it.

Evaluate and infer with:

```powershell
py -3.11 evaluate_anatomical.py `
  --manifest C:\prepared-brain-data\manifest.jsonl `
  --data-root C:\prepared-brain-data `
  --checkpoint C:\model-output\anatomical_unet.pt

py -3.11 infer_anatomical.py `
  --input C:\prepared-brain-data\test\anatomy\OASIS-1\sub-123_ses-01_images.nii.gz `
  --metadata C:\prepared-brain-data\test\anatomy\OASIS-1\sub-123_ses-01_metadata.json `
  --checkpoint C:\model-output\anatomical_unet.pt `
  --output C:\model-output\sub-123_anatomy.nii.gz `
  --mesh-dir C:\model-output\sub-123_meshes
```

The model is 1-channel T1, **26 output classes** (background plus 25 selected FreeSurfer aseg labels: 12 left-hemisphere structures, 12 right-hemisphere structures, and brain stem), with patch-based training and MONAI sliding-window inference. Prepare anatomical cohorts with `--normalization none` in `prepare_datasets.py` so intensity normalization happens exactly once after canonicalization and 1 mm resampling. `prepare_datasets.py` emits `label_kind` and `label_provenance` into `manifest.jsonl`, matching `load_anatomical_manifest()`. It does not generate or download labels. Results from the derived-label pathway quantify agreement with those derivatives only; use independent manually reviewed ground truth and a held-out cohort before making accuracy or clinical claims. The existing FastAPI tumor model remains a separate 2D BraTS/HDF5 pathway and is not modified by this anatomical model.

## 3D BraTS brain tumour segmentation model

A separate, research-only **PyTorch/MONAI 3D U-Net** baseline for genuine BraTS ground-truth labels (`0/1/2/4` → hierarchical `WT`, `TC`, `ET` channels):

- [Colab GPU notebook](notebooks/brats_3d_segmentation_colab.ipynb): verify genuine BraTS manifest provenance, train with Dice/BCE loss, plot validation curves, evaluate held-out test split (Dice, IoU, HD95, volume error), run inference, and inspect orthogonal overlays. Its package ranges and host-managed PyTorch runtime are not a locked CUDA environment; see [TRAINING_WORKFLOW.md](TRAINING_WORKFLOW.md) for the pinned CPU baseline and run-record requirements.
- [tumor_segmentation_3d.py](tumor_segmentation_3d.py): shared preprocessing/normalization (exact pass-through when already RAS 1 mm isotropic; otherwise trilinear image / nearest label resampling + zero-preserving per-modality z-score), missing-modality support, MONAI 3D `UNet`, combined Dice + BCE loss, Dice/IoU/HD95 metrics, exact affine-based physical volume calculation, and FastAPI payload builder.
- [train_brats_3d.py](train_brats_3d.py): foreground-biased 128³ patch training, optional `--modality-dropout-prob` for missing-modality robustness, `--cache-volumes`, `--amp`, cosine LR schedule, validation sliding-window Dice/IoU/HD95, self-describing `.pt` checkpoints + `.json` config + `_history.json`.
- [evaluate_brats_3d.py](evaluate_brats_3d.py): held-out test split evaluation for `WT`, `TC`, `ET` (plus optional `--drop-modality` ablation).
- [infer_brats_3d.py](infer_brats_3d.py): accepts either prepared 4D `--input` + `--metadata` or individual `--t1`/`--t1ce`/`--t2`/`--flair` NIfTI files, exports source-space discrete BraTS (`0/1/2/4`) NIfTI masks, optional 4D `(WT, TC, ET)` masks, JSON volume/centroid sidecars, and FastAPI-compatible payloads.
- **FastAPI integration ([app.py](app.py))**: non-breaking `POST /predict-3d` endpoint using lazy-loaded `MODEL_3D_PATH` (defaults to `brats_3d_unet.pt`; returns HTTP `503` if absent or MONAI is not installed, leaving the legacy 2D `/predict` endpoint untouched). Protected by `X-API-Key`, rate limiting, and size limits, and persisted into the existing `analyses` and `analysis_slices` tables.

Prepare BraTS data with `--normalization none` so normalization runs exactly once inside `tumor_segmentation_3d.py`:

```powershell
py -3.11 -m pip install -r requirements-brats3d.txt
py -3.11 prepare_datasets.py --manifest C:\data\brats.jsonl --input-root C:\data --output-root C:\prepared-brats --seed 42 --normalization none
py -3.11 train_brats_3d.py --manifest C:\prepared-brats\manifest.jsonl --data-root C:\prepared-brats --output C:\model-output\brats_3d_unet.pt --epochs 100
py -3.11 evaluate_brats_3d.py --manifest C:\prepared-brats\manifest.jsonl --data-root C:\prepared-brats --checkpoint C:\model-output\brats_3d_unet.pt
py -3.11 infer_brats_3d.py --t1 T1.nii.gz --t1ce T1ce.nii.gz --t2 T2.nii.gz --flair FLAIR.nii.gz --checkpoint C:\model-output\brats_3d_unet.pt --output pred_brats.nii.gz --fastapi-json pred_payload.json
```

The model-specific training guide documents labels, preprocessing parity, CPU/CUDA environment limits, complete PowerShell commands, and held-out evaluation. The checked-in 3D requirements install CPU-only PyTorch; use `--amp` only in a compatible CUDA environment.

### 3D BraTS checkpoint contract

A serving checkpoint must be an actual BraTS 3D checkpoint produced for this codebase. It must contain:

- `modalities = ("T1", "T1ce", "T2", "FLAIR")` in that exact channel order
- `required_modalities = ("T1", "T1ce", "T2", "FLAIR")`
- `regions = ("WT", "TC", "ET")`
- target spacing, interpolation order, patch size, normalization, threshold, and architecture fields
- `missing_modality_training_enabled = false` unless the training run used an actual positive modality-dropout probability
- model state and version/provenance metadata

The 3D BraTS checkpoint must not be the legacy 2D `best_unet_brats.pt` HDF5 model. A prepared 4D stack must also use exactly `T1, T1ce, T2, FLAIR` channel ordering. Individual uploads are validated for mm units, identical 3D shape, affine, and co-registration.

Inference rejects missing modalities unless the checkpoint explicitly declares supported modality dropout. Missing channels are not silently invented. Checkpoint provenance should identify the authorized BraTS dataset/release, expert label provenance, split subject keys, training script, modality dropout setting, preprocessing, and seed. The supplied checkpoint is not evidence of clinical validation.

All outputs are research segmentations only and are **not** validated for clinical diagnosis.
