# NeuroTwin-3D Dataset Audit

**Audit date:** 2027-01-01  
**Scope:** Local repository and common user download folders; read-only inspection of candidate files. No original dataset files were modified and no training was started.

## Summary

The requested datasets are not present as complete subject-level cohorts. The repository contains an OASIS-30-derived template bundle, one valid OASIS-TRT joint-fusion atlas label map, and an INSTANCE 2022 description document. No INSTANCE scans/labels or Mindboggle-101 cohort files were found. The OASIS files are valid spatially aligned template-space assets, but they are not subject-level MRI/ground-truth pairs.

| Dataset | Local finding | Suitable as subject-level training data? |
| --- | --- | --- |
| INSTANCE 2022 | [`INSTANCE_2022.md`](./INSTANCE_2022.md) describes the dataset; no image or label directory/archive found. | No. The dataset is non-contrast CT with intracranial-hemorrhage labels, not MRI. |
| OASIS-30 Atropos template | 14 valid template-space NIfTI volumes under [`OASIS-30_Atropos_template/`](./OASIS-30_Atropos_template/). | No. These are a population template, masks, priors, and fused atlas maps—not 30 individual scans with independent ground truth. |
| OASIS-TRT-20 | One valid uncompressed atlas label map is nested under [`OASIS-TRT-20_jointfusion_DKT31_CMA_labels_in_OASIS-30_v2.nii/`](./OASIS-TRT-20_jointfusion_DKT31_CMA_labels_in_OASIS-30_v2.nii/); individual scans are absent. | No. This is a fused atlas label map, not subject-level MRI/ground-truth pairs. |
| Mindboggle-101 | No matching directory or data files found in the repository or checked Downloads/Desktop/Documents folders. | No. The 101 individually labeled brains are not locally available. |

The local `datasets/` directory contains only `Braintest.ipynb`. No subject ID lists are available, so duplicate-subject detection across the requested datasets cannot be performed.

## Local inventory and validation

### OASIS-30 Atropos template

The extracted bundle is nested one directory below its outer folder:

```text
OASIS-30_Atropos_template/
├── OASIS-30_Atropos_template/
│   ├── .DS_Store
│   ├── README.txt
│   ├── T_template0.nii.gz
│   ├── T_template0_BrainCerebellum.nii.gz
│   ├── T_template0_BrainCerebellumExtractionMask.nii.gz
│   ├── T_template0_BrainCerebellumMask.nii.gz
│   ├── T_template0_BrainCerebellumProbabilityMask.nii.gz
│   ├── T_template0_BrainCerebellumRegistrationMask.nii.gz
│   ├── T_template0_glm_4labelsJointFusion.nii.gz
│   ├── T_template0_glm_6labelsJointFusion.nii.gz
│   └── Priors2/
│       ├── priors1.nii.gz
│       ├── priors2.nii.gz
│       ├── priors3.nii.gz
│       ├── priors4.nii.gz
│       ├── priors5.nii.gz
│       └── priors6.nii.gz
└── __MACOSX/                 # archive resource-fork metadata, not imaging data
```

The inner `README.txt` only says `MICCAI2012-Multi-Atlas-Challenge-Data`; it does not provide a per-class legend or subject manifest. The 14 valid NIfTIs all load successfully and share shape `(216, 256, 291)`, the same affine, 1.0 mm isotropic voxel spacing, spatial units `mm`, and orientation codes `L, I, A`. Temporal units are marked `unknown`; these are 3D volumes. The NIfTI header checks establish internal grid consistency, not clinical registration accuracy or source provenance.

| Asset | Observed contents | Role / limitation |
| --- | --- | --- |
| `T_template0.nii.gz` | Float32, range about 0–19.23 | Template intensity image, not an individual training scan. |
| `T_template0_BrainCerebellum.nii.gz` | Float32, range about 0–18.85 | Masked template intensity image. |
| `T_template0_BrainCerebellumExtractionMask.nii.gz`, `...BrainCerebellumMask.nii.gz`, `...RegistrationMask.nii.gz` | Integer masks with values `{0,1}` | Binary extraction/registration masks; not anatomical class ground truth. |
| `T_template0_BrainCerebellumProbabilityMask.nii.gz` | Float32, range `[0,1]` | Soft probability mask, not a discrete class map. |
| `T_template0_glm_4labelsJointFusion.nii.gz` | Float32 but integer-valued; IDs `{0,1,2,3,4}` | Joint-fusion atlas label map. The class-ID legend is absent locally. |
| `T_template0_glm_6labelsJointFusion.nii.gz` | Float32 but integer-valued; IDs `{0,1,2,3,4,5,6}` | Joint-fusion atlas label map. The class-ID legend is absent locally. |
| `Priors2/priors1.nii.gz` … `priors6.nii.gz` | Float32 probability-like maps, each within `[0,1]` | Soft tissue/structure priors, not hard labels; the prior-to-class mapping is absent locally. |

The template and fusion maps are atlas/reference products. They must not be presented as manually annotated subject-level ground truth. The files contain no subject identifiers.

### OASIS-TRT-20

The local asset is at `OASIS-TRT-20_jointfusion_DKT31_CMA_labels_in_OASIS-30_v2.nii/OASIS-TRT-20_jointfusion_DKT31_CMA_labels_in_OASIS-30_v2.nii`. The outer path is a directory with a `.nii` suffix; its inner file is an uncompressed NIfTI of 64,364,896 bytes. It loads successfully as float32 with shape `(216, 256, 291)`, 1.0 mm isotropic spacing, spatial units `mm`, and orientation `L, I, A`. Its affine and shape exactly match the OASIS-30 template grid.

The file contains 97 distinct integer-valued labels:

```text
0, 4, 5, 6, 7, 10–18, 24, 26, 28, 30, 43–46, 49–54, 58, 60, 91, 92, 630–632,
1002, 1003, 1005–1031, 1034, 1035, 2002, 2003, 2005–2031, 2034, 2035
```

ID `0` is background. The Mindboggle label documentation defines the DKT cortical IDs as 31 labels per hemisphere and describes the associated non-cortical vocabulary as FreeSurfer `wmparc`/`aseg` labels, including ventricles, subcortical structures, cerebellar structures, brain stem, and vermal labels. The observed bilateral cortical IDs and non-cortical IDs are consistent with that schema. This is a joint-fusion atlas map, not an independently annotated subject scan.

Paired with `T_template0.nii.gz`, this provides at most one template-space image/atlas-label pair. It is not 20 independent training cases. For example, the left DKT cortical labels include caudal anterior cingulate (`1002`), caudal middle frontal (`1003`), cuneus (`1005`), through insula (`1035`); the right-hemisphere counterparts use the corresponding `2000` series. Non-cortical IDs include brain stem (`16`), CSF (`24`), left/right lateral ventricles (`4`/`43`), thalami (`10`/`49`), hippocampi (`17`/`53`), and vermal lobules (`630`–`632`). See the linked Mindboggle label table for the complete names. The exact `CMA`-specific numeric legend for this particular release is not bundled locally and should be confirmed before mapping labels into a training schema.

The authoritative OSF file is named with a `.nii.gz` suffix and has size 339,288 bytes and SHA-256 `e270e68eaa2d627a49b84e99a382ef782177d0935ffc122b7cc5bf561cd9f2c7`. Because the local copy is uncompressed, its bytes cannot be compared directly with that compressed-file checksum. The local extraction contains no provenance record establishing that it came from that exact OSF file.

### INSTANCE 2022

[`INSTANCE_2022.md`](./INSTANCE_2022.md) is descriptive documentation, not a dataset manifest or image. It describes a 3D non-contrast head CT hemorrhage challenge, with `.nii.gz` source files, 100 labeled training cases, 30 validation cases without labels in the described release, and 70 closed-test cases. The local document reports anisotropic spacing (published min/median/max z spacing 4.4/5.0/10.0 mm); no local headers are available to verify any case geometry. It describes a single ICH target, but does not establish a local voxel encoding or provide masks to inspect.

The official challenge page describes 200 CT volumes and refined annotations by experienced radiologists. It announced public dataset access in September 2026, but the dataset subpage was inaccessible during this audit. The 2022 challenge agreement requires participant-only use and forbids redistribution/transfer under those challenge rules. A public download announcement is not, by itself, proof of an unrestricted license; retain and follow the terms shown for the actual current download. Regardless of its terms, INSTANCE is CT and must not be routed through an MRI-trained model.

The repository now includes `prepare_instance_2022.py`, a dedicated CT-only preparation
pipeline. It pairs official `train/data` and `train/label` cases, uses an internal split of
labelled training cases, and excludes the unlabelled `evaluation/` cases. Geometry, NIfTI
slope/intercept scaling, binary masks, CT windowing, and source-grid restoration are
covered by synthetic tests. `train_instance_ct.py` and `infer_instance_ct.py` add a
separate MONAI 3D binary ICH research model with patient-space prediction output. The
actual INSTANCE scans and masks remain absent locally, so no real-data training,
checkpoint, validation metrics, or prediction masks have been produced; HU provenance
must be confirmed from the downloaded release rather than inferred from NIfTI metadata.

### Mindboggle-101

No Mindboggle-101 image, surface, label, archive, manifest, or subject ID was found locally. The official project describes three categories: individually labeled brains, unlabeled registration templates, and atlases derived from the labels. Its label documentation describes DKT cortical parcellation (31 labels per hemisphere) and FreeSurfer `wmparc`/`aseg` non-cortical labels. The official OSF node records CC BY 4.0; verify any per-file exception and preserve attribution when the data are obtained.

## Subject IDs and duplicate analysis

No actual subject-level ID inventory exists for these local assets:

- The OASIS-30 bundle is a template and associated maps, not a set of 30 named cases.
- The OASIS-TRT local NIfTI is one fused atlas map; it provides no local per-subject image/label pairs or subject IDs.
- INSTANCE filenames such as `001.nii.gz` in the documentation are examples of the described challenge layout, not files found here.
- Mindboggle-101 files are absent.

Therefore **no cross-dataset duplicate subjects were confirmed or ruled out**. Once subject-level cohorts are available, compare source-authorized participant/session identifiers or a documented crosswalk before splitting; filename similarity alone is not sufficient. Keep all sessions/repeated scans for a participant in one split. Confirm with OASIS whether any proposed cross-release pooling is allowed; its access materials warn against combining datasets.

## License and provenance notes

| Resource | Source evidence | Audit conclusion |
| --- | --- | --- |
| INSTANCE 2022 | [Official challenge home](https://instance.grand-challenge.org/) announces public access (2026-09-11); [2022 challenge agreement](https://github.com/PerceptionComputingLab/INSTANCE2022/blob/main/Agreements/instance2022_agreements.pdf) includes participant-use and no-transfer/redistribution terms. | No general SPDX/open-data license was verified for the current public download. Check the current dataset download terms before use or redistribution. |
| OASIS-30 Atropos template | [Mindboggle data page](https://mindboggle.info/data.html) links the [OSF template archive](https://osf.io/rh9km/). The OSF `data` node records Apache License 2.0; the upstream ZIP metadata reports SHA-256 `d9ccbfd6a8958db0fb8993e07b9022fa44decea883b94ca256c3117b9e118940`. | OSF metadata identifies Apache-2.0 for this Mindboggle data node. The extracted local directory has no license file; retain upstream attribution and verify any underlying-source restrictions before reuse/redistribution. |
| OASIS-TRT-20 atlas | [Mindboggle data page](https://mindboggle.info/data.html) links the [OSF atlas](https://osf.io/d2cmy/); its file metadata identifies the expected compressed NIfTI and checksum above. The same OSF data node records Apache-2.0. | The local uncompressed atlas volume is readable and shares the OASIS-30 template grid. Preserve it unchanged; record/verify provenance against the cited OSF source before reuse. |
| Mindboggle-101 | [Mindboggle data page](https://mindboggle.info/data.html) links the [OSF project](https://osf.io/nhtur/); OSF license metadata is CC BY 4.0. | Attribute the source and check for per-file exceptions before use. No local copy was found. |
| OASIS source datasets | [Official OASIS access terms](https://sites.wustl.edu/oasisbrains/home/access/) restrict use to approved non-commercial academic research, prohibit re-identification and redistribution, require safeguards/acknowledgment, and state retention/destruction conditions. The access form also warns not to combine datasets. | These terms apply to controlled OASIS releases. Confirm whether they apply to any derivative atlas being used and obtain written clarification before combining OASIS releases. Do not infer permission from a dataset name. |

## Requirements before dataset use or training

1. Obtain the missing subject-level cohorts from their authoritative sources, plus applicable access approvals, agreements, and per-release license records. Preserve existing assets unchanged; if verifying the OASIS-TRT source, retain the original compressed download and check its published hash before extracting it separately.
2. Obtain a subject/session manifest and the exact label dictionaries. For the OASIS template, identify the class meanings for the 4- and 6-label maps and all six priors. For OASIS-TRT, obtain the full DKT31/CMA numeric legend and verify the atlas file against its published checksum.
3. Distinguish individual training examples from templates, registration masks, soft priors, and derived atlas predictions. Do not use the latter as expert ground truth without explicitly defining a pseudo-label experiment.
4. For every subject, validate readable 3D images and labels, modality, shape/affine alignment, spatial units, voxel spacing, orientation, finite intensities, and allowed label IDs. Preserve originals and record any conversions/resampling; use nearest-neighbor interpolation for discrete labels.
5. Build a stable pseudonymous subject/session crosswalk, detect repeated subjects across sources where permitted, and split by subject to prevent leakage. Do not combine OASIS releases until permission is confirmed.
6. Keep INSTANCE separate: it is NCCT hemorrhage segmentation with anisotropic spacing, not MRI anatomy or BraTS tumour data.

**No subject-level manifest, train/validation/test split, or training run was created.**

## Anatomy preprocessing implementation status

The repository now includes `prepare_anatomical_pairs.py` for validated Mindboggle-101 T1/label pairs and already-registered OASIS-TRT-20 pseudo-label pairs. It requires matching patient-space geometry and millimeter units, applies the existing anatomy preprocessing with nearest-neighbor label interpolation, audits supported/excluded/unknown label IDs, and writes subject-disjoint combined and per-split manifests. OASIS-TRT use has additional license, cross-dataset terms, source-hash, and registration-provenance gates; those manifest attestations do not independently establish legal permission or verify the history of a transformed label volume.

Only synthetic volumes have been used to exercise this implementation. The local data inventory still lacks Mindboggle-101 subject pairs, so no real cohort manifest, registration, adaptation, or training run has been created. The source datasets and previously audited template/atlas files remain unchanged.

## Sources

- [INSTANCE 2022 official challenge](https://instance.grand-challenge.org/) and [challenge agreement PDF](https://github.com/PerceptionComputingLab/INSTANCE2022/blob/main/Agreements/instance2022_agreements.pdf)
- [OASIS access terms](https://sites.wustl.edu/oasisbrains/home/access/)
- [Mindboggle data catalog](https://mindboggle.info/data.html) and [label definitions](https://mindboggle.readthedocs.io/en/latest/labels.html)
- OSF metadata: [OASIS-30 template archive](https://api.osf.io/v2/files/rh9km/), [OASIS-TRT atlas](https://api.osf.io/v2/files/d2cmy/), and [Mindboggle-101 project](https://api.osf.io/v2/nodes/nhtur/)
