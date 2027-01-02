# CT and X-ray research roadmap

## Scope and current status

This is a research plan for adding **separate CT and X-ray model workflows**. It does not add inference support. The application currently has MRI-specific 2D and 3D paths; its 3D tumour preprocessing expects BraTS MRI channels and its anatomical model expects T1 MRI. The optional DICOM converter can read selected CT or MR series into NIfTI while preserving geometry, but conversion does not make a scan compatible with either MRI model. There is no X-ray model or validated CT/X-ray inference endpoint.

**Hard boundary:** never send CT or X-ray inputs to the MRI-trained `/predict`, `/predict-3d`, or MRI volumetric job paths. A modality mismatch must be rejected explicitly, not repaired by renaming files, rescaling intensities, or routing through MRI preprocessing.

NIfTI does not reliably identify the original acquisition modality. The existing API contracts use named MRI sequences and geometry checks; they are not a general CT detector. Do not upload a CT volume under an MRI sequence name and assume the application will recognize or reject the mislabeling.

## Define the research task first

“CT support” and “X-ray support” are not single prediction tasks. Before acquiring data, choose one body region, clinical/research target, label ontology, acquisition protocol, and output type.

- CT candidate tasks: 3D organ segmentation, lesion segmentation, or lesion detection. Decide whether the target is an organ, tumour, cyst, or a specific finding; do not conflate these labels.
- X-ray candidate tasks: 2D image-level classification, bounding-box localization, or pixel-level segmentation. Choose body site and view (for example, frontal chest radiography) explicitly. A chest X-ray model is not a general X-ray model.
- Establish intended research use, authorized data access, de-identification, labeling protocol, and test cohort before training. Preserve dataset and label provenance.

## Candidate datasets

The following are research starting points, not interchangeable sources of “medical labels.” Review the current terms, access requirements, challenge split rules, and citation instructions at each official source before downloading or redistributing data.

### CT

| Dataset/resource | Suitable supervision and scope | Caveats |
| --- | --- | --- |
| [Medical Segmentation Decathlon (MSD)](https://medicaldecathlon.com/) | Multiple independently defined 3D segmentation tasks. Its liver task uses portal-venous CT with liver and tumour targets; other CT tasks include organs such as spleen and pancreas. The site describes expert-verified labels and CC BY-SA 4.0 data terms. Choose and evaluate each task separately. | Challenge tasks have different cohorts, label definitions, and held-out splits. A segmentation label is not evidence for general CT anomaly detection. Cite the dataset/task papers and follow the share-alike terms. |
| [KiTS23](https://kits-challenge.org/kits23/) | Contrast-enhanced abdominal CT with kidney, renal tumour, and renal cyst segmentation labels; a focused 3D segmentation benchmark. | The challenge describes CC BY-NC-SA 4.0 data terms and multiple contrast phases. Respect non-commercial/share-alike conditions, phase differences, and the official train/test protocol. |
| [TotalSegmentator](https://github.com/wasserth/TotalSegmentator) | Candidate pretrained CT segmentation baseline and source of broad anatomical segmentation data; the project describes more than 100 structures and links separately downloadable CT data. | Treat its software/model license and the dataset/annotation terms as separate questions. Verify the exact release, task label map, permitted use, and whether labels are appropriate for the target task before training or evaluating against them. A pretrained segmenter is not independent ground truth. |

### Brain CT tumour task (investigated; no compatible dataset acquired)

A literature/catalogue survey for **labelled brain CT tumour** data found no dataset that is simultaneously (a) brain CT, (b) tumour (not haemorrhage) voxel labels, (c) 3D/NIfTI with patient-level splits, and (d) locally available under reviewed terms:

| Candidate | Why it does not currently qualify |
| --- | --- |
| [GTS.ai Brain CT Segmentation Dataset (1000 studies, NIfTI)](https://gts.ai/dataset-download/brain-ct-segmentation-dataset-1000-studies/) | Brain CT with lesion masks, but licence/terms and label ontology (tumour vs other lesions) have not been reviewed or downloaded; provenance of annotations unknown. |
| [SAROS (TCIA)](https://github.com/UMEssen/saros-dataset) | Heterogeneous sparse CT annotations from TCIA (includes head CT); not a dedicated brain-tumour cohort, download requires TCIA access and per-collection review. |
| UPenn-GBM / RHUH-GBM / MU-Glioma (TCIA) | Glioma tumour segmentations exist, but the released NIfTI segmentations are **MRI** (skull-stripped, atlas-registered), not CT. |
| BraTS (2021/2023/2025) | Multimodal **MRI** only; no CT tumour labels. |
| RSNA-IHD / INSTANCE 2022 / MISTIE III / CQ500 | Intracranial **haemorrhage** or unlabeled CT. Haemorrhage predictions are never tumour predictions and cannot supervise a tumour task. |
| MSD non-brain CT tasks (liver, pancreas, …) | Abdominal anatomy; not brain. |

**Exact requirements before any CT tumour model work starts:** an authorised, patient-disjoint cohort of brain CT volumes in HU with expert tumour voxel masks (label ontology defining tumour vs oedema vs necrosis vs haemorrhage), NIfTI/DICOM with verified geometry and rescale metadata, documented provenance/licence permitting research use, and a predeclared held-out test split. Only then would a *separate* CT tumour checkpoint/contract (distinct from the binary ICH model) be implemented and integrated; until then the application reports CT tumour detection as unsupported.

### X-ray (illustrative chest-radiograph datasets)

| Dataset | Available supervision | Caveats |
| --- | --- | --- |
| [MIMIC-CXR](https://physionet.org/content/mimic-cxr/2.1.0/) | DICOM chest radiographs paired with free-text reports; the dataset page describes 377,110 images from 227,835 studies. Useful for image/report research and carefully defined report-derived image-level labels. | Credentialed PhysioNet access and the applicable data-use agreement are required. Report-derived labels are not equivalent to pixel masks or independent expert adjudication; multiple images can belong to a study and patient. |
| [CheXpert](https://stanfordmlgroup.github.io/competitions/chexpert/) | Chest radiographs with image-level labels including uncertainty, plus radiologist-labeled reference evaluation sets. Appropriate for classification experiments under the dataset’s label rules. | The labels do not provide general pixel-level segmentation masks. Define how uncertain labels are represented; do not silently map uncertainty to negative. |
| [VinDr-CXR](https://physionet.org/content/vindr-cxr/1.0.0/) | The PhysioNet description reports 18,000 PA chest radiographs, 22 local findings with radiologist-drawn bounding boxes, and six global labels; training and test sets have different annotation consensus procedures. Useful for detection/localization and image-level experiments. | The local labels are boxes, not dense masks. Credentialed PhysioNet access and the current data-use terms apply. Preserve the official patient/study split and annotation-consensus information. |

The dataset examples above focus on chest radiography. For other X-ray body sites, find an authorized dataset with labels that match that anatomy and projection; do not reuse chest labels or imply coverage of arbitrary radiographs.

## Model and preprocessing plan

### CT track: 3D volumes

1. **Establish an independent CT input contract.** Accept a selected CT series or geometry-bearing volume only after validating series identity, dimensions, orientation, spacing, modality, and rescale behavior. For DICOM, preserve `ImagePositionPatient`, `ImageOrientationPatient`, pixel spacing, slice spacing, and rescale slope/intercept. Verify whether decoded values are HU; handle padding and contrast phase explicitly. Do not use the MRI zero-preserving z-score as a CT intensity policy.
2. **Build a dataset-specific preprocessing recipe.** Define HU handling/windowing, orientation, target spacing, crop/patch policy, and label interpolation. Store source geometry and inverse transforms; use continuous interpolation for intensities and nearest-neighbor for categorical masks. Do not silently register separate acquisitions or treat same-shaped arrays as aligned.
3. **Train a distinct model per defined task.** Establish a 3D nnU-Net-style baseline or a MONAI 3D U-Net/SegResNet with sliding-window inference. Match output classes and loss to available expert labels; use separate heads only if a justified multi-task dataset provides the corresponding labels. A CT model must have CT-specific training data, preprocessing metadata, and checkpoint identity.

### X-ray track: 2D projections

1. **Define the task from the annotation type.** Use a 2D multi-label classifier (for example, DenseNet/ResNet/ConvNeXt with a multi-label loss) for image-level findings; use an object detector for boxes; use a 2D U-Net/DeepLab-style model only when pixel masks exist. Weak report labels do not become segmentation masks.
2. **Define image and view handling.** Validate DICOM photometric interpretation, pixel representation, presentation transforms, laterality, body part, and view position. Normalize intensity consistently with the training protocol. If frontal and lateral images are combined, use an explicit paired-view model and validate the pairing; never treat the two projections as a reconstructed volume.
3. **Keep geometry honest.** Overlay predictions in the original image’s pixel coordinates. Report physical measurements only when valid calibration/spacing metadata and the required geometry are available. Do not turn a 2D box or mask into a 3D patient-specific mesh.

## Evaluation requirements

All splits must be patient-level; keep repeat studies, views, and derived images from one patient within the same split. Reserve a held-out test set before model selection, and add an external-site/protocol cohort before making generalization claims. Report dataset versions, label provenance, preprocessing, thresholds, and exclusions.

- **CT segmentation:** per-class Dice and IoU, surface Dice and/or HD95/ASSD in millimeters, lesion-wise sensitivity and false positives per scan where lesions are targets, and volume error when spacing/geometry support it. Report per-patient distributions and small-lesion performance, not only pooled means.
- **CT detection:** lesion sensitivity versus false positives per scan (FROC), with lesion matching rules and size strata specified.
- **X-ray classification:** per-finding AUROC and AUPRC, sensitivity/specificity at predeclared operating thresholds, calibration, and subgroup/site results. Include uncertainty-label policy and prevalence; AUROC alone is insufficient.
- **X-ray detection/localization:** average precision and FROC with a declared IoU/matching threshold and radiologist-box agreement policy.
- **X-ray segmentation:** Dice/IoU and boundary metrics only where pixel-level reference masks exist; assess inter-reader agreement when available.

Synthetic fixtures can validate parsing, geometry, routing, and API contracts, but cannot establish medical performance. No result is clinical validation.

## Application integration requirements

Implementation should be a separate workstream after a dataset/task contract and compatible checkpoint exist:

1. **Add explicit routes and contracts**, such as CT-series segmentation and X-ray classification/localization endpoints, or a modality/task-discriminated endpoint with strict allowlists. Keep `/predict`, `/predict-3d`, and current volumetric MRI jobs MRI-only. Reject mismatched modality, input dimensionality, label contract, or checkpoint with an actionable error.
2. **Use a model registry/checkpoint manifest** that identifies modality, body region, task, architecture, input channels/views, label map, preprocessing/version, geometry expectations, training dataset/provenance, evaluation evidence, and model version. Load only the checkpoint that matches the request; never fall back to the MRI checkpoint.
3. **Extend ingestion intentionally.** The current DICOM converter is a research conversion utility, not a task router. Add CT series selection and validation without assuming one directory equals one study. Add an X-ray single-image path that preserves DICOM display semantics and metadata needed for orientation and pixel-coordinate overlays. De-identify or reject identifying metadata according to policy.
4. **Persist modality-specific results.** Record modality, body region, view/series identifiers, preprocessing version, source geometry, checkpoint version, task status, and output artifacts. Keep the existing durable-job/recovery rules for long-running CT volumes. Avoid storing direct identifiers in logs or public metrics.
5. **Build modality-appropriate views.** CT masks can feed source-space slice views and 3D surfaces after affine/spacing validation. X-ray output should be a 2D overlay or localized finding list; label its coordinates as pixels unless calibrated physical coordinates are valid. Do not display an illustrative brain graphic as patient-specific X-ray reconstruction.
6. **Add tests before exposing routes.** Include synthetic CT and X-ray fixtures, DICOM/NIfTI geometry and intensity tests, mismatch rejection tests, checkpoint incompatibility tests, route/job lifecycle tests, and frontend empty/error/overlay tests. Integration tests must prove CT/X-ray requests never invoke MRI runners.

## Why a single X-ray cannot determine 3D anatomy

A radiograph is a projection: many points along the X-ray path contribute to the same detector pixels. Depth and overlapping structures are collapsed, and different 3D anatomies can produce similar 2D images. A single view therefore does not contain enough measured information to uniquely recover the patient’s 3D anatomy. A neural network could generate a **prior-driven estimate**, but that estimate is not a measured patient-specific reconstruction and can hallucinate hidden structures.

Calibrated multi-view/biplanar acquisitions, known acquisition geometry, or an independently acquired CT can add information, but do not by themselves guarantee a clinically accurate reconstruction. Any reconstruction research would need its own explicitly named task, paired ground-truth volumes, geometry-aware evaluation, uncertainty reporting, and independent validation. Until then, provide 2D X-ray outputs only.

## Suggested staged roadmap

1. Select one CT task and one X-ray task; document data access, annotation provenance, intended outputs, and regulatory/research boundaries.
2. Obtain authorized datasets and construct patient-level manifests with modality-specific labels. Audit image values, DICOM geometry, label quality, and split leakage.
3. Train and evaluate independent modality-specific baselines. Compare against external sites and expert references where available; do not tune on test sets.
4. Freeze checkpoint contracts, preprocessing, and evaluation reports; run compatibility and mismatch tests.
5. Only then add separate API/storage/frontend paths and repeat integration testing. Keep MRI paths unchanged and reject unsupported modalities.

No CT or X-ray model, dataset, checkpoint, inference route, or clinical capability is claimed to exist in the current application.

## Source references

- [Medical Segmentation Decathlon: data/tasks and CC BY-SA 4.0 terms](https://medicaldecathlon.com/)
- [KiTS23: task, data, labels, and CC BY-NC-SA 4.0 terms](https://kits-challenge.org/kits23/)
- [TotalSegmentator project and linked data](https://github.com/wasserth/TotalSegmentator)
- [MIMIC-CXR on PhysioNet](https://physionet.org/content/mimic-cxr/2.1.0/)
- [CheXpert dataset and challenge](https://stanfordmlgroup.github.io/competitions/chexpert/)
- [VinDr-CXR on PhysioNet](https://physionet.org/content/vindr-cxr/1.0.0/)
