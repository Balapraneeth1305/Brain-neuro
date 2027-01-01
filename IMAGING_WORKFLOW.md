# Brain imaging workflow

## MRI to 3D

1. Start the backend and frontend using the local setup in README.md.
2. Supply a compatible trained 3D BraTS checkpoint using `MODEL_3D_PATH`. The included `best_unet_brats.pt` is the separate 2D model and cannot be substituted for a 3D checkpoint. For anatomy, configure a compatible checkpoint with `MODEL_ANATOMY_PATH`.
   - Local process: place compatible `.pt` checkpoints at the paths configured by `MODEL_3D_PATH` and `MODEL_ANATOMY_PATH`.
   - Docker Compose: place them under `MODEL_HOST_DIR` (default `./models`) and set `MODEL_3D_FILENAME` / `MODEL_ANATOMY_FILENAME` to their filenames. Compose mounts that directory at `/var/lib/neurotwin/models:ro`; container paths are derived inside Compose and must not be confused with host paths.
3. Open **3D Twin** and select co-registered T1, T1ce, T2 and FLAIR NIfTI volumes from the same case. Use `.nii` or `.nii.gz`. Select tumour, anatomy, or both. Anatomy requires T1.
4. Upload and run analysis. When processing completes, inspect the reconstructed surfaces and the slice views. The viewer can rotate the scene and toggle structures.

Use all four modalities for the BraTS tumour model unless its training explicitly supported missing modalities. Missing inputs may otherwise be zero-filled and results can be unreliable.

When a 3D BraTS checkpoint does not declare `missing_modality_training_enabled=true`, the API and CLI reject incomplete T1/T1ce/T2/FLAIR inputs before inference. Upload all four co-registered volumes. Prepared 4D stacks must use channel order `T1, T1ce, T2, FLAIR`. The checkpoint must preserve the same target spacing, normalization, architecture, and region encoding used during training. Checkpoint provenance should identify the dataset/release, expert label provenance, split subject keys, training script, modality dropout setting, and seed.

## DICOM conversion

For a local CT or MR DICOM series, install the optional converter dependency and convert a series into a NIfTI volume.

```powershell
python -m pip install -r requirements-dicom.txt
python dicom_to_nifti.py C:\data\dicom-series C:\data\scan.nii.gz
```

If the directory contains multiple series, the converter lists their IDs. Select one with `--series-id ID`. The converter preserves the series geometry. Separate acquisitions may still require registration. Inspect the converted volume before use, especially for irregular slice spacing.

The converter requires DICOM modality metadata for CT or MR. Missing metadata and unsupported modality values are rejected. It validates in-plane spacing and orientation metadata when present, but metadata validation is not a substitute for visual inspection or image registration. The utility does not de-identify DICOM data, align multiple series, or convert CT into an MRI-trained model input. A CT-converted NIfTI is only suitable for workflows specifically trained and validated for CT.

## Current limits

The existing tumour model is trained for MRI. Converting CT to NIfTI does not make it suitable for MRI inference. CT anomaly detection requires a separately trained and evaluated CT model and a matching inference pipeline. A single X-ray is a 2D projection and cannot provide a patient-specific 3D volume on its own. Neither CT nor X-ray anomaly inference is currently implemented.

See the separate [CT and X-ray research roadmap](CT_XRAY_RESEARCH_ROADMAP.md) for candidate datasets, label requirements, model/evaluation plans, and safe integration boundaries.

All outputs are research estimates. They are unsuitable for clinical diagnosis or treatment decisions without independent validation and appropriate review. Use only authorized, de-identified data.

## Final acceptance status

Passed:

- Live Python 3.11 backend startup after SQLite migrations.
- Live Vite proxy delivery of `/health`.
- Missing tumour/anatomical checkpoints are reported with configured paths.
- MRI upload geometry, co-registration, and modality validation tests.
- Missing-checkpoint status and unavailable-model message tests.
- Synthetic source-space mask and GLB mesh reconstruction tests.
- Database-backed job recovery and lifecycle cleanup tests.
- Frontend TypeScript, production build, and NIfTI/scene utility tests.

Untested:

- Live inference with a compatible externally supplied 3D tumour or anatomical checkpoint.
- Live WebGL mesh rendering in a browser session.
- Live upload-to-3D interaction testing: mesh loading, RAS orientation, physical dimensions, structure visibility, rotation, zoom, camera reset, empty predictions, and WebGL/slice fallback.
- Docker Compose startup and mounted checkpoint behavior are untested because Docker is unavailable on this machine; exact commands for checking read-only mounts, backend/frontend health, model availability, and a volumetric job are in [LOCAL_DEVELOPMENT.md](./LOCAL_DEVELOPMENT.md).
- PostgreSQL migration execution with a live server.
- The workspace has no `brats_3d_unet.pt`, `anatomical_unet.pt`, or project-level authorized/de-identified 3D MRI volume.
- The only model artifact is the legacy 2D `best_unet_brats.pt` state dictionary, which has no 3D config and is explicitly rejected by both 3D loaders.

No real checkpoint was exercised, and no CT or X-ray detection model or clinical-validation evidence is claimed.

## Browser acceptance steps when 3D checkpoints become available

1. Start PostgreSQL or the documented SQLite development database with migrations applied.
2. Mount or configure `brats_3d_unet.pt` and/or `anatomical_unet.pt`; do not substitute `best_unet_brats.pt`.
3. Upload an authorized, de-identified T1/T1ce/T2/FLAIR set or T1 volume with matching geometry.
4. Confirm the viewer loads only meshes generated by the current analysis ID.
5. Confirm RAS-mm axis labels, source voxel spacing, and physical structure dimensions match the source mask and affine.
6. Verify anatomy/tumour category toggles, individual structure visibility, wireframe, opacity, and filtering.
7. Verify drag rotation, scroll zoom, pan, auto-rotate, and camera reset.
8. Verify an empty/no-detection prediction shows no invented mesh or 3D patient graphic and offers the NIfTI slice fallback.
9. Verify WebGL unavailable/context-loss states show an explanatory fallback and orthogonal mask slices when available.
