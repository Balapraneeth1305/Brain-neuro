# Acceptance results

## Passed

- Python 3.11 imaging, migration, job lifecycle, dataset and mesh test selection: **59 passed, 2 skipped**.
- Installed the optional SimpleITK dependency. DICOM tests: **9 passed**, including new synthetic MR and CT series round trips checking voxel values, spacing, origin and direction.
- Frontend tests: **11 passed**. TypeScript compilation and the Vite production build passed.
- Route-level lazy loading now separates the 3D viewer from the main application entry. The main JavaScript chunk is approximately 343 kB minified, compared with the previous report's 1,880 kB. The landing illustration still loads the 3D dependency asynchronously.

## Remaining warnings

- The 3D dependency chunk is approximately 932 kB and still triggers Vite's size warning.
- Oxlint passes with five React effect warnings in the workstation and 3D viewer, reduced from eight. The remaining warnings need further state-lifecycle work.
- The first Python test run encountered Windows temporary-path length errors. A rerun with a short workspace temporary path passed the selected tests.
- SimpleITK emits SWIG deprecation warnings and the installed Starlette test client emits a deprecation warning.

## Not verified

- PostgreSQL migrations and workflow tests were skipped because no disposable PostgreSQL URL was configured.
- Real MRI inference and browser rendering of patient-specific generated meshes remain unverified. No compatible trained 3D checkpoint or authorized MRI volume was available in the workspace.
- CT and X-ray inference remain separate research work. Successful DICOM conversion does not establish inference support.
- Clinical validation has not been performed.

## Integration update — prompts 6–8

- Added a separate CT haemorrhage upload, preprocessing, inference, result and
  GLB scene path. The UI requires confirmation of HU intensities. MRI tasks
  continue to use their existing model contracts.
- Configured the local MRI tumour research checkpoint in `.env` and restarted
  the local application. The local SQLite database was backed up and migrated
  to revision `20261225_0005`.
- A real held-out MRI upload through the API completed and returned three GLB
  meshes. A mesh download was verified. See
  `.runtime/kaggle-msd-training/api_acceptance.json`.
- CT upload through results and GLB download passed with a **synthetic model
  prediction**. Real CT inference and anatomy inference remain unverified
  because compatible trained checkpoints were absent.
- Backend tests passed: **113 passed, 2 skipped**. Frontend tests passed:
  **11 passed**. TypeScript and the Vite production build passed.
- The running upload page showed the backend online and the CT upload controls.
  Browser rendering of a real GLB scene has not been visually verified.
- PostgreSQL tests were skipped. Vite still warns about the large 3D chunk.
  All models and outputs remain research-only.

See `INTEGRATION_WORKFLOW.md` for startup and checkpoint configuration.

## Brain surface update

- Real held-out MSD MRI API acceptance returned four meshes, including the estimated brain surface. Mesh download succeeded. See `.runtime/kaggle-msd-training/api_brain_surface_acceptance.json`.
- The public research example at `/twin/example` rendered the brain envelope and predicted regions in the browser.
- Backend tests passed with 114 passed and 2 skipped. Frontend tests passed with 11 passed. TypeScript and production build passed. Vite still reports the large 3D chunk warning.
- The brain envelope is an approximate atlas alignment. Clinical accuracy, raw MRI performance, histological tumour typing and CT tumour detection remain unvalidated or unsupported. Real CT and anatomy checkpoints are still missing.
