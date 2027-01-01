# NeuroTwin-3D Implementation Plan

For the latest execution of the remaining acceptance steps, see [Acceptance results](ACCEPTANCE_RESULTS.md).

## Review scope

This plan compares the supplied issue report against the current application files and working tree. It covers the 2D HDF5 workflow, 3D NIfTI workflows, model loading, data preparation and training, the React frontend, DICOM conversion utility, SQLite/PostgreSQL storage, Docker, Nginx, and the optional Vercel proxy.

No issue report item is treated as fixed unless the current files demonstrate the fix.

## Confirmed issues requiring implementation

### 1. Docker 3D model checkpoints are not packaged or mounted

**Affected files**

- `docker-compose.yml`
- `Dockerfile`
- `.env.example`
- `README.md`
- `IMAGING_WORKFLOW.md`
- `segmentation_service.py`
- `app.py`

**Finding**

The Compose configuration sets `MODEL_3D_PATH` and `MODEL_ANATOMY_PATH` to paths under `/var/lib/neurotwin/models`, but Docker does not copy or mount a model directory. The image only copies `best_unet_brats.pt`. The standard Docker stack therefore may start with all 3D model availability checks reporting unavailable.

**Fix**

- Decide whether trained 3D checkpoint artifacts are distribution assets or operator-supplied private assets.
- Add a documented host/container model mount and bind it to the paths used by `segmentation_service.py`.
- Add startup validation that distinguishes the 2D checkpoint from the 3D tumour and anatomy checkpoints.
- Mount only the minimum required model directory and keep it read-only.
- Document the exact checkpoint format and supported configuration names.

**Acceptance tests**

1. Start Docker Compose with explicit valid 3D tumour and anatomy checkpoints.
2. `GET /api/v1/models/status` reports both models available.
3. Start with missing tumour and anatomy checkpoints separately.
4. Each missing model produces a clear service-unavailable result without preventing the other configured workflow from starting.
5. Confirm the 2D `/predict` path does not load or confuse a 3D checkpoint.

### 2. The legacy 2D checkpoint loader is not restricted to safe tensor loading

**Affected files**

- `app.py`
- `Dockerfile`
- `.env.example`
- `README.md`

**Finding**

The 3D BraTS and anatomical loaders already use `torch.load(..., weights_only=True)`. The legacy 2D loader in `app.py` does not. A remote `MODEL_URL` download is also unverified and can replace the 2D checkpoint without a checksum or signature.

**Fix**

- Change the 2D loader to `torch.load(..., weights_only=True)`.
- Validate that legacy checkpoints containing `model_state_dict` load correctly.
- If `MODEL_URL` remains supported, require an operator-provided SHA-256 digest or signed release, or remove remote download support.
- Download to a temporary file, verify integrity before replacing the checkpoint, and fail startup clearly on mismatch.

**Acceptance tests**

1. A valid 2D checkpoint starts the API.
2. A tampered or incompatible checkpoint fails startup or inference safely.
3. If a remote checkpoint is supported, a wrong checksum stops installation and leaves the previous checkpoint intact.
4. If remote download is removed, missing local `MODEL_PATH` fails with an actionable startup error.

### 3. Vercel proxy authentication is shared rather than operator-scoped

**Affected files**

- `frontend/apiProxy.ts`
- `frontend/api/*.ts`
- `frontend/src/api/client.ts`
- `README.md`
- `frontend/vercel.json`

**Finding**

The Vercel functions replace the request API-key header with `BACKEND_API_KEY`, so browser users are grouped under one server-wide key. This is not per-user authentication and shares 2D analysis history.

**Fix**

- Prefer documenting and deploying the protected Docker/Nginx frontend for application use.
- If Vercel deployment remains supported, add an explicit end-user authentication and authorization design before forwarding requests.
- Do not present `BACKEND_API_KEY` as operator authentication.
- Return an unsupported deployment message for volumetric routes until their authentication and proxy behavior are designed.
- Align the proxy timeout with the backend upload/inference timeout or intentionally document a shorter limitation.

**Acceptance tests**

1. Two Vercel operators with distinct identities receive only their own analysis history.
2. An unauthenticated Vercel request cannot call prediction or history endpoints.
3. Replacing or removing `BACKEND_API_KEY` does not silently expose shared history.
4. Volumetric routes are either excluded and explicitly unsupported or fully authenticated.

### 4. Volumetric background jobs are process-local and not durable

**Affected files**

- `volumetric_router.py`
- `app.py`
- `docker-compose.yml`
- `models.py`
- `README.md`

**Finding**

Uploads and processing use FastAPI `BackgroundTasks` and a local storage volume. Restarting the API can leave jobs in `queued` or `processing`. Multiple workers or replicas do not share job state or artifacts reliably.

**Fix**

- Keep the current single-instance mode clearly documented unless a durable job backend is added.
- Before production scaling, introduce a persistent queue or worker and shared private artifact storage.
- Add database or worker lease fields for stale-job recovery.
- Requeue or mark jobs failed after bounded startup recovery.
- Add deletion and retention cleanup for failed, cancelled, and expired analyses.
- Make repeated run requests atomic by state transition rather than status check plus separate commit.

**Acceptance tests**

1. Restart during processing: stale work is marked failed or deterministically requeued.
2. A completed analysis remains downloadable after an API restart.
3. A second run request for the same analysis returns `409` or is otherwise rejected atomically.
4. Failed and expired analyses remove staged files and private artifacts.
5. Two API replicas do not independently process or overwrite the same analysis.

### 5. Legacy 2D physical volume units are not reliable scan geometry

**Affected files**

- `app.py`
- `tumor_segmentation_3d.py`
- `frontend/src/pages/ReportPage.tsx`
- `frontend/src/pages/DashboardPage.tsx`

**Finding**

The 2D HDF5 pipeline uses `VOXEL_MM3 = 1.0` because HDF5 slices do not supply guaranteed affine or voxel spacing. This can produce plausible-looking volumes that are not derived from patient geometry.

**Fix**

- Preserve the existing HDF5 response only if clearly labelled as non-physical voxel-based estimates.
- Prefer removing the `cm3`/physical-volume language for 2D uploads unless affine and spacing are supplied and validated.
- For 3D NIfTI, continue using source affine and physical voxel spacing.
- Update frontend labels and reports where HDF5 volume values are displayed.

**Acceptance tests**

1. HDF5 results clearly distinguish voxel/pixel estimates from physical volume measurements.
2. The same HDF5 scan does not produce misleading 3D-NIfTI-style physical units.
3. NIfTI results retain affine-derived volume calculations.
4. UI reports contain no clinical-interpretation language that exceeds the implementation evidence.

### 6. DICOM conversion utility is optional and untested

**Affected files**

- `dicom_to_nifti.py`
- `IMAGING_WORKFLOW.md`
- `requirements.txt`
- `tests/`

**Finding**

The utility converts CT or MR DICOM series to NIfTI but is not in the Python requirements and has no test coverage. It does not register acquisitions or establish model compatibility.

**Fix**

- Do not claim DICOM conversion provides tumour inference or CT/X-ray capabilities.
- Add SimpleITK as an explicit optional extra or installation profile.
- Add tests for missing series, multiple series, output existence, unsupported modality, private-tag handling, and 2D/invalid series.
- Document that conversion does not de-identify or register acquisitions.

**Acceptance tests**

1. Multiple series require an unambiguous `--series-id`.
2. Existing output files are not overwritten.
3. 2D series and unsupported modalities are rejected.
4. Private DICOM tags are not copied into the generated NIfTI.
5. Generated NIfTI affine and shape match the selected SimpleITK series.

### 7. Storage cleanup and retention are incomplete

**Affected files**

- `volumetric_router.py`
- `medical_io.py`
- `docker-compose.yml`
- `README.md`

**Finding**

Input cleanup depends on successful analysis or explicit deletion. Failed analyses may retain private NIfTI files and generated artifacts, and no orphan sweeper or retention policy exists.

**Fix**

- Add an explicit retention configuration and cleanup worker.
- Clean staged inputs after terminal failures according to policy.
- Add startup reconciliation for orphaned storage directories.
- Define whether failed-job artifacts are retained for diagnosis or deleted.

**Acceptance tests**

1. Successful and failed jobs obey `CLEANUP_INPUTS_AFTER_ANALYSIS`.
2. Deleting an analysis removes its database row and private storage directory.
3. Orphaned storage without a database row is cleaned by the reconciliation process.
4. Retention settings are documented and do not silently retain patient data indefinitely.

### 8. CI and reproducible release validation are missing

**Affected files**

- Repository root
- `Dockerfile`
- `frontend/Dockerfile`
- `requirements.txt`
- `frontend/package-lock.json`
- `tests/`

**Finding**

No tracked GitHub Actions workflow is present. The project has tests and build scripts, but commits are not configured to run them as a gate.

**Fix**

- Add separate Python and frontend CI jobs.
- Run migrations against temporary PostgreSQL and SQLite databases.
- Pin or lock all service dependency versions used by builds.
- Add Docker builds and smoke tests for the 2D API and frontend.

**Acceptance tests**

1. Pull requests run Python tests, frontend typecheck/build/lint, and both Docker builds.
2. Alembic upgrade and downgrade are tested on PostgreSQL.
3. SQLite migration compatibility is tested on a temporary database.
4. A failing test or Docker build blocks the merge.

### 9. Frontend bundle size and lint warnings remain

**Affected files**

- `frontend/src/`
- `frontend/package.json`
- `frontend/vite.config.ts`
- Components importing Three.js, React Three Fiber, and Recharts

**Finding**

The production build passes but emits a large-chunk warning. Oxlint also reports React `set-state-in-effect` warnings in several components.

**Fix**

- Split Three.js/Recharts-heavy routes through route or component-level lazy loading.
- Establish a bundle-size budget in CI.
- Refactor effect state updates to derived state or explicit synchronization patterns.
- Keep no-code-change rules or disable warnings only when the behavior is intentional and documented.

**Acceptance tests**

1. Initial route load stays below an agreed bundle budget.
2. Individual report and 3D routes load only their required visualization dependencies.
3. Oxlint has no unresolved warnings or has a documented baseline.
4. Route navigation and 3D interactions remain unchanged in automated browser smoke tests.

## Dependencies between fixes

1. **Checkpoint packaging and integrity** should be completed before final Docker or production deployment validation.
2. **SQLite migration compatibility** can be completed independently and should remain covered while Docker changes are made.
3. **Authentication/proxy design** must precede Vercel production enablement.
4. **Durable job and storage design** depends on database schema decisions and private shared-storage availability.
5. **Retention cleanup** depends on durable job states and terminal-state definitions.
6. **2D volume wording** can proceed independently but should be finished before report/UI release wording.
7. **DICOM utility tests** depend on adding SimpleITK to an optional dependency profile.
8. **CI** should be added after the migration and Docker fixes so it can validate real supported configurations.
9. **Bundle optimization** is independent of backend correctness but should follow route/auth stabilization.

## Recommended implementation order

1. Fix legacy checkpoint loading and integrity verification.
2. Package or mount 3D tumour/anatomy checkpoints for Docker.
3. Finish and test SQLite/PostgreSQL migration compatibility.
4. Add explicit retention and stale-job handling.
5. Decide whether Vercel is a shared demo proxy or a real authenticated deployment.
6. Separate 2D voxel estimates from physical 3D NIfTI volume terminology.
7. Add DICOM utility tests and optional dependencies.
8. Add CI, Docker smoke tests, and migration tests.
9. Reduce the frontend bundle and eliminate lint warnings.

## Issues already resolved

### 10. Volumetric execution has database-backed claims and worker leases

**Evidence**

- `volumetric_router.py` defines `VolumetricJobExecutor` and claims jobs through conditional database updates.
- FastAPI `BackgroundTasks` is no longer used for volumetric execution.
- A migration adds `worker_id` and `lease_expires_at`.
- Stale processing jobs are requeued after a worker restart.
- Tests cover concurrent claims, stale-job recovery, and worker failures.

### 11. Volumetric storage lifecycle management is configurable

**Evidence**

- `analysis_lifecycle.py` separates abandoned uploads, failed jobs, completed results, temporary artifacts, and disk capacity.
- `cleanup_volumetric_storage.py` provides an explicit dry-run and delete CLI.
- `volumetric_router.py` rejects uploads before staging when free-space or managed-storage limits are exceeded.
- Lifecycle tests use temporary directories and SQLite records.

**Defaults**

- abandoned uploads: 24 hours
- failed jobs: 72 hours
- completed results: 720 hours
- temporary artifacts: 24 hours
- cleanup interval: 3600 seconds
- minimum free bytes: 1 GiB
- managed storage limit: unlimited

### 12. Legacy 2D HDF5 measurements are pixel-based

**Evidence**

- `app.py` no longer uses `VOXEL_MM3 = 1.0`.
- Legacy 2D summaries expose pixel counts and mark physical measurements unavailable.
- 3D NIfTI prediction sets explicit physical-measurement metadata.
- The analysis migration adds `measurement_type` and `physical_measurements_available`.
- Frontend 2D dashboard, report, history, and result components distinguish pixels from cm³.

### 13. DICOM conversion utility is implemented and tested

**Evidence**

- `dicom_to_nifti.py` requires CT or MR modality metadata.
- It handles multiple series selection and reports missing or unsupported modalities.
- It rejects inconsistent dimensions, spacing, orientation, and slice spacing.
- It preserves SimpleITK output geometry and explicitly says registration is separate.
- `requirements-dicom.txt` declares the optional SimpleITK dependency.
- `tests/test_dicom_to_nifti.py` covers modality and geometry failures.

**Explicit limitation**

CT DICOM conversion does not enable MRI-trained tumour or anatomical inference.

### 14. MRI modality contracts are enforced

**Evidence**

- T1, T1ce, T2, and FLAIR use fixed `MODALITIES` ordering.
- Prepared 4D BraTS stacks reject channel order other than `T1, T1ce, T2, FLAIR`.
- Individual modalities require millimeter units and co-registration.
- 3D checkpoints must declare the required modality list.
- Missing modalities are rejected unless `missing_modality_training_enabled=true`.
- Training stores modality dropout, label/dataset provenance, and preprocessing metadata.

**Verification**

- Existing BraTS training/inference preprocessing parity tests pass.
- Existing anatomical training/inference preprocessing parity tests pass.
- Added strict missing-modality and prepared-channel-order tests pass.

### 15. Local frontend/backend integration is testable

**Evidence**

- Vite routes `/health`, `/predict`, `/predict-3d`, `/analyses`, and `/api/v1` to `VITE_DEV_PROXY_TARGET`.
- `/health` distinguishes database and 3D checkpoint availability in the response.
- The frontend separates unreachable backend, database-not-ready, and missing-model states.
- Job-status polling continues for queued/processing jobs and stops at terminal states.
- `frontend/tests/localProxyIntegration.test.ts` starts temporary health and Vite processes and verifies `/health` through the proxy.

### 16. Python dependencies are pinned and profile-separated

**Evidence**

- `requirements.txt` pins backend packages and CPU PyTorch for Python 3.11.
- `requirements-anatomical.txt` and `requirements-brats3d.txt` pin separate training profiles.
- `requirements-dicom.txt` keeps SimpleITK optional.
- `requirements-test.txt` adds the pinned pytest runner.
- `.python-version` selects Python 3.11.
- `Dockerfile` installs the pinned backend requirements directly.
- `verify_clean_environment.py` creates a disposable venv and validates imports.

**Environment limitation**

The clean Python 3.11 package-install verification was not available when this acceptance pass began, but a workspace Python 3.11 virtual environment was subsequently used successfully for live backend startup and migration verification.

### 17. Previous acceptance snapshot

This earlier test count is superseded by the dated **Latest verification** section at the end of this plan. In particular, synthetic mesh utility tests do not verify real MRI inference or browser visualization with trained checkpoints.

### 1. Docker 3D model directory is mounted read-only

**Evidence**

- `docker-compose.yml` mounts `MODEL_HOST_DIR` at `/var/lib/neurotwin/models:ro`.
- Container paths for tumour and anatomical checkpoints are derived from `MODEL_3D_FILENAME` and `MODEL_ANATOMY_FILENAME`.
- `Dockerfile` creates the container model target directory but does not copy or substitute a 3D checkpoint.
- `segmentation_service.py` reports the configured path and missing-checkpoint reason.
- `app.py` logs ready or unavailable 3D models during startup.

**Verification**

- Added `tests/test_docker_model_mounts.py`; the targeted Docker configuration tests pass.
- Docker Engine is unavailable in the current test environment, so `docker compose config` could not be executed locally.

### 1. SQLite JSON columns and JSONB variants

**Evidence**

- `database.py` creates an engine for SQLite and PostgreSQL.
- `models.py` uses `JSON().with_variant(JSONB(), "postgresql")`.
- The Alembic migrations now use `sa.JSON().with_variant(postgresql.JSONB(), "postgresql")`.

**Verification**

- Alembic upgrade completed successfully from a fresh temporary SQLite database through both migration revisions.

**Follow-up**

SQLite support remains a development/testing feature unless its storage, migration, concurrency, and backup behavior are specifically accepted.

### 2. Local Vite proxy configuration

**Evidence**

- `frontend/vite.config.ts` loads `VITE_DEV_PROXY_TARGET` through Vite's environment loader.
- `frontend/.env.example` leaves `VITE_API_URL` empty for same-origin development proxy use.
- `LOCAL_DEVELOPMENT.md` documents the proxy workflow.

**Note**

This resolves local development routing confusion; it does not resolve Vercel shared-key authentication.

### 3. Health polling timeout no longer implies an hour-long timeout

**Evidence**

- `frontend/src/api/client.ts` gives `/health` an 8-second timeout.
- Timeout error text now reports the configured timeout rather than always saying 60 minutes.

### 4. 3D checkpoint loading uses restricted tensors

**Evidence**

- `tumor_segmentation_3d.py` loads 3D BraTS checkpoints with `weights_only=True`.
- `infer_anatomical.py` loads anatomical checkpoints with `weights_only=True`.
- Both validate required configuration and architecture fields before inference.

**Remaining exception**

The 2D checkpoint loader in `app.py` is still unrestricted.

### 5. 3D NIfTI validation and owner scoping are implemented

**Evidence**

- `medical_io.py` validates extension, decompression limits, 3D geometry, affine, units, and co-registration.
- `volumetric_router.py` scopes 3D job reads, downloads, results, and deletion by API key.
- Tests cover owner isolation and private artifact access.

### 6. Subject-level dataset splitting and provenance metadata are implemented

**Evidence**

- `prepare_datasets.py` keeps sessions for the same `subject_key` together.
- It writes deterministic train/validation/test assignments.
- It records label kind, label provenance, normalization, and geometry metadata.

**Limitation**

The pipeline cannot detect the same person if the manifest reuses an incorrect or inconsistent `subject_key`.

### 7. DICOM conversion limits are explicitly documented

**Evidence**

- `dicom_to_nifti.py` converts only local DICOM series to NIfTI.
- `IMAGING_WORKFLOW.md` states that CT/X-ray models and 2D X-ray patient volumes are not implemented.
- The workflow does not describe conversion itself as segmentation capability.

**Remaining exception**

The utility lacks tests and is absent from the normal dependency declarations.

### 8. NIfTI and private storage security are substantially implemented

**Evidence**

- Streamed file size limits are present.
- Gzip decompression size limits are present.
- Storage directories and staged files use private permissions where supported.
- Artifact paths are sanitized and resolved beneath the analysis directory.
- Tests cover spoofed files, decompression bombs, zero volumes, geometry, and orphan cleanup after upload database failure.

### 9. Scientific scope and disclaimer language are present

**Evidence**

- The README and workflow docs distinguish research output from diagnosis.
- The backend exposes clinical disclaimers with volumetric and anatomical results.
- The frontend shows research-only and not-diagnosis language.

**Limitation**

Disclaimer text is not evidence of external validation or clinical safety.

## Acceptance test matrix

| Area | Minimum acceptance test |
| --- | --- |
| 2D prediction | Existing HDF5 tests pass; safe checkpoint loading and remote-download policy are verified |
| 3D tumour | 3D checkpoint can be configured through Docker and a NIfTI upload completes |
| 3D anatomy | T1-only anatomy run succeeds when its compatible checkpoint is configured |
| Both | Tumour plus anatomy run produces owner-scoped results and private artifacts |
| Storage | PostgreSQL and SQLite migrations apply to clean databases |
| Authorization | One API key cannot read or delete another API key's analysis or artifact |
| Upload safety | Oversized, spoofed, singular-affine, 2D, 4D, non-finite, and mismatched NIfTI files are rejected |
| Job lifecycle | Upload, queue, processing, completion, failure, retry, and deletion states are verified |
| Restart behavior | Stale jobs and files have deterministic recovery behavior |
| Docker | API and frontend build; health, migration, 2D prediction, and configured 3D status smoke tests pass |
| Vercel | Shared-key behavior is either removed or explicitly limited to a documented demo mode |
| DICOM | Optional converter tests pass and no CT/X-ray segmentation claim is made |
| CI | Python tests, frontend build/lint, migration tests, and Docker builds run automatically |

## Latest verification — 2027-01-01

### Passed

- Full backend suite: **84 passed, 4 skipped**, with one Starlette/AnyIO deprecation warning.
- Disposable SQLite migration round-trip: upgrade to `20261224_0004` (head), downgrade to base, and upgrade to head again all passed.
- `npm ci --no-audit --no-fund` installed the locked frontend dependencies (173 packages) through the direct npm CLI.
- Frontend `npm test`: **11 passed, 0 failed**. This includes synthetic NIfTI/scene utility cases and the Vite proxy test against a synthetic health server.
- Local proxy integration test run separately: passed.
- TypeScript `tsc -b`: passed.
- Oxlint: exited successfully; eight `react(set-state-in-effect)` warnings remain.
- Production build: passed. Vite reports the main JavaScript chunk at 1,879.66 kB minified (526.83 kB gzip), above its 500 kB warning threshold.

### Failed

- No final test or build check remains failing.
- The initial PowerShell `npm ci` invocation failed because the available global npm shim resolved an invalid nested npm path; invoking the installed `npm-cli.js` directly succeeded.
- The first frontend test run timed out while the same proxy integration test was launched concurrently in a separate process. A serialized rerun passed all 11 tests.

### Untested

- Two DICOM-converter tests were skipped because optional SimpleITK is not installed.
- PostgreSQL migration and workflow tests were skipped because no disposable PostgreSQL URL/service was configured. SQLite passing does not establish PostgreSQL behavior for this run.
- Docker Compose startup and container-mounted model behavior were not run.
- Real MRI inference and patient-specific 3D visualization remain **unverified**. The workspace checkpoint search found only the legacy `best_unet_brats.pt`; no compatible trained 3D tumour/anatomical checkpoint or authorized de-identified MRI volume was available. Synthetic mesh-generation and scene-utility tests are not substitutes for this acceptance.
- Clinical validation is not performed or claimed.

### External prerequisites

- PostgreSQL service and a disposable test database URL for the skipped PostgreSQL checks.
- SimpleITK installed from `requirements-dicom.txt` for the skipped DICOM tests.
- Docker Engine/Compose for container acceptance.
- For real MRI acceptance: compatible trained 3D checkpoint(s), matching checkpoint configuration/preprocessing, and authorized de-identified MRI input(s). Real viewer acceptance additionally needs a browser/WebGL-capable runtime.

No clinical validation, CT/X-ray inference support, or real-checkpoint MRI result is claimed.

### Docker Compose verification attempt — 2027-01-01

**Result: runtime verification blocked; not a Compose pass or application failure.**

- `docker` and `docker-compose` are not available in this environment, so Compose config/build/startup, in-container migrations, frontend-to-backend connectivity, and container model availability could not be exercised.
- Static checkpoint-mount configuration tests passed: `tests/test_docker_model_mounts.py` — **4 passed**. This does not establish that Docker can build or run the stack.
- No `models` directory or compatible 3D checkpoint is present. The checkpoint search found only the legacy 2D `best_unet_brats.pt`; it cannot satisfy either 3D model path.
- An existing `.env` file was detected but not inspected or changed. The Compose stack also requires an operator-configured database URL reachable from inside the containers.

To complete this acceptance, provide Docker Desktop/Compose, a reachable disposable or deployment database, and externally supplied compatible checkpoint(s) in the configured model mount. Follow the isolated startup and health/model checks in `LOCAL_DEVELOPMENT.md`; only claim model availability after the API reports a compatible checkpoint, and only claim MRI inference/3D visualization after a real authorized volume completes and its generated scene is opened in a browser. Clinical validation remains unclaimed.
