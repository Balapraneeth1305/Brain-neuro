# NeuroTwin-3D

For the configured local development setup, see [Local development](LOCAL_DEVELOPMENT.md).

For the MRI upload-to-3D workflow, DICOM conversion, and current CT/X-ray limitations, see [Brain imaging workflow](IMAGING_WORKFLOW.md).

For a separate research plan for CT and X-ray datasets, models, evaluation, and integration, see [CT/X-ray research roadmap](CT_XRAY_RESEARCH_ROADMAP.md).

NeuroTwin-3D is a React/Vite MRI segmentation workstation backed by a FastAPI 2D U-Net. It segments the three configured regions; it does not classify tumor type and is not a diagnostic tool.

## Local setup

For local development, SQLite is also supported. Set `DATABASE_URL=sqlite:///./.runtime/dev.db` in `.env` and run the migrations from the project root. PostgreSQL remains the recommended option for shared deployments.

### 1. PostgreSQL

Create a PostgreSQL database using a managed service such as Neon or Supabase, or a local PostgreSQL installation. Copy the root environment template and set the connection string:

```powershell
Copy-Item .env.example .env
```

Set `DATABASE_URL` in `.env` to the provider's connection string, preferably using the `postgresql+psycopg://` driver and TLS (`sslmode=require`) for hosted databases. Set `ALLOWED_ORIGINS` to the exact browser origins you use, comma-separated. The API's development default permits the two local Vite origins; production deployments must configure their own exact origin.

### 2. Backend

Use Python 3.11. The model checkpoint `best_unet_brats.pt` must be in the project root and is loaded at API startup.

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python -m alembic upgrade head
python create_api_key.py --name local-development
uvicorn app:app --reload --host 127.0.0.1 --port 8000
```

Copy the one-time API key printed by the CLI. It is stored in PostgreSQL only as a SHA-256 hash; it cannot be retrieved later. The CLI requires `DATABASE_URL` and migrations to be ready first. The frontend prompts each operator for their own key; it is kept in that browser tab's session storage and is not built into the client.

## Dataset preparation

See [DATASETS.md](DATASETS.md) for official dataset sources, access terms, label provenance, pretrained anatomical segmentation options, registration guidance, and the local preparation workflow.

For model-specific dataset/label requirements, preprocessing parity, hardware notes, reproducible training commands, and held-out evaluation, see [3D research training workflow](TRAINING_WORKFLOW.md).

The preparation command validates local 3D NIfTI/MGH/MGZ inputs, checks modality/label geometry, preserves affine and spacing metadata, and creates deterministic subject-level train/validation/test splits. It does not download data or silently resample. Supply an authorized JSONL manifest and keep input data and derived files outside source control:

```powershell
py -3.11 prepare_datasets.py `
  --manifest C:\data\manifest.jsonl `
  --input-root C:\data `
  --output-root C:\prepared-brain-data `
  --seed 42
```

Default intensity normalization is `none`; match any normalization explicitly to the model's training preprocessing.

## 3D anatomical segmentation

The separate MONAI/PyTorch anatomical model, NIfTI inference, evaluation, source-space geometry restoration, and Colab-first workflow are documented in [DATASETS.md](DATASETS.md). Start with [the Colab notebook](notebooks/anatomical_segmentation_colab.ipynb). Training requires real authorized anatomical labels; derived FreeSurfer/SynthSeg/atlas labels require an explicit pseudo-label opt-in and are not expert ground truth. This does not replace or alter the existing 2D BraTS tumor model.

### 3. Frontend

In another terminal:

```powershell
Set-Location frontend
Copy-Item .env.example .env.local
```

```powershell
npm install
npm run dev
```

Open the Vite URL shown in the terminal (normally `http://localhost:5173`). Do not open `frontend/index.html` directly or use a static-file server: Vite must transform the React/TypeScript entry module. To create and serve a production frontend build locally:

```powershell
npm run build
npm run preview
```

The frontend uses `VITE_API_URL` (default same-origin) and polls `/health` every 15 seconds. Sign in with a generated API key; it is sent in the `X-API-Key` header and is never included in the production bundle. The health endpoint is public; prediction and analysis-history endpoints require a key.

## Model readiness and research status

Run `python model_readiness.py` (or `--json`) to inspect configured checkpoints, preprocessing/post-processing configuration, data prerequisites, and training blockers without training or fabricating anything. The same summary is returned under `readiness` by `GET /api/v1/models/status` and includes evaluation metrics only when a real report exists.

- **MRI tumour segmentation** requires co-registered, skull-stripped T1, T1ce, T2, and FLAIR. Serving and evaluation share `tumor_postprocessing.json` (thresholds and cleanup selected on validation only). Standard inference does not skull-strip; `TUMOR_APPLY_BRAIN_MASK=1` enables an approximate experimental atlas mask that is not validated on labelled raw MRI. Hierarchical volumes (overlapping WT/TC/ET) and disjoint component volumes (NCR/NET, edema, enhancing; summing to WT) are reported separately. Exploratory held-out results on the same 15 previously inspected test cases are documented in `KAGGLE_TRAINING_RESULTS.md` (mean subject macro Dice 0.7206, IoU 0.6102, HD95 29.01 mm after post-processing; not clinically validated).
- **MRI anatomy segmentation** requires a compatible 3D anatomy checkpoint. Training is blocked without a patient-space multi-subject labelled T1/anatomy cohort with subject-disjoint splits; the local single OASIS-30 template and DKT31 atlas are not a training cohort. Preparation preflight: `python prepare_anatomical_pairs.py --help`.
- **CT haemorrhage segmentation** is a separate task/model from MRI tumour segmentation; it requires `X-API-Key`, CT input with operator-confirmed HU, and a trained INSTANCE checkpoint. It does not detect tumours and rejects MRI inputs. Training is blocked without authorised labelled INSTANCE 2022 `train/data` and `train/label` pairs and attestations. Preparation preflight: `python prepare_instance_2022.py --help`.
- **CT tumour detection and X-ray inference** remain unsupported. Missing models return clear unavailable status/reasons; they are never silently substituted with the legacy 2D HDF5 model.

## Environment variables

| Variable | Service | Purpose |
| --- | --- | --- |
| `DATABASE_URL` | Backend | PostgreSQL DSN; supports `postgresql+psycopg://` and provider `postgresql://` URLs |
| `ALLOWED_ORIGINS` | Backend | Comma-separated exact browser origins; no wildcard CORS |
| `MAX_REQUEST_SIZE_BYTES` | Backend | Maximum HTTP request body; default is 512 MiB |
| `MAX_NIFTI_FILE_BYTES` | Backend | Maximum size of each uploaded NIfTI file; default is 200 MiB |
| `MAX_DECOMPRESSED_NIFTI_BYTES` | Backend | Maximum decompressed NIfTI size; default is 512 MiB |
| `ANALYSIS_STORAGE_DIR` | Backend | Private local storage for staged NIfTI inputs and generated artifacts |
| `CLEANUP_INPUTS_AFTER_ANALYSIS` | Backend | Remove staged source volumes after successful inference; default is `true` |
| `MODEL_PATH` | Backend | Checkpoint path; defaults to `best_unet_brats.pt` beside `app.py` |
| `MODEL_VERSION` | Backend | Label persisted with analysis results and returned by health |
| `MODEL_HOST_DIR` | Docker Compose | Host directory containing external 3D checkpoints; mounted read-only at `/var/lib/neurotwin/models`; default `./models` |
| `MODEL_3D_FILENAME` | Docker Compose | Filename of the external 3D BraTS tumour checkpoint in `MODEL_HOST_DIR`; default `brats_3d_unet.pt` |
| `MODEL_ANATOMY_FILENAME` | Docker Compose | Filename of the external 3D anatomical checkpoint in `MODEL_HOST_DIR`; default `anatomical_unet.pt` |
| `MODEL_3D_PATH` | Backend / local process | Container or local absolute/relative path to the 3D tumour checkpoint; Docker Compose derives this from `MODEL_HOST_DIR` and `MODEL_3D_FILENAME` |
| `MODEL_ANATOMY_PATH` | Backend / local process | Container or local absolute/relative path to the 3D anatomical checkpoint; Docker Compose derives this from `MODEL_HOST_DIR` and `MODEL_ANATOMY_FILENAME` |
| `MODEL_ICH_FILENAME` | Docker Compose | Filename of the separate 3D CT haemorrhage checkpoint in `MODEL_HOST_DIR`; default `instance_ct_ich_unet.pt` |
| `MODEL_ICH_PATH` | Backend / local process | Container or local path to the separate 3D CT haemorrhage checkpoint; Docker Compose derives this from `MODEL_HOST_DIR` and `MODEL_ICH_FILENAME` |
| `MODEL_ICH_VERSION` | Backend | Version label persisted with CT haemorrhage results |
| `TUMOR_POSTPROCESSING_CONFIG` | Backend | Optional JSON path overriding `tumor_postprocessing.json` (validation-selected thresholds, connected-component filtering, hole filling, and WT/TC/ET hierarchy) |
| `TUMOR_APPLY_BRAIN_MASK` | Backend | Experimental opt-in (`1`/`true`) atlas-derived brain mask for skull-containing MRI before tumour inference; default is off because it is not validated on labelled raw MRI |
| `INSTANCE_2022_ROOT` | Readiness report | Optional authorised INSTANCE 2022 dataset root checked for labelled CT training data availability |
| `ANATOMY_PREPARED_MANIFEST` | Readiness report | Optional prepared multi-subject T1/anatomy manifest checked for anatomy training readiness |
| `TUMOR_EVALUATION_REPORT` | Readiness report | Optional full-volume tumour evaluation JSON to surface in model readiness |
| `JOB_LEASE_SECONDS` | Backend | Processing lease duration before a crashed worker's job can be recovered; default `3600` |
| `JOB_POLL_SECONDS` | Backend | Database queue polling interval for the worker thread; default `1` second |
| `ABANDONED_UPLOAD_HOURS` | Backend | Age after which an unstarted `uploaded` record and its files are removed; default `24` |
| `FAILED_JOB_RETENTION_HOURS` | Backend | Retention period for failed job records and files; default `72` |
| `COMPLETED_RESULT_RETENTION_HOURS` | Backend | Retention period for completed records and artifacts; default `720` (30 days) |
| `TEMP_ARTIFACT_RETENTION_HOURS` | Backend | Retention period for orphan temporary files/directories; default `24` |
| `STORAGE_CLEANUP_INTERVAL_SECONDS` | Backend | Interval for automatic lifecycle cleanup; default `3600` |
| `STORAGE_CLEANUP_DRY_RUN` | Backend | If true, report cleanup actions without deleting files or database rows; default `false` |
| `STORAGE_MIN_FREE_BYTES` | Backend | Reject new uploads when filesystem free space is below this value; default `1073741824` (1 GiB) |
| `STORAGE_MAX_USED_BYTES` | Backend | Optional managed-storage limit; `0` means no managed limit; default `0` |
| `LOG_LEVEL` | Backend | Structured JSON log level; defaults to `INFO` |
| `SENTRY_DSN` | Backend | Optional error-monitoring DSN; request/user/payload data and exception messages are removed before transmission |
| `SENTRY_ENVIRONMENT` | Backend | Sentry environment label |
| `VITE_API_URL` | Frontend | API base URL; defaults to same-origin |
| `BACKEND_API_URL` | Vercel functions | Server-side backend URL for the proxy |
| `BACKEND_API_KEY` | Vercel functions | Server-only API key injected by the proxy; never use the `VITE_` prefix |

Templates are in the root `.env.example` and `frontend/.env.example`. Never commit `.env` files or paste patient identifiers into environment variables.

## Reproducible Python dependencies

The project requires Python 3.11. Backend dependencies are pinned in `requirements.txt`; CPU PyTorch is pinned to `torch==2.6.0+cpu`. Training dependencies are pinned separately in `requirements-anatomical.txt` and `requirements-brats3d.txt`. DICOM conversion is isolated in `requirements-dicom.txt`.

Create a clean backend environment with:

```powershell
py -3.11 -m venv .venv-clean
.\.venv-clean\Scripts\Activate.ps1
python -m pip install --upgrade pip setuptools wheel
python -m pip install -r requirements-test.txt
python verify_clean_environment.py --venv .venv-clean
python -m pytest -q
```

For the Docker image, `Dockerfile` installs `requirements.txt` directly. DICOM support is not included unless the optional manifest is installed:

```powershell
python -m pip install -r requirements-dicom.txt
```

To update dependencies:

1. Use Python 3.11 and a disposable virtual environment.
2. Update only intentional versions in the appropriate profile.
3. Resolve and test CPU PyTorch separately from CUDA/GPU development environments.
4. Run `python verify_clean_environment.py`, backend tests, migration tests, frontend build, and Docker build.
5. Record the reason for each version change and retain `frontend/package-lock.json` for npm reproducibility.

Do not add `SimpleITK` to the normal backend image or requirements. It is optional and may be installed by local DICOM conversion users.

## Application test workflow

GitHub Actions runs the complete application checks with Python 3.11, synthetic imaging data, and temporary SQLite/PostgreSQL databases. It does not download patient scans or private model checkpoints.

The backend job:

- installs `requirements-test.txt`
- applies and reverses migrations on a temporary SQLite database
- applies migrations to a temporary PostgreSQL 16 service
- runs the complete pytest suite

The frontend job:

- installs exactly `frontend/package-lock.json`
- runs utility tests
- runs the local Vite proxy health integration
- compiles TypeScript
- runs Oxlint
- creates the Vite production build

Run the same checks locally:

```powershell
# Python 3.11
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip setuptools wheel
python -m pip install -r requirements-test.txt
$env:DATABASE_URL = "sqlite:///C:/Brain-neuro/.runtime/ci-migration.db"
New-Item -ItemType Directory -Force .runtime | Out-Null
python -m alembic upgrade head
python -m alembic current
python -m alembic downgrade base
python -m pytest -q

# Frontend
Set-Location C:\Brain-neuro\frontend
npm ci --no-audit --no-fund
npm test
npx tsc -b
npm run lint
npm run build
```

## Final functional acceptance report

### Passed

- Full automated Python suite: 80 passed, 4 skipped.
- Live Python 3.11 backend startup after migrations: passed.
- Live health through Vite at `/health`: passed.
- Live health reports database `ok` and missing 3D checkpoints clearly: passed.
- Database follow-up on Python 3.11.12: PostgreSQL migration/workflow tests 2 passed; SQLite migration/API/job tests 11 passed, 1 PostgreSQL-only test skipped. See [LOCAL_DEVELOPMENT.md](LOCAL_DEVELOPMENT.md#database-migration-and-workflow-acceptance) for separate results and repeat commands.
- MRI geometry and backend validation checks: 16 passed.
- Synthetic mesh reconstruction and scene tests: 17 passed.
- Job recovery and lifecycle cleanup tests: 8 passed.
- Frontend utility/component tests: 10 passed.
- Frontend TypeScript compilation: passed.
- Frontend production build: passed.
- Vite proxy reaches a temporary local health service and preserves health status: passed.

### Failed

- No functional failures remain in the executable local acceptance suite.

### Untested or environment-dependent

- Docker Compose startup could not be executed because Docker is unavailable in this runner.
- Shared/production PostgreSQL was not exercised; migrations and the volumetric workflow were validated against a fresh disposable local PostgreSQL 19 database.
- The repository does not bundle trained 3D checkpoints. `best_unet_brats.pt` (SHA-256 `52235C3D409A1B287151DA2A525D785179E0DAD4083E1ED9FDE069D3C56BA132`) is a legacy 2D HDF5 UNet state dictionary; it has no 3D `config` and is rejected by both `load_brats_checkpoint()` and `load_model()`. It is never substituted for 3D models.
- Default checkpoint locations (`brats_3d_unet.pt`, `anatomical_unet.pt`, `research_checkpoints/instance_ct_ich_unet.pt`) are absent unless supplied through `MODEL_HOST_DIR`/`MODEL_3D_PATH`/`MODEL_ANATOMY_PATH`/`MODEL_ICH_PATH`. Run `python model_readiness.py` to see the effective configured paths, available local research assets, evaluation summaries, and blockers. In this workspace a research MRI tumour checkpoint is configured locally through `MODEL_3D_PATH`; anatomy and CT haemorrhage checkpoints remain unavailable.
- Anatomy training is blocked without a patient-space multi-subject labelled T1/anatomy cohort with subject-disjoint splits; the single local OASIS-30 template and DKT31 atlas are not a training cohort.
- CT haemorrhage training is blocked without authorised labelled INSTANCE 2022 `train/data` and `train/label` pairs plus HU/terms attestation.
- Raw non-skull-stripped MRI preprocessing cannot be fully validated locally without paired labelled raw MRI data. `TUMOR_APPLY_BRAIN_MASK=1` is an experimental atlas-derived option and remains off by default with explicit caveats.
- Real GLB rendering in a browser is covered by build/component utilities but was not visually exercised in a WebGL browser session. Live local browser checks of mesh rendering require a running browser/WebGL session.
- Rotation, zoom, camera reset, structure visibility, and live GLB mesh loading require a browser/WebGL session with real generated meshes and have not been visually exercised.
- Clinical validation, CT tumour detection, and X-ray tumour detection are not claimed. The separate CT haemorrhage model is research-only and requires a trained INSTANCE checkpoint; no clinical evidence is included.

## API and storage

- `GET /health` is public and returns the model version and database status. It returns HTTP 503 when PostgreSQL is unavailable or not configured.
- `POST /predict` accepts multiple `.h5` files using multipart field `files`, requires `X-API-Key`, and permits at most 200 files per request. Request bodies default to a 512 MiB maximum; override with `MAX_REQUEST_SIZE_BYTES` as needed.
- The legacy `/predict` HDF5 workflow reports segmentation pixel counts. HDF5 slices do not supply validated spacing or world-space affine geometry, so `volume_cm3`, `volume_breakdown_cm3`, and world-space centroids are `null`/unavailable. 3D NIfTI workflows alone provide affine-derived physical volumes and world-space centroids.
- `GET /analyses?page=1&page_size=20` lists the authenticated key's analyses, newest first. `page_size` is capped at 100.
- `GET /analyses/{id}` returns stored summary and per-slice counts, without image payloads.
- `DELETE /analyses/{id}` deletes a saved analysis and its slice rows.
- API keys are generated with `python create_api_key.py --name <label>`, SHA-256 hashed before storage, and shown only once. Missing keys return 401; invalid/inactive keys return 403. Authenticated prediction and history endpoints are rate-limited to 30 requests per minute per key.
- Run schema migrations with `python -m alembic upgrade head`. The initial migration creates `api_keys`, `analyses`, and `analysis_slices`.

Analysis history is scoped to the API key that created it. The database stores analysis metadata and results, not raw MRI arrays or patient names. If you provide `patient_ref`, it must be a de-identified reference, not a name or other direct identifier. 2D HDF5 uploads are not persisted; NIfTI uploads are staged in private `ANALYSIS_STORAGE_DIR` storage for volumetric processing, removed after successful analysis by default, and may remain after failures. Derived artifacts remain private until the analysis is deleted. FastAPI's multipart parser may also spool uploads to its temporary directory while processing a request. Protect and clean both persistent and ephemeral storage in production. Follow your institution's consent, access-control, retention, and data-handling requirements.

## Production deployment (Docker + managed PostgreSQL)

The provider-neutral deployment uses the root `Dockerfile` for the API and `frontend/Dockerfile` for a static Nginx frontend/reverse proxy. The API is private to the Compose network; only the frontend port is published. Nginx forwards same-origin API requests, allows uploads up to 520 MiB at the edge (the backend enforces the stricter 512 MiB default), disables request buffering, and permits up to one hour for inference requests. The backend runs one Uvicorn worker to avoid duplicating model memory and executes CPU inference outside the async event loop. 3D jobs are claimed atomically in the database and use worker leases for restart recovery.

1. Provision a managed PostgreSQL database with TLS, backups, and network access limited to the deployment host. Use a least-privileged application role and set `DATABASE_URL` to its TLS-enabled DSN.
2. Copy `.env.example` to `.env`; set the real database URL and the exact public frontend origin in `ALLOWED_ORIGINS`. Keep `.env` private and supply `SENTRY_DSN` only when the monitoring project is approved for the environment.
   For 3D MRI/CT, place the externally trained checkpoints in a host directory and set `MODEL_HOST_DIR` in `.env`. The directory is mounted read-only at `/var/lib/neurotwin/models`. `MODEL_3D_FILENAME`, `MODEL_ANATOMY_FILENAME`, and `MODEL_ICH_FILENAME` must match the filenames inside that directory. Docker never substitutes `best_unet_brats.pt`, which is the separate 2D HDF5 model:

   ```text
   models/
   |-- brats_3d_unet.pt
   |-- anatomical_unet.pt
   `-- instance_ct_ich_unet.pt
   ```

   The container paths are `/var/lib/neurotwin/models/brats_3d_unet.pt`, `/var/lib/neurotwin/models/anatomical_unet.pt`, and `/var/lib/neurotwin/models/instance_ct_ich_unet.pt` unless the filename variables are changed. `tumor_postprocessing.json` is baked into the image; mount a different config and set `TUMOR_POSTPROCESSING_CONFIG` only if needed. Missing checkpoints do not stop the API from starting, but `/health` and `/api/v1/models/status` report each model unavailable with its configured path and reason, and task runs return a clear service-unavailable result.
3. Apply migrations before starting the service:

   ```powershell
   docker compose build
   docker compose run --rm api python -m alembic upgrade head
   ```

4. Start the stack and provision a distinct API key for each authorized operator:

   ```powershell
   docker compose up -d
   docker compose run --rm api python create_api_key.py --name operator-name
   ```

   Give the one-time key to its intended operator using an approved secure channel. Revoke access by setting that key inactive in PostgreSQL; do not share a single operator key.
5. Terminate HTTPS at a trusted host-level ingress/reverse proxy before exposing the app to the internet. The Compose frontend binds to loopback on port 8080 for this purpose; restrict access through the trusted ingress, enforce TLS to PostgreSQL, and do not publish port 8000.
6. Verify the deployed frontend and API together by opening the HTTPS frontend, signing in with an operator key, checking that API status is online, and confirming an authenticated history request works. Check unauthenticated `GET /analyses` returns 401 and the public `/health` endpoint reports database status `ok`. Do not use patient scans in smoke tests.

For exact local Compose acceptance commands covering read-only checkpoint mounts, frontend/backend health, model availability, and volumetric inference, see [LOCAL_DEVELOPMENT.md](./LOCAL_DEVELOPMENT.md#docker-compose-acceptance-procedure).

Uploaded NIfTI files and derived meshes are never served as static web assets: they remain in the private `analysis-data` Docker volume and are only downloadable through authenticated, owner-scoped API routes. The volume is not a backup; arrange encrypted backups and a tested retention/deletion process. Use de-identified `patient_ref` values only. Uploads may temporarily occupy backend `/tmp`; this deployment mounts it as ephemeral, size-bounded storage. Successful 3D jobs remove their staged input files by default; failed jobs may retain them and require private cleanup.

Logs are emitted as JSON to container stdout/stderr. When `SENTRY_DSN` is set, unhandled errors are sent to Sentry with request bodies, headers, user data, local variables, breadcrumbs, and exception messages removed. Review the monitoring vendor's data-processing terms and retention settings before enabling it. Sentry is optional; without it, use the platform's protected container logs and health checks.

### Volumetric storage lifecycle

The API periodically reconciles private analysis storage against database lifecycle states. The defaults are:

- abandoned `uploaded` jobs: 24 hours
- failed jobs: 72 hours
- completed jobs and retained artifacts: 720 hours (30 days)
- orphan temporary artifacts: 24 hours
- cleanup interval: 3600 seconds
- minimum free filesystem space: 1 GiB
- managed storage limit: unlimited (`0`)

Queued, processing, and lease-active jobs are always preserved. Completed results are preserved until their configured retention period expires. Failed-job inputs are removed immediately when `CLEANUP_INPUTS_AFTER_ANALYSIS=true`.

Run a one-time cleanup from the project root:

```powershell
python cleanup_volumetric_storage.py --dry-run
python cleanup_volumetric_storage.py
```

The default dry-run mode for the CLI is explicit with `--dry-run`; the worker dry-run behavior is controlled by `STORAGE_CLEANUP_DRY_RUN=true`. Set `STORAGE_MIN_FREE_BYTES` and `STORAGE_MAX_USED_BYTES` appropriately for the private Docker volume or host filesystem. New uploads return HTTP 507 when the configured free-space or managed-storage limit would be exceeded.

This Compose setup is intentionally single-instance: volumetric jobs are recorded in the database and claimed atomically by a database-backed worker lease. A restart requeues stale processing jobs, but replicas do not share the local Docker artifact volume and should not run concurrently against the same local volume. For horizontal scaling, add private shared object/storage and one or more dedicated workers before scaling out.

The included CPU checkpoint and anatomical model support are not evidence of clinical validation. Keep the service restricted to authorized research/engineering users and do not present, advertise, or use its output as a clinical diagnosis. Complete independent model validation and required regulatory, privacy, and security review before any clinical use.

## Vercel frontend and optional API proxy

Deploy `frontend/` as the Vercel project root. `frontend/vercel.json` provides the SPA rewrite. Set:

- `VITE_API_URL=/api`
- `BACKEND_API_URL` to the backend's HTTPS origin
- `BACKEND_API_KEY` to a generated key, as a server-side Vercel environment variable only

The Vercel functions in `frontend/api/` proxy health, 2D prediction, and history requests and inject `BACKEND_API_KEY`. They do not proxy the volumetric `/api/v1` routes. The shared-key proxy is not an end-user authentication system: do not use it for patient scans or production medical data. Use the authenticated Docker deployment above for protected application traffic.

Vercel serverless functions have platform request-size and execution-time limits. Multi-slice MRI uploads may exceed those limits even when the backend allows 512 MiB. For larger scans, deploy the frontend and backend behind a gateway/platform that supports the required upload size and duration, or use a direct backend connection with an appropriately secured authentication design.

## Alternative backend hosting

The root `Dockerfile` installs the CPU-only PyTorch wheel, copies `best_unet_brats.pt`, and starts Uvicorn on the platform-provided `$PORT`. Build the image from the repository root so the checkpoint is in the build context. Any alternative host must provide protected TLS ingress, a request body limit of at least 512 MiB, a request/read timeout of at least one hour, persistent private storage mounted at `ANALYSIS_STORAGE_DIR`, and a TLS-enabled managed PostgreSQL connection. Keep one worker per model instance and do not expose port 8000 directly to the public internet.

The 30/minute SlowAPI limiter uses in-process memory. For multi-instance deployments, place a shared rate limiter at the gateway or configure a shared SlowAPI storage backend before relying on it as a fleet-wide limit.
