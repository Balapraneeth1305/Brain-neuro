# NeuroTwin-3D

NeuroTwin-3D is a React/Vite MRI segmentation workstation backed by a FastAPI 2D U-Net. It segments the three configured regions; it does not classify tumor type and is not a diagnostic tool.

## Local setup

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
python -m pip install --index-url https://download.pytorch.org/whl/cpu torch
python -m pip install -r requirements.txt
python -m alembic upgrade head
python create_api_key.py --name local-development
uvicorn app:app --reload --host 127.0.0.1 --port 8000
```

Copy the one-time API key printed by the CLI. It is stored in PostgreSQL only as a SHA-256 hash; it cannot be retrieved later. The CLI requires `DATABASE_URL` and migrations to be ready first. The frontend prompts each operator for their own key; it is kept in that browser tab's session storage and is not built into the client.

## Dataset preparation

See [DATASETS.md](DATASETS.md) for official dataset sources, access terms, label provenance, pretrained anatomical segmentation options, registration guidance, and the local preparation workflow.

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
| `LOG_LEVEL` | Backend | Structured JSON log level; defaults to `INFO` |
| `SENTRY_DSN` | Backend | Optional error-monitoring DSN; request/user/payload data and exception messages are removed before transmission |
| `SENTRY_ENVIRONMENT` | Backend | Sentry environment label |
| `VITE_API_URL` | Frontend | API base URL; defaults to same-origin |
| `BACKEND_API_URL` | Vercel functions | Server-side backend URL for the proxy |
| `BACKEND_API_KEY` | Vercel functions | Server-only API key injected by the proxy; never use the `VITE_` prefix |

Templates are in the root `.env.example` and `frontend/.env.example`. Never commit `.env` files or paste patient identifiers into environment variables.

## API and storage

- `GET /health` is public and returns the model version and database status. It returns HTTP 503 when PostgreSQL is unavailable or not configured.
- `POST /predict` accepts multiple `.h5` files using multipart field `files`, requires `X-API-Key`, and permits at most 200 files per request. Request bodies default to a 512 MiB maximum; override with `MAX_REQUEST_SIZE_BYTES` as needed.
- `GET /analyses?page=1&page_size=20` lists the authenticated key's analyses, newest first. `page_size` is capped at 100.
- `GET /analyses/{id}` returns stored summary and per-slice counts, without image payloads.
- `DELETE /analyses/{id}` deletes a saved analysis and its slice rows.
- API keys are generated with `python create_api_key.py --name <label>`, SHA-256 hashed before storage, and shown only once. Missing keys return 401; invalid/inactive keys return 403. Authenticated prediction and history endpoints are rate-limited to 30 requests per minute per key.
- Run schema migrations with `python -m alembic upgrade head`. The initial migration creates `api_keys`, `analyses`, and `analysis_slices`.

Analysis history is scoped to the API key that created it. The database stores analysis metadata and results, not raw MRI arrays or patient names. If you provide `patient_ref`, it must be a de-identified reference, not a name or other direct identifier. 2D HDF5 uploads are not persisted; NIfTI uploads are staged in private `ANALYSIS_STORAGE_DIR` storage for volumetric processing, removed after successful analysis by default, and may remain after failures. Derived artifacts remain private until the analysis is deleted. FastAPI's multipart parser may also spool uploads to its temporary directory while processing a request. Protect and clean both persistent and ephemeral storage in production. Follow your institution's consent, access-control, retention, and data-handling requirements.

## Production deployment (Docker + managed PostgreSQL)

The provider-neutral deployment uses the root `Dockerfile` for the API and `frontend/Dockerfile` for a static Nginx frontend/reverse proxy. The API is private to the Compose network; only the frontend port is published. Nginx forwards same-origin API requests, allows uploads up to 520 MiB at the edge (the backend enforces the stricter 512 MiB default), disables request buffering, and permits up to one hour for inference requests. The backend runs one Uvicorn worker to avoid duplicating model memory and executes CPU inference outside the async event loop. 3D jobs are queued as in-process background tasks and require the API container to remain running until they finish.

1. Provision a managed PostgreSQL database with TLS, backups, and network access limited to the deployment host. Use a least-privileged application role and set `DATABASE_URL` to its TLS-enabled DSN.
2. Copy `.env.example` to `.env`; set the real database URL and the exact public frontend origin in `ALLOWED_ORIGINS`. Keep `.env` private and supply `SENTRY_DSN` only when the monitoring project is approved for the environment.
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

Uploaded NIfTI files and derived meshes are never served as static web assets: they remain in the private `analysis-data` Docker volume and are only downloadable through authenticated, owner-scoped API routes. The volume is not a backup; arrange encrypted backups and a tested retention/deletion process. Use de-identified `patient_ref` values only. Uploads may temporarily occupy backend `/tmp`; this deployment mounts it as ephemeral, size-bounded storage. Successful 3D jobs remove their staged input files by default; failed jobs may retain them and require private cleanup.

Logs are emitted as JSON to container stdout/stderr. When `SENTRY_DSN` is set, unhandled errors are sent to Sentry with request bodies, headers, user data, local variables, breadcrumbs, and exception messages removed. Review the monitoring vendor's data-processing terms and retention settings before enabling it. Sentry is optional; without it, use the platform's protected container logs and health checks.

This Compose setup is intentionally single-instance: volumetric job execution uses process-local background tasks and artifacts use a local Docker volume. A restart can leave jobs marked queued/processing, and replicas do not share work or storage. For horizontal scaling or stronger job durability, add a durable external queue/worker and private shared object storage before scaling out.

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
