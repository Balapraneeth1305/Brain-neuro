# Run the local workstation

To start both services with the frontend at port 8080, run this from the project root and keep the terminal open.

```powershell
.\.venv\Scripts\python.exe start-local.py
```

Open http://127.0.0.1:8080/ after Vite reports it is ready. Press Ctrl+C to stop both services.

The local Python environment and SQLite development database are set up in this workspace. Run the backend from the project root in one PowerShell terminal.

```powershell
.\.venv\Scripts\python.exe -m uvicorn app:app --host 127.0.0.1 --port 8000 --reload
```

In a second terminal, start the frontend.

```powershell
Set-Location C:\Brain-neuro\frontend
node node_modules/vite/bin/vite.js
```

Open the local address printed by Vite. The development proxy forwards API requests to port 8000. If the backend uses another port, set `VITE_DEV_PROXY_TARGET` in `frontend/.env.local` and restart Vite. Leave `VITE_API_URL` empty for proxy use.

The frontend distinguishes three backend states:

- **Backend unreachable**: the Vite proxy or direct API returned no response.
- **Database not ready**: `/health` returned successfully but reports `database` as `not_configured` or `unavailable`.
- **Model checkpoint unavailable**: `/health` reports the database ready but the tumour or anatomical 3D checkpoint is missing.

Run the automated proxy/health check from the frontend directory:

```powershell
node tests/localProxyIntegration.test.ts
```

The test starts a temporary local health service and a Vite instance, verifies `/health` through the Vite proxy, and shuts both processes down. It does not require PostgreSQL or Docker.

## Final local acceptance status

Passed in the available environment:

- Backend and synthetic MRI tests: 80 passed, 4 skipped across the complete Python suite.
- Live Python 3.11 backend startup with migrations.
- Live Vite `/health` proxy against the Python 3.11 backend.
- SQLite migration upgrade/current/downgrade checks.
- MRI geometry and owner-scoping tests.
- Mesh, job recovery, retention, and cleanup tests.
- Frontend TypeScript compilation and production build.
- Vite proxy health integration and frontend utility tests.

Failed:

- No functional failures were found in the executable local suite.

Untested because of missing host prerequisites:

- Docker Compose startup and read-only external checkpoint mounts: Docker is not installed in this runner, and neither configured 3D checkpoint is present under `.\models`.
- A shared/production PostgreSQL deployment was not exercised; the database acceptance below used a disposable local PostgreSQL cluster.
- Real compatible 3D checkpoint inference and browser GLB rendering: the only workspace checkpoint is the legacy 2D `best_unet_brats.pt`; `brats_3d_unet.pt` and `anatomical_unet.pt` are absent.
- No authorized/de-identified 3D MRI volume or T1/T1ce/T2/FLAIR modality set is present in the workspace.
- Live mesh loading, rotation, zoom, camera reset, structure toggles, empty prediction behavior, and WebGL fallback have not been visually exercised with real model outputs.

This setup is research-only. It does not demonstrate clinical validation or CT/X-ray detection.

## Database migration and workflow acceptance

Validated on Python 3.11.12 with the project's FastAPI dependency and a disposable PostgreSQL 19 cluster. The PostgreSQL database was fresh before migration; workflow tests use synthetic NIfTI data and a deterministic test runner, not model checkpoints or patient scans.

PostgreSQL:

- **2 passed**: `alembic upgrade head` and schema checks, including PostgreSQL `JSONB`; API upload/analysis creation; `uploaded -> queued -> processing -> completed`; expired-lease recovery back to `queued` and re-execution; worker failure persistence; result/artifact persistence; authenticated status and history retrieval.
- A separate PostgreSQL `alembic downgrade base` followed by `alembic upgrade head` also passed; the final revision was `20261224_0004`.
- The workflow test uses only migrated tables; it does not use `Base.metadata.create_all()`.

SQLite:

- **11 passed, 1 skipped**: fresh Alembic upgrade, JSON document persistence, downgrade to base, migrated-schema API upload/job/history workflow, and worker recovery/failure tests. The skip is the PostgreSQL-only migration test.
- The main application also imported and registered routes against a freshly migrated temporary SQLite database.

To repeat the PostgreSQL checks, set `TEST_POSTGRESQL_URL` to a dedicated disposable database only. The tests upgrade its schema and create synthetic records.

```powershell
$env:TEST_POSTGRESQL_URL = "postgresql+psycopg://USER:PASSWORD@HOST:PORT/neurotwin_test"
.\.venv\Scripts\python.exe -m pytest -q tests/test_migrations.py::test_alembic_upgrade_head_on_postgresql tests/test_postgresql_workflow.py::test_migrated_postgresql_job_lifecycle_and_history

# Optional destructive round-trip; use only this disposable test database.
$env:DATABASE_URL = $env:TEST_POSTGRESQL_URL
.\.venv\Scripts\python.exe -m alembic downgrade base
.\.venv\Scripts\python.exe -m alembic upgrade head
Remove-Item Env:DATABASE_URL
Remove-Item Env:TEST_POSTGRESQL_URL
```

Repeat SQLite checks without a PostgreSQL test URL:

```powershell
Remove-Item Env:TEST_POSTGRESQL_URL,Env:TEST_DATABASE_URL,Env:POSTGRES_TEST_DATABASE_URL -ErrorAction SilentlyContinue
.\.venv\Scripts\python.exe -m pytest -q tests/test_migrations.py tests/test_postgresql_workflow.py::test_migrated_sqlite_job_lifecycle_and_history tests/test_volumetric_job_reliability.py tests/test_medical_backend.py
```

`requirements-test.txt` pins `httpx` for FastAPI's test client.

## Docker Compose acceptance procedure

Run these commands from the repository root on a machine with Docker Desktop and the Compose plugin. The supplied checkpoint files must be compatible with the corresponding 3D loaders; the legacy `best_unet_brats.pt` is not a substitute. Configure `.env` with a database reachable from inside the containers, and keep the file private.

```powershell
if (-not (Test-Path .env)) { Copy-Item .env.example .env }
New-Item -ItemType Directory -Force .\models | Out-Null
Copy-Item -NoClobber C:\secure\checkpoints\brats_3d_unet.pt .\models\brats_3d_unet.pt
Copy-Item -NoClobber C:\secure\checkpoints\anatomical_unet.pt .\models\anatomical_unet.pt
```

Set `DATABASE_URL` and `ALLOWED_ORIGINS` in `.env`. For these defaults, `MODEL_HOST_DIR=./models`, `MODEL_3D_FILENAME=brats_3d_unet.pt`, and `MODEL_ANATOMY_FILENAME=anatomical_unet.pt` resolve to read-only container mounts at `/var/lib/neurotwin/models/brats_3d_unet.pt` and `/var/lib/neurotwin/models/anatomical_unet.pt`.

```powershell
docker compose config --quiet
docker compose build
docker compose run --rm api python -m alembic upgrade head
docker compose up -d
docker compose ps

$apiContainer = docker compose ps -q api
$modelMountReadWrite = docker inspect --format '{{range .Mounts}}{{if eq .Destination "/var/lib/neurotwin/models"}}{{.RW}}{{end}}{{end}}' $apiContainer
if ($modelMountReadWrite -ne "false") { throw "The model directory is not mounted read-only." }

$base = "http://127.0.0.1:8080"
$health = Invoke-RestMethod "$base/health"
if ($health.status -ne "ok" -or $health.database -ne "ok") { throw "Backend/database health failed." }
$page = Invoke-WebRequest "$base/" -UseBasicParsing
if ($page.StatusCode -ne 200) { throw "Frontend did not return HTTP 200." }

$modelStatus = Invoke-RestMethod "$base/api/v1/models/status"
$modelStatus.models.tumor_3d
$modelStatus.models.anatomy_3d
if (-not $modelStatus.models.tumor_3d.available -or -not $modelStatus.models.anatomy_3d.available) {
    throw "One or both 3D checkpoints are unavailable; check configured paths and checkpoint compatibility."
}
if ($modelStatus.models.tumor_3d.configured_path -ne "/var/lib/neurotwin/models/brats_3d_unet.pt") {
    throw "Unexpected tumour checkpoint path."
}
if ($modelStatus.models.anatomy_3d.configured_path -ne "/var/lib/neurotwin/models/anatomical_unet.pt") {
    throw "Unexpected anatomical checkpoint path."
}

docker compose run --rm api python create_api_key.py --name compose-acceptance
$apiKey = Read-Host "Enter the one-time API key printed above"
$upload = curl.exe -fS -H "X-API-Key: $apiKey" `
    -F "patient_ref=compose-smoke-deidentified" `
    -F "t1=@C:\authorized\deidentified\T1.nii.gz" `
    -F "t1ce=@C:\authorized\deidentified\T1ce.nii.gz" `
    -F "t2=@C:\authorized\deidentified\T2.nii.gz" `
    -F "flair=@C:\authorized\deidentified\FLAIR.nii.gz" `
    "$base/api/v1/uploads" | ConvertFrom-Json
$analysisId = $upload.analysis_id
Invoke-RestMethod -Method Post -Headers @{"X-API-Key" = $apiKey} `
    "$base/api/v1/analyses/$analysisId/run?task=both"

do {
    Start-Sleep -Seconds 2
    $job = Invoke-RestMethod -Headers @{"X-API-Key" = $apiKey} `
        "$base/api/v1/analyses/$analysisId"
} while ($job.status -in @("uploaded", "queued", "processing"))
if ($job.status -ne "completed") { throw "Volumetric job ended with status '$($job.status)'." }
$result = Invoke-RestMethod -Headers @{"X-API-Key" = $apiKey} `
    "$base/api/v1/analyses/$analysisId/results"
$result.artifacts
```

Use an authorized, de-identified, co-registered modality set with matching geometry. Model status confirms checkpoint files are mounted at the configured paths; only a successful job also verifies checkpoint architecture/preprocessing compatibility and inference. A successful run must finish as `completed` and return generated mask/mesh artifacts; confirm the scene manifest and GLB URLs through `/api/v1/analyses/{analysisId}/scene`. Also open `http://127.0.0.1:8080/` in a browser and verify the page loads. If any checkpoint is unavailable, startup may still succeed, but model status must report it unavailable and inference must not be reported as passed.

When finished, stop the stack with `docker compose down`. Preserve the `analysis-data` volume unless its contents are intentionally being removed under the deployment's retention policy.

The backend health endpoint reports database readiness. After schema changes, run the following from the project root.

```powershell
.\.venv\Scripts\python.exe -m alembic upgrade head
```

The local SQLite database is for development. Shared deployments should use the PostgreSQL setup in README.md. The 3D MRI analysis also needs a compatible 3D checkpoint as described in IMAGING_WORKFLOW.md.
