# Research model integration

The 3D upload page supports MRI tumour, MRI anatomy, combined MRI and CT
haemorrhage tasks. CT uses its own checkpoint and HU windowing. X-ray inference
is unsupported. Models are research-only and have not been clinically validated.

## Local startup

From PowerShell in the project root:

```powershell
.\.venv\Scripts\python.exe -m alembic upgrade head
.\.venv\Scripts\python.exe start-local.py
```

Open [the 3D upload page](http://127.0.0.1:8080/twin/upload).
The local `.env` points to the trained MSD tumour research checkpoint.
Upload four co-registered NIfTI volumes, T1, T1ce, T2 and FLAIR.

For anatomy or CT, train a compatible checkpoint first. Set these paths in
`.env` or in the process environment before restarting the backend:

```powershell
$env:MODEL_ANATOMY_PATH = "C:/path/to/anatomical_unet.pt"
$env:MODEL_ICH_PATH = "C:/path/to/instance_ct_ich_unet.pt"
```

Anatomy requires a T1 NIfTI. CT requires a non-contrast head CT NIfTI with
scaled HU values and an explicit HU confirmation. NIfTI itself does not
establish HU units. CT inference uses the checkpoint's recorded window and
spacing. Use the existing `train_anatomical.py` and `train_instance_ct.py`
workflows for compatible checkpoints. In Docker, put files in the model
mount and set the corresponding filename variables in Compose.

## Verification

```powershell
.\.venv\Scripts\python.exe -m pytest tests --basetemp .runtime/pt-acceptance -q
Set-Location frontend
node node_modules/typescript/bin/tsc -b
node node_modules/vite/bin/vite.js build
node --test tests/*.test.ts
Set-Location ..
```

The real MRI API check can be repeated with:

```powershell
$env:OMP_NUM_THREADS = "4"
$env:MKL_NUM_THREADS = "4"
.\.venv\Scripts\python.exe acceptance_real_mri.py --case .runtime/kaggle-msd-96/test/BRATS_370 --checkpoint .runtime/kaggle-msd-training/brats_msd_expanded.pt --report .runtime/kaggle-msd-training/api_acceptance.json
```

Real CT and anatomy acceptance still requires compatible trained checkpoints
and authorized labelled examples. Keep test data and model provenance recorded.

## Brain surface and research example

Open http://127.0.0.1:8080/twin/example to view a fixed public MSD MRI example. The translucent brain envelope is an approximate affine alignment of the OASIS template. It is not a patient-specific cortical segmentation. Coloured regions come from the trained MRI tumour model. Review alignment and source slices before interpreting the result.

The MRI checkpoint expects four co-registered, skull-stripped sequences (T1, T1ce, T2 and FLAIR). Raw clinical MRI has not been validated. The model estimates tumour-related tissue regions and cannot determine histological tumour type. CT haemorrhage requires its own checkpoint and HU-calibrated non-contrast CT. CT tumour classification and single X-ray inference are unsupported.

For deployments without the local OASIS files, mount the template image and mask and set BRAIN_TEMPLATE_IMAGE and BRAIN_TEMPLATE_MASK to their paths inside the process or container. If unavailable, the tumour result remains available without the approximate brain envelope. Model files must be configured separately.
