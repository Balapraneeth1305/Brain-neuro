# INSTANCE 2022 CT Hemorrhage Research Model

This is a separate, research-only 3D CT intracranial hemorrhage segmentation pipeline. It
does not use BraTS/MRI model code or MRI normalization, and it does not claim to detect
brain tumours or abnormalities outside the binary ICH label.

## Data and preprocessing

Obtain the authorized INSTANCE 2022 release and review its current access terms. Prepare
the labelled `train/data` and `train/label` cases using the CT-only workflow in
[INSTANCE_2022.md](./INSTANCE_2022.md). That workflow:

- pairs official training IDs 001–100 by case ID and rejects missing or misaligned pairs;
- excludes the unlabelled official `evaluation/` cases (101–130) from supervised manifests;
- requires operator confirmation of HU provenance and challenge terms;
- applies the recorded NIfTI slope/intercept, checks geometry and binary labels, and uses a
  CT brain window (level 40 HU, width 80 HU) normalized to [0, 1];
- resamples CT with linear interpolation and masks with nearest-neighbour interpolation to
  0.45 × 0.45 × 5.0 mm, retaining original patient-space geometry in case metadata.

The internal train/validation split is generated from labelled official training cases;
it is not the challenge's online validation set. The case ID is used as the subject key,
so confirm that the release maps one distinct person to each case before treating the
split as subject-disjoint. Do not use unlabelled evaluation scans to calculate supervised
metrics.

## Dependencies and hardware

Install a hardware-compatible PyTorch build first, then:

```powershell
python -m pip install -r requirements-instance-ct.txt
```

For CPU development, the repository's `requirements.txt` installs CPU-only PyTorch. For
GPU training, install the CUDA-compatible PyTorch build recommended by the official
PyTorch installation selector; `requirements-instance-ct.txt` deliberately does not
replace or pin `torch`. `--device auto` selects CUDA when the installed PyTorch can use it;
`--amp` enables mixed precision only on CUDA. The default 128 × 128 × 32 patch and batch
size 1 are memory-intensive. Reduce patch size or use a smaller `--channels` configuration
when GPU memory is limited. CPU is intended for smoke tests, not efficient cohort training.

## Training

```powershell
python train_instance_ct.py `
  --manifest "D:\prepared\INSTANCE_2022\manifest.jsonl" `
  --data-root "D:\prepared\INSTANCE_2022" `
  --output "research_checkpoints\instance_ct_ich_unet.pt" `
  --device auto `
  --epochs 100 `
  --batch-size 1 `
  --patch-size 128 128 32 `
  --patches-per-volume 4 `
  --amp
```

The MONAI 3D U-Net has one CT input and one sigmoid ICH output. Its anisotropic downsampling
strides preserve through-plane information longer than in-plane information. Training uses
0.5 × Dice loss plus 0.5 × binary cross-entropy, 75% foreground-aware patch sampling by
default, in-plane flips, and modest intensity augmentation within the fixed CT window.
Validation uses sliding-window inference over each complete validation volume, and the
checkpoint with the highest mean validation Dice is retained.

The best research checkpoint includes the MONAI architecture, preprocessing contract,
binary label mapping, training settings, manifest hash, case IDs, validation metrics, and
training provenance. The run also writes epoch history, `validation_metrics.json`, and
patient-space validation masks under `research_checkpoints\predictions\validation\`.

## Inference and evaluation

To rerun inference and save source-grid masks and full-volume metrics:

```powershell
python infer_instance_ct.py `
  --checkpoint "research_checkpoints\instance_ct_ich_unet.pt" `
  --manifest "D:\prepared\INSTANCE_2022\manifest.jsonl" `
  --data-root "D:\prepared\INSTANCE_2022" `
  --output-dir "research_checkpoints\instance_ct_validation" `
  --split validation `
  --device auto
```

Each prediction is written as a binary NIfTI mask with the original case's source shape,
affine, and millimeter units restored from preparation metadata. Metrics are calculated on
the prepared full-volume grid and include per-case and mean Dice, precision, recall,
predicted/reference hemorrhage volume in mL, signed and absolute volume error, and relative
volume error when reference volume is nonzero. These research metrics are not clinical
validation and are not official challenge scores.

## CPU smoke tests

```powershell
python -m pytest tests\test_instance_ct_training.py tests\test_prepare_instance_2022.py -q
```

The tests create synthetic data and verify a CPU training step, checkpoint reload, full
volume inference, metric calculation, and patient-space NIfTI output. They do not validate
the model on real patients or substitute for the authorized challenge data.

## Current status and limitations

The workspace audit found no INSTANCE scans or masks. Therefore no real-data training,
checkpoint, validation result, or prediction is available yet. Run the documented
preparation and training commands only after obtaining the authorized paired cases and
verifying their HU provenance and subject IDs. The 30 unlabelled evaluation cases and the
challenge test set are not used for supervised training or evaluation here.

The model is limited to the challenge's binary ICH mask and preprocessing contract. It
does not detect tumours, other intracranial abnormalities, or CT findings outside that
label; it is not clinically validated and must not be presented as a diagnostic system.
