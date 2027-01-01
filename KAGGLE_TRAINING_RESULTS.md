# Kaggle MSD 3D tumour training

The trained checkpoint is `.runtime/kaggle-msd-training/brats_msd_expanded.pt`.
Its configuration and training history are alongside it. It is a research
checkpoint for MRI tumour segmentation using T1, T1ce, T2 and FLAIR. It does
not provide CT, X-ray or brain anatomy segmentation.

## Data and method

The [Kaggle mirror](https://www.kaggle.com/datasets/thisisrick25/medical-segmentation-decathlon-brain-tumour)
contains Medical Segmentation Decathlon Task01 BrainTumour release 2.0.
The included dataset metadata declares CC BY-SA 4.0. Attribution and adaptation
details are in `.runtime/kaggle-msd-96/ATTRIBUTION.txt`.
The source contains 484 labeled cases. This run used a seeded subset of 96,
with 67 training, 14 validation and 15 test subjects. Channels were reordered
and source labels 1, 2 and 3 were mapped to BraTS labels 2, 1 and 4.
The model is a MONAI 3D U-Net trained from scratch on CPU for 32 epochs using
48-cubed patches, Dice plus binary cross-entropy loss, and AdamW.
The expanded training bank contains 32 patches per training subject.
Validation uses two fixed sampled patches per validation subject. This is
biased toward foreground and does not measure full-volume performance.

The earlier 8-epoch baseline had mean full-volume test macro Dice 0.2534.
The test cases were inspected before the longer run was chosen, so subsequent
results on those same cases are exploratory. A separate external cohort is
needed for an independent assessment.

## Results

The selected 32-epoch checkpoint scored 0.5915 macro Dice on sampled
validation patches. On the 15 full-volume test cases, mean subject macro Dice
was **0.7023** and mean macro IoU was **0.5896**. Mean Dice by region was
WT **0.7843**, TC **0.6687**, and ET **0.6539**. Individual case scores
varied substantially. The full report is
`.runtime/kaggle-msd-training/expanded_heldout_full_volume_metrics.json`.
These results are exploratory and do not establish clinical performance.
The application checkpoint loader successfully loaded the model during
evaluation. A separate inference run on BRATS_370 produced a NIfTI mask and
three GLB meshes in `.runtime/kaggle-msd-training/example/scene`.
Browser rendering was not checked.

## Reproduction

From the project root, with the project Python environment installed:

```powershell
$python = ".\.venv\Scripts\python.exe"
& $python resume_kaggle_msd.py
& $python prepare_kaggle_msd.py --archive .runtime/kaggle/datasets/thisisrick25/medical-segmentation-decathlon-brain-tumour/1.archive --output .runtime/kaggle-msd-96 --cases 96
& $python expand_msd_patch_bank.py --manifest .runtime/kaggle-msd-96/manifest.jsonl --data-root .runtime/kaggle-msd-96 --source .runtime/kaggle-msd-96/patch-bank --output .runtime/kaggle-msd-96/patch-bank-expanded --patches 32
& $python mmap_msd_patch_bank.py --manifest .runtime/kaggle-msd-96/manifest.jsonl --bank .runtime/kaggle-msd-96/patch-bank-expanded
$env:OMP_NUM_THREADS = "4"
$env:MKL_NUM_THREADS = "4"
& $python train_brats_3d.py --manifest .runtime/kaggle-msd-96/manifest.jsonl --data-root .runtime/kaggle-msd-96 --patch-bank .runtime/kaggle-msd-96/patch-bank-expanded --output .runtime/kaggle-msd-training/brats_msd_expanded.pt --epochs 32 --batch-size 1 --patch-size 48 48 48 --patches-per-volume 1 --workers 0 --cpu --val-interval 8 --learning-rate 0.0003
& $python evaluate_brats_3d.py --manifest .runtime/kaggle-msd-96/manifest.jsonl --data-root .runtime/kaggle-msd-96 --checkpoint .runtime/kaggle-msd-training/brats_msd_expanded.pt --output .runtime/kaggle-msd-training/expanded_heldout_full_volume_metrics.json --cpu
```

The download helper targets the specific archive version used here. The
prepared volumes and patch banks require substantial disk space. The checkpoint
is intentionally kept outside the live application's default model paths.
It is not clinically validated and must not be used for diagnosis or treatment.
