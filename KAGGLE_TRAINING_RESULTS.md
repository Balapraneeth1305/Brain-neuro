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
validation patches. On the 15 full-volume test cases, the initial raw
probability evaluation (threshold 0.5, independent region maps without
hierarchy post-processing) had mean subject macro Dice **0.7023** and mean
macro IoU **0.5896**. Mean Dice by region was WT **0.7843**, TC **0.6687**,
and ET **0.6539**. The full baseline report is
`.runtime/kaggle-msd-training/expanded_heldout_full_volume_metrics.json`.

### Validation-selected post-processing

Thresholds, component filtering, hole filling, and hierarchy handling were
selected only on the 14-subject validation split using cached raw validation
probabilities (`.runtime/kaggle-msd-training/validation_probs`), never on the
test split. The selected configuration in `tumor_postprocessing.json` is:

- per-region thresholds: WT 0.55, TC 0.40, ET 0.50;
- intersection hierarchy (TC restricted to WT, ET restricted to TC);
- connected components under 100 voxels removed for WT and TC;
- hole filling enabled for WT and TC.

On validation, this configuration changed mean subject macro Dice from
0.7386 to 0.7508, macro IoU from 0.6229 to 0.6362, and macro HD95 from
27.58 mm to 20.63 mm (improving 11 of 14 subjects). The same configuration
was then evaluated once on the held-out 15-subject test split using the shared
serving post-processing path:

| Metric | Baseline raw 0.5 | Validation-selected post-processing |
| --- | ---: | ---: |
| Mean subject macro Dice | 0.7023 | **0.7206** |
| Mean subject macro IoU | 0.5896 | **0.6102** |
| Mean subject macro HD95 | 37.28 mm | **29.01 mm** |
| WT Dice / IoU / HD95 | 0.7843 / 0.6735 / 40.29 mm | **0.7936 / 0.6834 / 36.72 mm** |
| TC Dice / IoU / HD95 | 0.6687 / 0.5505 / 33.21 mm | **0.7074 / 0.5920 / 30.82 mm** |
| ET Dice / IoU / HD95 | 0.6539 / 0.5449 / 38.33 mm | **0.6609 / 0.5552 / 19.49 mm** |

Individual test case macro Dice improved on 12 of 15 subjects. The ET-heavy
weak cases remained weak (BRATS_218 improved 0.3525 to 0.4093; BRATS_012
improved 0.1288 to 0.1511). The post-processed held-out report is
`.runtime/kaggle-msd-training/expanded_heldout_full_volume_metrics_postprocessed.json`.
These results are exploratory, use the same previously inspected test cases,
and do not establish clinical performance. CPU-only compute prevented
retraining; no claim of model-architecture or training improvement is made.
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
& $python evaluate_brats_3d.py --manifest .runtime/kaggle-msd-96/manifest.jsonl --data-root .runtime/kaggle-msd-96 --checkpoint .runtime/kaggle-msd-training/brats_msd_expanded.pt --split test --postprocessing-config tumor_postprocessing.json --probability-cache-dir .runtime/kaggle-msd-training/test_probs --output .runtime/kaggle-msd-training/expanded_heldout_full_volume_metrics_postprocessed.json --cpu
```

Validation tuning uses `--split validation` with a separate probability cache
directory; inspect `.runtime/val_tune.log` and `.runtime/val_tune_top.json`
for the recorded validation sweep. Do not tune thresholds on the test split.

The download helper targets the specific archive version used here. The
prepared volumes and patch banks require substantial disk space. The checkpoint
is intentionally kept outside the live application's default model paths.
It is not clinically validated and must not be used for diagnosis or treatment.
