# 3D tumour training pilot

## Result

A real, limited CPU training run completed. The checkpoint is at
`.runtime/msd-pilot-training/brats_3d_pilot.pt`. The application successfully
loaded it in a separate process. It has **not** been enabled in the live app.
Its poor results make it unsuitable for meaningful anomaly detection.

## Data and attribution

The pilot uses eight cases from [Medical Segmentation Decathlon Task01 BrainTumour](https://medicaldecathlon.com/).
The archive's `dataset.json` declares CC BY-SA 4.0. Retain attribution and
applicable share-alike terms when sharing adaptations. Cite Antonelli et al.,
*The Medical Segmentation Decathlon*, Nature Communications (2022),
[doi:10.1038/s41467-022-30695-9](https://doi.org/10.1038/s41467-022-30695-9).

The explicit `prepare_msd_subset.py` utility separates FLAIR, T1w, T1gd and T2w
and remaps MSD labels 1 (edema), 2 (non-enhancing tumour), 3 (enhancing tumour)
to the project's 2, 1 and 4 respectively. It preserves the source geometry and
millimeter units. Attribution is also saved beside the downloaded data.
The subset is 6 training, 1 validation and 1 held-out test subject.

## Training and checks

- Python 3.11, PyTorch 2.6 CPU, MONAI 1.4. No CUDA device was available.
- One epoch, one 48 × 48 × 48 patch per training subject, batch size 1.
- Validation macro Dice **0.0293**, macro IoU **0.0151**.
- Held-out Dice WT **0.0338**, TC **0.0276**, ET **0.0011**.
- Held-out inference generated a NIfTI mask and three GLB meshes under
  `.runtime/msd-pilot-training/heldout-scene`. The source-space affine matched.
- The checkpoint loaded through the application's tumour model loader with
  the expected four modalities and WT/TC/ET outputs.

The model severely oversegments. These numbers demonstrate execution only,
and one held-out case cannot establish generalization. Browser rendering of
the generated scene was not verified. No anatomical checkpoint was trained
because a compatible authorized anatomical-label cohort was unavailable.

## Reproduce the pilot

From the project root, using `requirements-brats3d.txt` dependencies:

```powershell
.\.venv\Scripts\python.exe prepare_msd_subset.py --output .runtime/msd-pilot --cases 8
.\.venv\Scripts\python.exe prepare_datasets.py --manifest .runtime/msd-pilot/manifest.jsonl --input-root .runtime/msd-pilot --output-root .runtime/msd-prepared-mm --seed 42
.\.venv\Scripts\python.exe train_brats_3d.py --manifest .runtime/msd-prepared-mm/manifest.jsonl --data-root .runtime/msd-prepared-mm --output .runtime/msd-pilot-training/brats_3d_pilot.pt --epochs 1 --batch-size 1 --patch-size 48 48 48 --patches-per-volume 1 --workers 0 --cpu --val-interval 1
```

Preparation explicitly downloads public benchmark cases and requires network
access. The preparation output directory must be new. The full archive is
7.6 GB; the utility selects ranges for the pilot, though indexing can take time.
For a useful research model, use a much larger authorized cohort, more training,
appropriate GPU resources and independent evaluation. Keep this pilot out of
the application's default checkpoint paths.
