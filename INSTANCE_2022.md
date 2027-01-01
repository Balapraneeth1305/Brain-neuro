# INSTANCE 2022

<div align="center">
    <a href="https://github.com/openmedlab/"><img width="700px" height="auto" src="appendix/INSTANCE_2022_0.webp"></a>
</div>
<p style="text-align:center;font-size:10px;"><em></em></p>

## Dataset Information

**INSTANCE 2022** (**IN**tracranial Hemorrhage **S**egmen**TA**tion **C**halleng**E**) is a brain CT dataset for the segmentation of intracranial hemorrhage (ICH) and is a challenge at MICCAI 2022. Intracranial hemorrhage (ICH) is a severe brain condition and a major cause of stroke. Non-contrast head computed tomography (NCCT) is the primary imaging method for diagnosing ICH, and estimation of hematoma volume is crucial for the prognosis and treatment decisions for ICH patients. The dataset includes a training set of 100 cases with ground truth labels and a validation set of 30 cases without ground truth labels for participants to use, which can be validated online via the official website submission. Additionally, a test set of 70 cases is used for the final evaluation and ranking.

## Dataset Meta Information

| Dimensions | Modality | Task Type | Anatomical Structures | Anatomical Area | Number of Categories | Data Volume                                       | File Format |
|------------|----------|-----------|-----------------------|-----------------|----------------------|---------------------------------------------------|-------------|
| 3D         | CT       | Segmentation | Cerebral hemorrhage   | Head            | 1                    | 100 for training, 30 for validation, 70 for test. | .nii.gz     |

Number of 2D slices: 2,993 (based on the calculation of 100 training cases).

### Resolution Details

| Dataset Statistics | spacing (mm)    | size            |
|--------------------|-----------------|-----------------|
| min                | (0.37, 0.37, 4.4)              | (430, 512, 24)     |
| median             | (0.45, 0.45, 5.0)          | (512, 512, 29) |
| max                | (0.60, 0.60, 10.0)             | (512, 560, 40) |

## Label Information Statistics

| Segmentation Class | ICH (Intracranial Hemorrhage) |
|--------------------|-------------------------------|
| Case Count         | 100                           |
| Detection Rate     | 100%                          |
| Min Volume (cm³)   | 0.2                           |
| Median Volume (cm³)| 11.46                         |
| Max Volume (cm³)   | 155.11                        |

## Visualization

<div align="center">
    <a href="https://github.com/openmedlab/"><img width="700px" height="auto" src="appendix/INSTANCE_2022_1.webp"></a>
</div>
<p style="text-align:center;font-size:10px;"><em> Official paper visualizations for five different types of ICH.</em></p>

<div align="center">
    <a href="https://github.com/openmedlab/"><img width="700px" height="auto" src="appendix/INSTANCE_2022_2.webp"></a>
</div>
<p style="text-align:center;font-size:10px;"><em> ITK-SNAP Visualization.</em></p>

## File Structure

The official file structure of the INSTANCE 2022 dataset includes two main folders: `train` and `evaluation`. The `train/data/` and `train/label/` folders respectively contain the training data with ground truth labels and corresponding labels, ranging from 001.nii.gz to 100.nii.gz. The `evaluation/` folder contains the validation data without ground truth labels, ranging from 101.nii.gz to 130.nii.gz.

``` 
INSTANCE 2022
│
├── train
│   ├── data
│   │   ├── 001.nii.gz
│   │   ├── 002.nii.gz
│   │   └── ...
│   │
│   ├── label
│       ├── 001.nii.gz
│       ├── 002.nii.gz
│       └── ...
│
├── evaluation
    ├── 101.nii.gz
    ├── 102.nii.gz
    └── ...
```

## Reproducible CT Preprocessing

`prepare_instance_2022.py` is a separate CT-only preprocessing path. It pairs files by
case ID from `train/data/` and `train/label/`, accepts the documented official training IDs
001–100, and fails on missing, duplicate, or mismatched pairs. It never adds the unlabelled
`evaluation/` cases (101–130) to a supervised manifest. The generated validation split is
an internal split of labelled official training cases, not the challenge's online validation
set. Challenge case IDs are used as subject keys; verify from the release metadata that each
case represents a distinct subject before treating the split as subject-disjoint. The
challenge test set is not used.

The pipeline requires NIfTI spatial units of millimeters and matching 3D image/mask shape
and affine. NIfTI has no field that proves values are Hounsfield units, so first verify the
current release's intensity convention and conversion metadata. The pipeline applies the
NIfTI proxy slope/intercept, verifies the result matches those stored values, checks a
broad plausible HU range, and still requires the explicit `--confirm-hu` operator
attestation. This check is not independent proof of HU provenance.

Images are resampled with linear interpolation to 0.45 × 0.45 × 5.0 mm (the dataset's
documented median spacing); masks use nearest-neighbour interpolation and remain binary
with values 0 (background) and 1 (ICH). This fixed grid can upsample cases whose native
slice spacing exceeds 5 mm; it does not add physical resolution. Each case's source shape,
affine, orientation, spacing, and effective intensity scaling are saved in its metadata.
`restore_instance_mask_to_source` maps a binary prediction back to the original CT grid.
CT preprocessing uses a brain window (center 40 HU, width 80 HU; range 0–80 HU), clipped
and linearly normalized to [0, 1]. This is a research preprocessing choice, not a
clinically validated setting. No MRI normalization or MRI-trained model is used.

Review the current challenge download agreement before processing or distributing any
derived data. `--confirm-challenge-terms` records that the operator reviewed the terms;
it does not grant permission to use or redistribute the data.

From the repository root, with the project Python environment active:

```powershell
python prepare_instance_2022.py `
  --dataset-root "D:\datasets\INSTANCE_2022" `
  --output-root "D:\prepared\INSTANCE_2022" `
  --confirm-hu `
  --confirm-challenge-terms
```

The command writes `manifest.jsonl`, `train.jsonl`, `validation.jsonl`, and
`preparation.json`, alongside preprocessed images, masks, and per-case geometry/scaling
metadata. The default split is 80% train / 20% internal validation with seed 42; both are
configurable with `--validation-fraction` and `--seed`. Target spacing and window are
configurable with `--target-spacing-mm` and `--window-center-hu` /
`--window-width-hu`. The preparation report lists the excluded official evaluation IDs.
The output directory must be new and outside the source dataset directory; source data are
not modified. This stage prepares data only; it does not train or validate an ICH model.
The separate model, training, and inference workflow is documented in
[INSTANCE_CT_TRAINING.md](./INSTANCE_CT_TRAINING.md).

Synthetic pipeline tests can be run with:

```powershell
python -m pytest tests\test_prepare_instance_2022.py -q
```

## Authors and Institutions

Xiangyu Li (School of Computer Science and Technology, Harbin Institute of Technology)

Gongning Luo (School of Computer Science and Technology, Harbin Institute of Technology)

Kuanquan Wang (Director of the Perception Computing Research Center, School of Computer Science and Technology, Harbin Institute of Technology)

Jinbo Liu (Peking University Shougang Hospital)

Hongyu Wang (Peking University Shougang Hospital)

Mingwang Xu (School of Computer Science and Technology, Harbin Institute of Technology)

Xinjie Liang (School of Computer Science and Technology, Harbin Institute of Technology)

Zhenghao Song (School of Computer Science and Technology, Harbin Institute of Technology)

Haokai Chi (School of Computer Science and Technology, Harbin Institute of Technology)

Chunyue Zheng (School of Computer Science and Technology, Harbin Institute of Technology)

Xinghua Ma (School of Computer Science and Technology, Harbin Institute of Technology)

Jinwen Guo (School of Computer Science and Technology, Harbin Institute of Technology)


## Source Information

Official Website: https://instance.grand-challenge.org/

Download Link: https://instance.grand-challenge.org/Dataset/

Article Address: https://arxiv.org/abs/2301.03281, https://ieeexplore.ieee.org/document/9511297

Publication Date: April, 2022.

## Citation

``` 
@misc{li2023stateoftheart,
      title={The state-of-the-art 3D anisotropic intracranial hemorrhage segmentation on non-contrast head CT: The INSTANCE challenge}, 
      author={Xiangyu Li and Gongning Luo and Kuanquan Wang and Hongyu Wang and Jun Liu and Xinjie Liang and Jie Jiang and Zhenghao Song and Chunyue Zheng and Haokai Chi and Mingwang Xu and Yingte He and Xinghua Ma and Jingwen Guo and Yifan Liu and Chuanpu Li and Zeli Chen and Md Mahfuzur Rahman Siddiquee and Andriy Myronenko and Antoine P. Sanner and Anirban Mukhopadhyay and Ahmed E. Othman and Xingyu Zhao and Weiping Liu and Jinhuang Zhang and Xiangyuan Ma and Qinghui Liu and Bradley J. MacIntosh and Wei Liang and Moona Mazher and Abdul Qayyum and Valeriia Abramova and Xavier Lladó and Shuo Li},
      year={2023},
      eprint={2301.03281},
      archivePrefix={arXiv},
      primaryClass={eess.IV}
}
 
@ARTICLE{9511297,
  author={Li, Xiangyu and Luo, Gongning and Wang, Wei and Wang, Kuanquan and Gao, Yue and Li, Shuo},
  journal={IEEE Journal of Biomedical and Health Informatics}, 
  title={Hematoma Expansion Context Guided Intracranial Hemorrhage Segmentation and Uncertainty Estimation}, 
  year={2022},
  volume={26},
  number={3},
  pages={1140-1151},
  doi={10.1109/JBHI.2021.3103850}}
```

Original introduction article is [here](https://zhuanlan.zhihu.com/p/658740176).