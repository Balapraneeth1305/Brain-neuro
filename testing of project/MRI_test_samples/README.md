# Website test samples

Two public Medical Segmentation Decathlon Task01 BrainTumour MRI cases, separated into four aligned NIfTI sequences. These are research examples, not clinical diagnoses.

1. Open the 3D Twin upload page.
2. Select Tumour (BraTS).
3. From ONE case folder select T1.nii.gz, T1ce.nii.gz, T2.nii.gz and FLAIR.nii.gz in their matching fields.
4. Optionally select brats-label.nii.gz in the ground-truth field for comparison. Do not upload it as an MRI sequence.
5. Run segmentation and open the 3D result.

These cases are for checking the website workflow. Their independence from model training has not been established. They cannot test CT or tumour histology classification.

Source: Medical Segmentation Decathlon, Task01 BrainTumour (BraTS). https://medicaldecathlon.com/
Dataset license: CC BY-SA 4.0 https://creativecommons.org/licenses/by-sa/4.0/
Adaptation: separated the original four-channel image and remapped the label to BraTS 0/1/2/4. Citation: Antonelli et al., The Medical Segmentation Decathlon, Nature Communications (2022), https://doi.org/10.1038/s41467-022-30695-9
