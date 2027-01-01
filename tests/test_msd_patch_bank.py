import argparse

import numpy as np
import torch

from train_brats_3d import _make_bank_dataset, _validation_predictions


def test_memory_mapped_bank_rotates_by_epoch(tmp_path):
    images = np.stack([np.full((4, 16, 16, 16), v, np.float32) for v in (1, 2)])
    regions = np.stack([np.full((3, 16, 16, 16), v, np.uint8) for v in (0, 1)])
    np.save(tmp_path / "BRATS_001.images.npy", images)
    np.save(tmp_path / "BRATS_001.regions.npy", regions)
    dataset = _make_bank_dataset([{"subject_key": "BRATS_001"}], tmp_path, (16, 16, 16), 1, 42, 0)
    dataset.epoch = 1
    image, label = dataset[0]
    assert image.shape == (4, 16, 16, 16)
    assert not label.any()
    dataset.epoch = 2
    _, label = dataset[0]
    assert label.all()


def test_validation_uses_only_requested_fixed_patches(tmp_path):
    np.savez(tmp_path / "BRATS_001.npz", images=np.zeros((3, 4, 16, 16, 16), np.float32),
             regions=np.zeros((3, 3, 16, 16, 16), np.uint8))
    args = argparse.Namespace(patch_bank=tmp_path, patch_size=(16, 16, 16), validation_patches_per_subject=2)
    model = lambda x: torch.zeros((x.shape[0], 3, *x.shape[2:]))
    predictions = list(_validation_predictions(model, {"subject_key": "BRATS_001"}, args, "cpu"))
    assert len(predictions) == 2
    assert predictions[0][0].shape == (3, 16, 16, 16)
