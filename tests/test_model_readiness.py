"""Tests for truthful model/data readiness reporting."""

from __future__ import annotations

from pathlib import Path

from model_readiness import build_readiness_report, format_readiness_text


def test_readiness_reports_missing_checkpoints_and_data_blockers(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.delenv("MODEL_3D_PATH", raising=False)
    monkeypatch.delenv("MODEL_ANATOMY_PATH", raising=False)
    monkeypatch.delenv("MODEL_ICH_PATH", raising=False)
    monkeypatch.delenv("INSTANCE_2022_ROOT", raising=False)
    monkeypatch.delenv("MODEL_3D_VERSION", raising=False)
    monkeypatch.delenv("MODEL_ANATOMY_VERSION", raising=False)
    monkeypatch.delenv("MODEL_ICH_VERSION", raising=False)

    report = build_readiness_report(
        project_root=tmp_path,
        tumor_checkpoint=tmp_path / "missing_tumor.pt",
        anatomy_checkpoint=tmp_path / "missing_anatomy.pt",
        ich_checkpoint=tmp_path / "missing_ich.pt",
        instance_root=tmp_path / "instance",
        template_path=tmp_path / "missing_template.nii.gz",
        template_mask_path=tmp_path / "missing_mask.nii.gz",
        atlas_label_map_path=tmp_path / "missing_atlas.nii",
        tumor_evaluation_report=tmp_path / "missing_metrics.json",
    )

    assert report["models"]["tumor_3d"]["available"] is False
    assert "MODEL_3D_PATH" in " ".join(report["models"]["tumor_3d"]["blockers"])
    assert report["models"]["anatomy_3d"]["available"] is False
    assert report["models"]["anatomy_3d"]["ready_for_training"] is False
    assert any("multi-subject" in item for item in report["models"]["anatomy_3d"]["training_blockers"])
    assert report["models"]["ich_ct"]["available"] is False
    assert report["models"]["ich_ct"]["requires_hu_confirmation"] is True
    assert report["models"]["ich_ct"]["dataset"]["ready_for_preparation"] is False
    assert report["task_policy"]["ct_tumour"].startswith("Unsupported")
    text = format_readiness_text(report)
    assert "available=False" in text
    assert "ich_ct" in text


def test_readiness_detects_present_checkpoint_and_paired_instance_data(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.delenv("MODEL_3D_PATH", raising=False)
    monkeypatch.delenv("MODEL_ANATOMY_PATH", raising=False)
    monkeypatch.delenv("MODEL_ICH_PATH", raising=False)

    tumor = tmp_path / "tumor.pt"
    tumor.write_bytes(b"research checkpoint placeholder")
    instance = tmp_path / "instance"
    (instance / "train" / "data").mkdir(parents=True)
    (instance / "train" / "label").mkdir(parents=True)
    for case_id in ("001", "002"):
        (instance / "train" / "data" / f"{case_id}.nii.gz").write_bytes(b"ct")
        (instance / "train" / "label" / f"{case_id}.nii.gz").write_bytes(b"label")

    report = build_readiness_report(
        project_root=tmp_path,
        tumor_checkpoint=tumor,
        anatomy_checkpoint=tmp_path / "missing_anatomy.pt",
        ich_checkpoint=tmp_path / "missing_ich.pt",
        instance_root=instance,
        template_path=tmp_path / "template.nii.gz",
        template_mask_path=tmp_path / "mask.nii.gz",
        atlas_label_map_path=tmp_path / "atlas.nii",
        tumor_evaluation_report=tmp_path / "metrics.json",
    )

    assert report["models"]["tumor_3d"]["available"] is True
    assert report["models"]["tumor_3d"]["configured_path"] == str(tumor)
    dataset = report["models"]["ich_ct"]["dataset"]
    assert dataset["paired_training_cases"] == 2
    assert dataset["ready_for_preparation"] is True
    # Checkpoint still missing, so inference remains unavailable.
    assert report["models"]["ich_ct"]["ready_for_inference"] is False
