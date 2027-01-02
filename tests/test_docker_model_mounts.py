from pathlib import Path


ROOT = Path(__file__).resolve().parent.parent


def test_dockerfile_creates_read_only_mount_targets() -> None:
    dockerfile = (ROOT / "Dockerfile").read_text(encoding="utf-8")
    assert "/var/lib/neurotwin/models" in dockerfile
    assert "/var/lib/neurotwin/analyses" in dockerfile
    assert "tumor_postprocessing.json" in dockerfile
    assert "model_readiness.py" in dockerfile


def test_compose_mounts_external_model_directory_read_only() -> None:
    compose = (ROOT / "docker-compose.yml").read_text(encoding="utf-8")

    assert "${MODEL_HOST_DIR:-./models}:/var/lib/neurotwin/models:ro" in compose
    assert "MODEL_3D_PATH: /var/lib/neurotwin/models/${MODEL_3D_FILENAME:-brats_3d_unet.pt}" in compose
    assert "MODEL_ANATOMY_PATH: /var/lib/neurotwin/models/${MODEL_ANATOMY_FILENAME:-anatomical_unet.pt}" in compose
    assert "best_unet_brats.pt" not in "\n".join(
        line for line in compose.splitlines()
        if "MODEL_3D_PATH" in line or "MODEL_ANATOMY_PATH" in line
    )


def test_compose_uses_separate_3d_checkpoint_variables() -> None:
    env_example = (ROOT / ".env.example").read_text(encoding="utf-8")

    assert "MODEL_HOST_DIR=./models" in env_example
    assert "MODEL_3D_FILENAME=brats_3d_unet.pt" in env_example
    assert "MODEL_ANATOMY_FILENAME=anatomical_unet.pt" in env_example
    assert "MODEL_3D_PATH=" not in env_example
    assert "MODEL_ANATOMY_PATH=" not in env_example


def test_model_availability_reports_configured_path_and_reason(tmp_path: Path, monkeypatch) -> None:
    import segmentation_service

    tumor_path = tmp_path / "missing_tumor.pt"
    anatomy_path = tmp_path / "missing_anatomy.pt"
    monkeypatch.setattr(segmentation_service, "MODEL_TUMOR_PATH", tumor_path)
    monkeypatch.setattr(segmentation_service, "MODEL_ANATOMY_PATH", anatomy_path)
    monkeypatch.setattr(segmentation_service, "MODEL_TUMOR_VERSION", "tumor-version")
    monkeypatch.setattr(segmentation_service, "MODEL_ANATOMY_VERSION", "anatomy-version")

    availability = segmentation_service.get_model_availability()

    assert availability["tumor_3d"]["available"] is False
    assert str(tumor_path) in availability["tumor_3d"]["configured_path"]
    assert "MODEL_3D_PATH" in availability["tumor_3d"]["unavailable_reason"]
    assert availability["anatomy_3d"]["available"] is False
    assert str(anatomy_path) in availability["anatomy_3d"]["configured_path"]
    assert "MODEL_ANATOMY_PATH" in availability["anatomy_3d"]["unavailable_reason"]
    assert availability["ich_ct"]["available"] is False
    assert str(segmentation_service.MODEL_ICH_PATH) == availability["ich_ct"]["configured_path"]
    assert "MODEL_ICH_PATH" in availability["ich_ct"]["unavailable_reason"]
    assert "INSTANCE" in availability["ich_ct"]["status_message"]
    assert availability["tumor_3d"]["required_modalities"] == ["T1", "T1ce", "T2", "FLAIR"]
    assert availability["anatomy_3d"]["required_modalities"] == ["T1"]
    assert availability["ich_ct"]["required_modalities"] == ["CT"]
