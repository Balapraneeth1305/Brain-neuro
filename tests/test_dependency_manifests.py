from pathlib import Path


ROOT = Path(__file__).resolve().parent.parent


def _requirements(path: Path) -> list[str]:
    lines = []
    for line in path.read_text(encoding="utf-8").splitlines():
        stripped = line.strip()
        if stripped and not stripped.startswith("#") and not stripped.startswith("--"):
            lines.append(stripped)
    return lines


def test_main_backend_requirements_are_exactly_pinned() -> None:
    requirements = _requirements(ROOT / "requirements.txt")
    assert requirements
    for requirement in requirements:
        assert "==" in requirement, f"Unpinned backend dependency: {requirement}"
    assert any(requirement.startswith("torch==") for requirement in requirements)
    assert any(requirement == "torch==2.6.0+cpu" for requirement in requirements)


def test_optional_and_training_requirements_are_separate() -> None:
    backend = _requirements(ROOT / "requirements.txt")
    anatomy = _requirements(ROOT / "requirements-anatomical.txt")
    brats = _requirements(ROOT / "requirements-brats3d.txt")
    dicom = _requirements(ROOT / "requirements-dicom.txt")

    assert all("==" in requirement for requirement in anatomy)
    assert all("==" in requirement for requirement in brats)
    assert all("==" in requirement for requirement in dicom)
    # Brain context registration uses SimpleITK at runtime.
    assert any(requirement.lower().startswith("simpleitk") for requirement in backend)
    assert any(requirement.lower().startswith("simpleitk") for requirement in dicom)


def test_test_requirements_include_backend_and_pinned_pytest() -> None:
    test_requirements = (ROOT / "requirements-test.txt").read_text(encoding="utf-8")
    assert "-r requirements.txt" in test_requirements
    assert "pytest==8.3.5" in test_requirements


def test_python_version_is_3_11_and_frontend_lockfile_is_preserved() -> None:
    assert (ROOT / ".python-version").read_text(encoding="utf-8").strip() == "3.11"
    assert (ROOT / "frontend" / "package-lock.json").is_file()


def test_docker_installs_the_pinned_backend_manifest_directly() -> None:
    dockerfile = (ROOT / "Dockerfile").read_text(encoding="utf-8")
    assert "pip install --no-cache-dir -r requirements.txt" in dockerfile
    assert "--index-url https://download.pytorch.org/whl/cpu torch" not in dockerfile
