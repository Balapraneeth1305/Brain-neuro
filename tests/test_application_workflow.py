from pathlib import Path


ROOT = Path(__file__).resolve().parent.parent


def test_application_workflow_exists_and_uses_python_311() -> None:
    workflow = (ROOT / ".github" / "workflows" / "application-tests.yml")
    assert workflow.is_file()
    text = workflow.read_text(encoding="utf-8")
    assert 'python-version: "3.11"' in text
    assert "python -m pytest -q" in text
    assert "python -m alembic upgrade head" in text
    assert "python -m alembic downgrade base" in text


def test_application_workflow_runs_frontend_checks_and_lockfile() -> None:
    workflow = (ROOT / ".github" / "workflows" / "application-tests.yml").read_text(encoding="utf-8")
    assert "npm ci" in workflow
    assert "npm test" in workflow
    assert "npx tsc -b" in workflow
    assert "npm run lint" in workflow
    assert "npm run build" in workflow
    assert "frontend/package-lock.json" in workflow


def test_application_workflow_is_synthetic_and_temporary() -> None:
    workflow = (ROOT / ".github" / "workflows" / "application-tests.yml").read_text(encoding="utf-8")
    assert "synthetic" in workflow.lower()
    assert "temporary" in workflow.lower()
    assert "postgres:16-alpine" in workflow
    assert "DATABASE_URL: sqlite://" in workflow
    assert "private model checkpoints" in workflow or "No patient scans" in workflow
