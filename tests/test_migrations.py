import os
import subprocess
import sys
import uuid
from pathlib import Path

import pytest
import sqlalchemy as sa
from sqlalchemy import inspect, text


ROOT = Path(__file__).resolve().parent.parent


def _run_alembic(database_url: str, *arguments: str) -> subprocess.CompletedProcess[str]:
    environment = os.environ.copy()
    environment["DATABASE_URL"] = database_url
    return subprocess.run(
        [sys.executable, "-m", "alembic", *arguments],
        cwd=ROOT,
        env=environment,
        capture_output=True,
        text=True,
        check=False,
    )


def test_alembic_upgrade_head_on_fresh_sqlite(tmp_path: Path) -> None:
    database_path = tmp_path / "fresh_migration.db"
    database_url = f"sqlite:///{database_path.as_posix()}"

    upgrade = _run_alembic(database_url, "upgrade", "head")
    assert upgrade.returncode == 0, upgrade.stderr

    engine = sa.create_engine(database_url)
    try:
        inspector = inspect(engine)
        tables = set(inspector.get_table_names())
        assert {"api_keys", "analyses", "analysis_slices", "volumetric_analyses"} <= tables

        analysis_json_columns = {
            column["name"]: column["type"]
            for column in inspector.get_columns("analyses")
            if column["name"] in {"volume_breakdown", "dice", "tumor_centroid"}
        }
        assert set(analysis_json_columns) == {"volume_breakdown", "dice", "tumor_centroid"}
        assert all(isinstance(column_type, sa.JSON) for column_type in analysis_json_columns.values())

        volumetric_json_columns = {
            column["name"]: column["type"]
            for column in inspector.get_columns("volumetric_analyses")
            if column["name"] in {
                "modalities_info",
                "geometry",
                "staged_files",
                "tumor_results",
                "anatomy_results",
                "metrics",
                "artifacts",
                "model_versions",
                "warnings",
            }
        }
        assert len(volumetric_json_columns) == 9
        assert all(isinstance(column_type, sa.JSON) for column_type in volumetric_json_columns.values())

        analysis_columns = {
            column["name"]: column["type"]
            for column in inspector.get_columns("analyses")
        }
        assert "measurement_type" in analysis_columns
        assert "physical_measurements_available" in analysis_columns

        volumetric_columns = {
            column["name"]: column["type"]
            for column in inspector.get_columns("volumetric_analyses")
        }
        assert "worker_id" in volumetric_columns
        assert "lease_expires_at" in volumetric_columns
        assert isinstance(volumetric_columns["worker_id"], sa.String)
        assert isinstance(volumetric_columns["lease_expires_at"], sa.DateTime)

        with engine.begin() as connection:
            key_id = uuid.uuid4()
            connection.execute(
                text(
                    "INSERT INTO api_keys "
                    "(id, name, key_hash, is_active) "
                    "VALUES (:id, :name, :key_hash, :is_active)"
                ),
                {
                    "id": str(key_id),
                    "name": "migration-test",
                    "key_hash": "a" * 64,
                    "is_active": True,
                },
            )
            connection.execute(
                text(
                    "INSERT INTO volumetric_analyses "
                    "(id, api_key_id, patient_ref, task, status, modalities_info, geometry, "
                    "staged_files, tumor_results, anatomy_results, metrics, artifacts, "
                    "model_versions, warnings) "
                    "VALUES (:id, :api_key_id, NULL, 'tumor', 'completed', "
                    ":modalities_info, :geometry, :staged_files, :tumor_results, "
                    "NULL, :metrics, :artifacts, :model_versions, :warnings)"
                ),
                {
                    "id": str(uuid.uuid4()),
                    "api_key_id": str(key_id),
                    "modalities_info": '{"provided":["T1"],"missing":[]}',
                    "geometry": '{"shape_xyz":[8,8,8]}',
                    "staged_files": "{}",
                    "tumor_results": '{"tumor_detected":true}',
                    "metrics": '{"dice":0.75}',
                    "artifacts": "{}",
                    "model_versions": '{"tumor":"test"}',
                    "warnings": '["test warning"]',
                },
            )
    finally:
        engine.dispose()

    current = _run_alembic(database_url, "current")
    assert current.returncode == 0, current.stderr
    assert "20261225_0005" in current.stdout

    downgrade = _run_alembic(database_url, "downgrade", "base")
    assert downgrade.returncode == 0, downgrade.stderr


def test_models_use_postgresql_variant_and_sqlite_compatible_json() -> None:
    from models import JSON_DOCUMENT

    assert isinstance(JSON_DOCUMENT, sa.JSON)
    variants = getattr(JSON_DOCUMENT, "_variant_mapping", {})
    assert "postgresql" in variants
    assert isinstance(variants["postgresql"], sa.JSON)


@pytest.mark.skipif(
    not (
        os.getenv("TEST_POSTGRESQL_URL")
        or os.getenv("TEST_DATABASE_URL")
        or os.getenv("POSTGRES_TEST_DATABASE_URL")
    ),
    reason="Set TEST_POSTGRESQL_URL, TEST_DATABASE_URL, or POSTGRES_TEST_DATABASE_URL for PostgreSQL migration tests.",
)
def test_alembic_upgrade_head_on_postgresql() -> None:
    database_url = (
        os.getenv("TEST_POSTGRESQL_URL")
        or os.getenv("TEST_DATABASE_URL")
        or os.getenv("POSTGRES_TEST_DATABASE_URL")
    )
    assert database_url

    upgrade = _run_alembic(database_url, "upgrade", "head")
    assert upgrade.returncode == 0, upgrade.stderr

    engine = sa.create_engine(database_url)
    try:
        inspector = inspect(engine)
        tables = set(inspector.get_table_names())
        assert {"api_keys", "analyses", "analysis_slices", "volumetric_analyses"} <= tables

        analysis_types = {
            column["name"]: type(column["type"]).__name__
            for column in inspector.get_columns("analyses")
            if column["name"] in {"volume_breakdown", "dice", "tumor_centroid"}
        }
        assert set(analysis_types) == {"volume_breakdown", "dice", "tumor_centroid"}

        volumetric_types = {
            column["name"]: type(column["type"]).__name__
            for column in inspector.get_columns("volumetric_analyses")
            if column["name"] in {
                "modalities_info",
                "geometry",
                "staged_files",
                "tumor_results",
                "anatomy_results",
                "metrics",
                "artifacts",
                "model_versions",
                "warnings",
            }
        }
        assert len(volumetric_types) == 9
        assert all(column_type == "JSONB" for column_type in volumetric_types.values())
        assert all(column_type == "JSONB" for column_type in analysis_types.values())
    finally:
        engine.dispose()
