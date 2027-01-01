"""Verify backend dependencies can be imported in a clean Python 3.11 environment."""

from __future__ import annotations

import argparse
import importlib
import platform
import shutil
import subprocess
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parent


def run(command: list[str], *, dry_run: bool = False) -> subprocess.CompletedProcess[str]:
    print("+", " ".join(command))
    if dry_run:
        return subprocess.CompletedProcess(command, 0, "", "")
    return subprocess.run(command, cwd=ROOT, text=True, capture_output=True)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--venv", type=Path, default=ROOT / ".venv-clean")
    parser.add_argument(
        "--requirements",
        type=Path,
        default=ROOT / "requirements-test.txt",
        help="Requirements file to install.",
    )
    parser.add_argument("--skip-install", action="store_true")
    args = parser.parse_args()

    if sys.version_info[:2] != (3, 11):
        parser.error(
            "Run this verification with Python 3.11. "
            f"Current interpreter is {platform.python_version()}."
        )

    if not args.requirements.is_absolute():
        args.requirements = ROOT / args.requirements
    if not args.requirements.is_file():
        parser.error(f"Requirements file does not exist: {args.requirements}")

    if args.venv.exists():
        shutil.rmtree(args.venv)
    create = run([sys.executable, "-m", "venv", str(args.venv)])
    if create.returncode != 0:
        print(create.stdout)
        print(create.stderr)
        return create.returncode

    python = args.venv / ("Scripts/python.exe" if sys.platform == "win32" else "bin/python")
    if not args.skip_install:
        pip = run(
            [
                str(python),
                "-m",
                "pip",
                "install",
                "--disable-pip-version-check",
                "--upgrade",
                "pip",
                "setuptools",
                "wheel",
            ]
        )
        if pip.returncode != 0:
            print(pip.stdout)
            print(pip.stderr)
            return pip.returncode

        install = run(
            [
                str(python),
                "-m",
                "pip",
                "install",
                "--disable-pip-version-check",
                "-r",
                str(args.requirements),
            ]
        )
        if install.returncode != 0:
            print(install.stdout)
            print(install.stderr)
            return install.returncode

    imports = (
        "fastapi",
        "uvicorn",
        "multipart",
        "torch",
        "monai",
        "scipy",
        "skimage",
        "h5py",
        "numpy",
        "nibabel",
        "PIL",
        "sqlalchemy",
        "psycopg",
        "alembic",
        "slowapi",
        "dotenv",
        "sentry_sdk",
        "pytest",
    )
    check = run(
        [
            str(python),
            "-c",
            (
                "import platform, importlib, torch; "
                "modules=" + repr(imports) + "; "
                "[importlib.import_module(name) for name in modules]; "
                "print(platform.python_version()); "
                "print(torch.__version__)"
            ),
        ]
    )
    print(check.stdout)
    print(check.stderr)
    return check.returncode


if __name__ == "__main__":
    raise SystemExit(main())
