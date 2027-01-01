"""Start the local API and frontend. Press Ctrl+C to stop both."""

import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def main() -> int:
    env = os.environ.copy()
    env["VITE_API_URL"] = ""
    env["VITE_DEV_PROXY_TARGET"] = "http://127.0.0.1:8000"
    children = []
    try:
        children.append(subprocess.Popen(
            [sys.executable, "-m", "uvicorn", "app:app", "--host", "127.0.0.1", "--port", "8000"],
            cwd=ROOT,
        ))
        children.append(subprocess.Popen(
            ["node", "node_modules/vite/bin/vite.js", "--host", "127.0.0.1", "--port", "8080", "--strictPort"],
            cwd=ROOT / "frontend", env=env,
        ))
        print("Frontend: http://127.0.0.1:8080/ | API: http://127.0.0.1:8000/health", flush=True)
        while all(child.poll() is None for child in children):
            time.sleep(1)
        return next((child.returncode for child in children if child.returncode), 0)
    except KeyboardInterrupt:
        return 0
    finally:
        for child in children:
            if child.poll() is None:
                child.terminate()
        for child in children:
            try:
                child.wait(timeout=10)
            except subprocess.TimeoutExpired:
                child.kill()
                child.wait()


if __name__ == "__main__":
    raise SystemExit(main())
