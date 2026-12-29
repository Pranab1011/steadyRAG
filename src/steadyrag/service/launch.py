"""Start and stop the API as a background process, for the notebook and the stage 11–12 tests.

    from steadyrag.service import launch
    api = launch.start({"STEADYRAG_QDRANT_URL": "http://localhost:6333", ...}, log_path="api.log")
    ...
    launch.stop(api)
"""

import os
import subprocess
import sys
import time
import urllib.request


def ready(base_url: str) -> bool:
    try:
        with urllib.request.urlopen(f"{base_url}/health", timeout=2) as response:
            return response.status == 200
    except OSError:
        return False


def start(env: dict, port: int = 8000, log_path: str = "api.log", timeout_s: int = 900) -> subprocess.Popen:
    """Run `python -m steadyrag.service` with these environment variables; wait until /health answers."""
    base_url = f"http://127.0.0.1:{port}"
    if ready(base_url):
        raise RuntimeError(f"something already answers on {base_url}; stop it first")
    log = open(log_path, "a")
    process = subprocess.Popen([sys.executable, "-m", "steadyrag.service"], env={**os.environ, **env, "PORT": str(port)},
                               stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT)
    started = time.time()
    while time.time() - started < timeout_s:
        if process.poll() is not None:
            raise RuntimeError(f"the API exited with code {process.returncode}; see {log_path}")
        if ready(base_url):
            print(f"API ready at {base_url} after {time.time() - started:.0f} s (log: {log_path})")
            return process
        time.sleep(2)
    process.kill()
    raise RuntimeError(f"the API did not answer within {timeout_s} s; see {log_path}")


def stop(process: subprocess.Popen | None) -> None:
    if process and process.poll() is None:
        process.terminate()
        try:
            process.wait(timeout=60)
        except subprocess.TimeoutExpired:
            process.kill()
