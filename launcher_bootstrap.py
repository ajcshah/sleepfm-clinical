"""Windows local web app bootstrap for SleepFM-Clinical.

Standard library only. Creates/reuses a local .venv inside this folder,
installs inference dependencies if needed, and starts the local web GUI.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
VENV_DIR = ROOT / ".venv"
REQ_FILE = ROOT / "requirements_webapp.txt"
PROBE_CODE = (
    'import json, sys, struct; '
    'print(json.dumps({"version": list(sys.version_info[:3]), '
    '"bits": struct.calcsize("P") * 8, "executable": sys.executable}))'
)


def probe(command: list[str]):
    try:
        proc = subprocess.run(command + ["-c", PROBE_CODE], capture_output=True, text=True, timeout=20)
        if proc.returncode:
            return None, (proc.stderr or proc.stdout).strip()[-500:]
        info = json.loads(proc.stdout.strip().splitlines()[-1])
        return info, ""
    except Exception as exc:
        return None, str(exc)


def supported(info) -> bool:
    return bool(info and tuple(info["version"]) >= (3, 10) and info["bits"] == 64)


def candidate_pythons():
    yield [sys.executable]
    for ver in ("3.14", "3.13", "3.12", "3.11", "3.10", "3"):
        yield ["py", f"-{ver}"]
    for name in ("python", "python3"):
        yield [name]
    local_app = Path(os.environ.get("LOCALAPPDATA", ""))
    for ver in ("314", "313", "312", "311", "310"):
        yield [str(local_app / "Programs" / "Python" / f"Python{ver}" / "python.exe")]


def select_python():
    seen = set()
    for cmd in candidate_pythons():
        key = tuple(cmd)
        if key in seen:
            continue
        seen.add(key)
        info, _ = probe(cmd)
        if supported(info):
            print(
                f"Found Python {'.'.join(map(str, info['version']))} ({info['bits']}-bit): {info['executable']}",
                flush=True,
            )
            return info["executable"]
    return None


def main(argv=None) -> int:
    args = list(sys.argv[1:] if argv is None else argv)
    os.chdir(ROOT)

    venv_python = VENV_DIR / "Scripts" / "python.exe"
    info, err = probe([str(venv_python)]) if venv_python.exists() else (None, "Not created yet")
    if not supported(info):
        selected = select_python()
        if not selected:
            print("No working 64-bit Python 3.10+ found. Install Python from https://www.python.org/downloads/.", flush=True)
            return 1
        print(f"Creating local virtual environment at {VENV_DIR}...", flush=True)
        rc = subprocess.run([selected, "-m", "venv", str(VENV_DIR)]).returncode
        if rc:
            print("Failed to create .venv.", flush=True)
            return rc

    check_code = "import torch, numpy, scipy, pandas, h5py, mne, einops, yaml, tqdm, loguru"
    check = subprocess.run([str(venv_python), "-c", check_code], capture_output=True, text=True)
    if check.returncode != 0:
        print("Installing SleepFM-Clinical web app dependencies (first run takes a few minutes)...", flush=True)
        rc = subprocess.run([str(venv_python), "-m", "pip", "install", "--upgrade", "pip"]).returncode
        if rc:
            print("Warning: pip upgrade failed; continuing with existing pip.", flush=True)
        rc = subprocess.run([str(venv_python), "-m", "pip", "install", "-r", str(REQ_FILE)]).returncode
        if rc:
            print("Dependency installation failed. See the pip error above.", flush=True)
            return rc

    print("Launching SleepFM-Clinical Local Web App...", flush=True)
    return subprocess.run([str(venv_python), "-m", "webapp.server"] + args).returncode


if __name__ == "__main__":
    raise SystemExit(main())
