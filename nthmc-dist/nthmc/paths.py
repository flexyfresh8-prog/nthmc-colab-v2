from __future__ import annotations

import json
import os
import sys
from pathlib import Path

MARKER = "nth-lite-v2-configs.json"


def project_root() -> Path:
    env = os.environ.get("NTHMC_ROOT")
    if env:
        p = Path(env)
        if (p / MARKER).exists():
            return p
    here = Path(__file__).resolve()
    for parent in here.parents:
        if (parent / MARKER).exists():
            return parent
    cwd = Path.cwd()
    for parent in [cwd, *cwd.parents]:
        if (parent / MARKER).exists():
            return parent
    raise RuntimeError(
        "nthmc could not locate the NTH project root "
        f"(expected {MARKER}). Set NTHMC_ROOT to the project directory."
    )


def data_dir() -> Path:
    d = project_root() / "nthmc-data"
    d.mkdir(parents=True, exist_ok=True)
    return d


def checkpoint_dir() -> Path:
    d = data_dir() / "checkpoints"
    d.mkdir(parents=True, exist_ok=True)
    return d


def league_dir() -> Path:
    d = checkpoint_dir() / "league"
    d.mkdir(parents=True, exist_ok=True)
    return d


def pinned_dir() -> Path:
    d = checkpoint_dir() / "pinned"
    d.mkdir(parents=True, exist_ok=True)
    return d


def run_dir() -> Path:
    d = data_dir() / "run"
    d.mkdir(parents=True, exist_ok=True)
    return d


def log_dir() -> Path:
    d = data_dir() / "logs"
    d.mkdir(parents=True, exist_ok=True)
    return d


def replays_dir() -> Path:
    d = project_root() / "replays" / "nthmc"
    d.mkdir(parents=True, exist_ok=True)
    return d


def status_path() -> Path:
    return run_dir() / "status.json"


def control_path() -> Path:
    return run_dir() / "control.json"


def lock_path() -> Path:
    return run_dir() / "lock.json"


def read_json(path: Path, default=None):
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return default


def write_json_atomic(path: Path, obj) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, indent=2, default=str), encoding="utf-8")
    os.replace(tmp, path)


def python_executable() -> str:
    return sys.executable
