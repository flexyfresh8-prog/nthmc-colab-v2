from __future__ import annotations

import hashlib
import json
import os
import time
from pathlib import Path

import torch

from . import paths

FORMAT = "nthmc-checkpoint/1"
AUTO_KEEP = 5


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _fsync(path: Path) -> None:
    fd = os.open(path, os.O_RDWR)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def save_checkpoint(state: dict, directory: Path, name: str, pinned: bool = False) -> Path:
    """Atomic checkpoint write: temp file -> fsync -> validate -> os.replace."""
    directory.mkdir(parents=True, exist_ok=True)
    final = directory / f"{name}.pt"
    tmp = directory / f".{name}.{os.getpid()}.tmp"
    try:
        torch.save(state, tmp)
        _fsync(tmp)
        # Integrity validation: reload and verify structure before promoting.
        probe = torch.load(tmp, map_location="cpu", weights_only=False)
        if not isinstance(probe, dict) or "model" not in probe or "meta" not in probe:
            raise RuntimeError("checkpoint self-validation failed")
        os.replace(tmp, final)
        _fsync(final)
    except Exception:
        try:
            tmp.unlink(missing_ok=True)
        except OSError:
            pass
        raise
    digest = _sha256(final)
    index = paths.read_json(directory / "index.json", {}) or {}
    entry = {
        "file": final.name,
        "sha256": digest,
        "bytes": final.stat().st_size,
        "step": int(state.get("meta", {}).get("steps", 0)),
        "created": time.time(),
        "pinned": pinned,
        "valid": True,
    }
    index[final.name] = entry
    paths.write_json_atomic(directory / "index.json", index)
    return final


def validate_checkpoint(path: Path) -> tuple[bool, str]:
    try:
        index = paths.read_json(path.parent / "index.json", {}) or {}
        entry = index.get(path.name)
        if entry and entry.get("sha256"):
            if _sha256(path) != entry["sha256"]:
                return False, "sha256 mismatch"
        state = torch.load(path, map_location="cpu", weights_only=False)
        if not isinstance(state, dict):
            return False, "not a dict"
        for key in ("model", "meta"):
            if key not in state:
                return False, f"missing key {key}"
        meta = state.get("meta", {})
        if meta.get("format") != FORMAT:
            return False, f"unknown format {meta.get('format')!r}"
        arch = meta.get("architecture")
        if arch:
            from .model import load_configs

            if arch not in load_configs()["variants"]:
                return False, f"unknown architecture {arch}"
        return True, "ok"
    except Exception as exc:  # noqa: BLE001 - validation must never raise
        return False, repr(exc)


def list_checkpoints(directory: Path | None = None) -> list[dict]:
    directory = directory or paths.checkpoint_dir()
    index = paths.read_json(directory / "index.json", {}) or {}
    rows = []
    for path in sorted(directory.glob("*.pt")):
        entry = dict(index.get(path.name, {}))
        ok, why = validate_checkpoint(path)
        rows.append({
            "file": path.name,
            "path": str(path),
            "bytes": path.stat().st_size,
            "step": entry.get("step"),
            "created": entry.get("created"),
            "pinned": bool(entry.get("pinned")),
            "valid": ok,
            "error": None if ok else why,
        })
    rows.sort(key=lambda r: (r["created"] or 0, r["file"]))
    return rows


def latest_valid_checkpoint(directory: Path | None = None) -> dict | None:
    rows = [r for r in list_checkpoints(directory) if r["valid"]]
    if not rows:
        # Fallback: scan pinned and league dirs too.
        for extra in (paths.pinned_dir(), paths.league_dir()):
            sub = [r for r in list_checkpoints(extra) if r["valid"]]
            rows.extend(sub)
        rows.sort(key=lambda r: (r["created"] or 0))
    return rows[-1] if rows else None


def load_checkpoint(path: Path) -> dict:
    ok, why = validate_checkpoint(path)
    if not ok:
        raise RuntimeError(f"checkpoint {path} failed validation: {why}")
    return torch.load(path, map_location="cpu", weights_only=False)


def rotate_auto_checkpoints(directory: Path | None = None, keep: int = AUTO_KEEP) -> list[str]:
    """Delete oldest non-pinned auto checkpoints beyond `keep`. Never deletes last valid."""
    directory = directory or paths.checkpoint_dir()
    rows = list_checkpoints(directory)
    autos = [r for r in rows if r["file"].startswith("auto-") and not r["pinned"]]
    valid_autos = [r for r in autos if r["valid"]]
    # Remove corrupt auto checkpoints; they can never be resumed from.
    for row in autos:
        if not row["valid"]:
            try:
                Path(row["path"]).unlink()
                index = paths.read_json(directory / "index.json", {}) or {}
                index.pop(row["file"], None)
                paths.write_json_atomic(directory / "index.json", index)
            except OSError:
                pass
    autos = [r for r in autos if r["valid"]]
    removed = []
    excess = len(valid_autos) - keep
    if excess <= 0:
        return removed
    # Sort oldest first; never remove the newest valid checkpoint overall.
    newest_valid = max((r for r in rows if r["valid"]), key=lambda r: r["created"] or 0, default=None)
    autos.sort(key=lambda r: r["created"] or 0)
    index = paths.read_json(directory / "index.json", {}) or {}
    for row in autos:
        if excess <= 0:
            break
        if newest_valid and row["file"] == newest_valid["file"]:
            continue
        target = Path(row["path"])
        # Re-validate immediately before delete; skip pinned or now-invalid handled above.
        ok, _ = validate_checkpoint(target)
        if not ok:
            continue
        try:
            target.unlink()
            index.pop(row["file"], None)
            removed.append(row["file"])
            excess -= 1
        except OSError:
            continue
    if removed:
        paths.write_json_atomic(directory / "index.json", index)
    return removed


def prune_league(directory: Path | None = None, keep: int = 8) -> None:
    directory = directory or paths.league_dir()
    files = sorted(directory.glob("snap-*.pt"), key=lambda p: p.stat().st_mtime)
    for old in files[:-keep]:
        try:
            old.unlink()
        except OSError:
            pass
    idx = directory / "index.json"
    if idx.exists():
        index = paths.read_json(idx, {}) or {}
        index = {k: v for k, v in index.items() if (directory / k).exists()}
        paths.write_json_atomic(idx, index)
