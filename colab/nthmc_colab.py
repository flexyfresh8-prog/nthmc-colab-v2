"""NthMC Colab driver: environment setup, auto-tuning, Drive sync, live dashboard.

Imported by NTHMC_Colab.ipynb. All functions are safe to call from a Colab kernel.
"""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import threading
import time
from pathlib import Path

PKG_ROOT = Path(__file__).resolve().parent.parent


def log(msg: str) -> None:
    print(f"[nthmc-colab {time.strftime('%H:%M:%S')}] {msg}", flush=True)


# ---------------------------------------------------------------- environment

def detect_environment() -> dict:
    import torch
    import psutil

    env = {
        "python": sys.version.split()[0],
        "cpus": os.cpu_count() or 4,
        "ram_gb": round(psutil.virtual_memory().total / 2**30, 1),
        "torch": torch.__version__,
        "cuda_available": torch.cuda.is_available(),
        "gpu_name": None,
        "vram_total_mb": None,
        "vram_free_mb": None,
        "bf16_supported": False,
        "cuda_version": None,
    }
    if env["cuda_available"]:
        env["gpu_name"] = torch.cuda.get_device_name(0)
        env["cuda_version"] = torch.version.cuda
        env["bf16_supported"] = bool(torch.cuda.is_bf16_supported())
        free, total = torch.cuda.mem_get_info(0)
        env["vram_free_mb"] = round(free / 2**20)
        env["vram_total_mb"] = round(total / 2**20)
    return env


def _run(cmd: list[str], retries: int = 3, timeout: int = 1800) -> bool:
    for attempt in range(1, retries + 1):
        try:
            log(f"$ {' '.join(cmd)}  (attempt {attempt}/{retries})")
            r = subprocess.run(cmd, timeout=timeout)
            if r.returncode == 0:
                return True
        except subprocess.TimeoutExpired:
            log("command timed out")
        except Exception as exc:
            log(f"command failed: {exc}")
        if attempt < retries:
            time.sleep(10 * attempt)
    return False


def _ensure_rust() -> bool:
    try:
        subprocess.run(["cargo", "--version"], capture_output=True, check=True, timeout=15)
        return True
    except Exception:
        pass
    log("Rust toolchain not found; installing via rustup (stable)")
    ok = _run(["bash", "-c",
               "curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs "
               "| sh -s -- -y --default-toolchain stable --profile minimal"],
              retries=2, timeout=900)
    if ok:
        cargo = Path.home() / ".cargo" / "bin" / "cargo"
        if cargo.exists():
            os.environ["PATH"] = f"{cargo.parent}:{os.environ.get('PATH', '')}"
    return ok


def install_package(pkg_dir: Path | None = None, python: str | None = None) -> dict:
    """Install maturin (PyPI, not the torch index), build the native simulator,
    install the nthmc trainer package. Returns diagnostics."""
    pkg = Path(pkg_dir or PKG_ROOT)
    py = python or sys.executable
    diag = {"steps": []}

    # numpy must come from PyPI independently of any PyTorch index configuration.
    if not _run([py, "-m", "pip", "install", "numpy>=1.26", "psutil>=5.9", "maturin>=1.8,<2"], retries=3):
        diag["error"] = "dependency installation failed"
        return diag
    diag["steps"].append("pip: numpy/psutil/maturin")

    if not _ensure_rust():
        diag["error"] = "rust toolchain installation failed"
        return diag
    diag["steps"].append("rust: ok")

    # Build + install the native nthpvp wheel (maturin -> PyO3 cdylib).
    ok = _run([py, "-m", "pip", "install", "--no-build-isolation", str(pkg)], retries=2, timeout=2400)
    if not ok:
        # Fallback: explicit maturin build then install the wheel.
        _run(["maturin", "build", "--release", "-m", str(pkg / "Cargo.toml"),
              "--out", str(pkg / "dist-wheels")], retries=1, timeout=2400)
        wheels = sorted((pkg / "dist-wheels").glob("nthpvp-*.whl"))
        if not wheels:
            diag["error"] = "native wheel build failed"
            return diag
        ok = _run([py, "-m", "pip", "install", str(wheels[-1])], retries=2)
    diag["steps"].append("native: installed" if ok else "native: FAILED")
    if not ok:
        diag["error"] = "nthpvp install failed"
        return diag

    ok = _run([py, "-m", "pip", "install", "--no-deps", str(pkg / "nthmc-dist")], retries=2)
    diag["steps"].append("nthmc: installed" if ok else "nthmc: FAILED")
    if not ok:
        diag["error"] = "nthmc install failed"
        return diag

    # Verify imports.
    code = (
        "import torch, numpy, psutil\n"
        "from nthpvp import Simulator\n"
        "import nthmc, nthmc.engine, nthmc.model, nthmc.opponents, nthmc.checkpoint\n"
        "s = Simulator(4, 2)\n"
        "obs = s.reset(1)\n"
        "nxt, rew, done = s.step([(0,0,False,False,False,0.0,0.0)]*8)\n"
        "assert len(nxt) == 8 and len(rew) == 8\n"
        "print('IMPORT_OK', torch.__version__, 'cuda=', torch.cuda.is_available())\n"
    )
    r = subprocess.run([py, "-c", code], capture_output=True, text=True, timeout=300)
    diag["verify"] = (r.stdout + r.stderr).strip()[-2000:]
    diag["ok"] = "IMPORT_OK" in r.stdout
    if not diag["ok"]:
        diag["error"] = "import verification failed"
    return diag


# ---------------------------------------------------------------- auto tuning

def quick_sim_probe(arenas: int = 64, ticks: int = 150, workers: int | None = None) -> float:
    """Arena-ticks/sec of the native simulator alone (excludes NN inference)."""
    from nthpvp import Simulator

    w = workers or max(1, (os.cpu_count() or 4) - 1)
    sim = Simulator(arenas, w)
    sim.set_opponent("reference_chaser")
    sim.reset(1234)
    actions = [(0, 0, False, False, False, 0.0, 0.0)] * (arenas * 2)
    t0 = time.perf_counter()
    for _ in range(ticks):
        sim.step(actions)
    dt = time.perf_counter() - t0
    return arenas * ticks / max(dt, 1e-9)


def auto_config(model: str = "speed", opponent: str = "medium",
                env: dict | None = None, target_sps: float | None = None) -> dict:
    """Pick arenas/workers/rollout_ticks for the detected hardware."""
    env = env or detect_environment()
    cpus = env["cpus"]
    workers = max(1, min(8, cpus - 1))
    cuda = env["cuda_available"]

    # Arena count: bounded by CPU sim throughput and GPU batch/VVRAM headroom.
    probe = quick_sim_probe(arenas=64, ticks=120, workers=workers)
    # Aim for ~30-50k arena-ticks/s of pure sim; scale arenas to keep NN batch sane.
    if cuda:
        vram = env.get("vram_total_mb") or 4096
        if model == "max":
            arenas = 384 if vram >= 12000 else (256 if vram >= 8000 else 128)
        elif model == "balanced":
            arenas = 512 if vram >= 12000 else (384 if vram >= 8000 else 192)
        else:
            arenas = 768 if vram >= 12000 else (512 if vram >= 8000 else 256)
        arenas = max(64, min(arenas, int(probe * 40 / max(1, workers))))
    else:
        arenas = max(32, min(256, int(probe * 30 / max(1, workers))))
    rollout_ticks = 64 if cuda else 32
    return {
        "model": model, "opponent": opponent,
        "arenas": arenas, "workers": workers,
        "rollout_ticks": rollout_ticks,
        "device": "gpu" if cuda else "cpu",
        "torch_device": "cuda" if cuda else "cpu",
        "amp": "auto",
        "sim_probe_at_s": round(probe, 1),
    }


def build_trainer_config(model: str, opponent: str, arenas: int, workers: int,
                         rollout_ticks: int, duration_s: float | None = None,
                         max_steps: int | None = None, seed: int = 7,
                         device: str = "cpu", torch_device: str | None = None,
                         amp: str = "auto", resume: bool = False,
                         match_timeout_ticks: int = 2400) -> dict:
    from nthmc import opponents as O

    groups = O.parse_opponent_spec(opponent, arenas, workers)
    cfg = {
        "model": model,
        "device": device,
        "torch_device": torch_device,
        "amp": amp,
        "opponent": opponent,
        "duration_s": duration_s,
        "max_steps": max_steps,
        "arenas": arenas,
        "workers": workers,
        "rollout_ticks": rollout_ticks,
        "seed": seed,
        "match_timeout_ticks": match_timeout_ticks,
        "checkpoint_interval_s": 5.0,
        "snapshot_every": 2_000_000,
        "league_pool": 8,
        "mirror_decay": 0.995,
        "live": False,
        "total_steps_estimate": max_steps,
        "opponent_groups": [g.__dict__ for g in groups],
    }
    if resume:
        cfg["resume"] = True
    return cfg


# ---------------------------------------------------------------- drive sync

class DriveSync:
    """Mirror nthmc-data/checkpoints to Google Drive in the background.

    Local staging stays fast; Drive receives atomic copies of completed .pt
    files plus index.json, throttled to `interval_s`.
    """

    def __init__(self, drive_root: Path | str | None, data_dir: Path | None = None,
                 interval_s: float = 20.0):
        self.drive_root = Path(drive_root) if drive_root else None
        if self.drive_root is not None:
            self.drive_root.mkdir(parents=True, exist_ok=True)
        from nthmc import paths
        self.local_ckpt = Path(data_dir) if data_dir else paths.checkpoint_dir()
        self.local_ckpt.mkdir(parents=True, exist_ok=True)
        self.remote_ckpt = (self.drive_root / "checkpoints") if self.drive_root else None
        self.interval_s = interval_s
        self._stop = threading.Event()
        self._thread = None
        self.synced: set[str] = set()
        self.last_sync_at = None
        self.last_error = None
        self.files_synced = 0

    def remote_latest(self) -> Path | None:
        """Newest valid-looking checkpoint on Drive (for resume seeding)."""
        if self.remote_ckpt is None or not self.remote_ckpt.exists():
            return None
        files = [p for p in self.remote_ckpt.glob("auto-*.pt") if p.stat().st_size > 0]
        files += [p for p in self.remote_ckpt.glob("manual-*.pt") if p.stat().st_size > 0]
        if not files:
            return None
        return max(files, key=lambda p: p.stat().st_mtime)

    def seed_local_from_drive(self) -> int:
        """Stage only the newest valid full checkpoint; never delete Drive files."""
        if self.remote_ckpt is None or not self.remote_ckpt.exists():
            return 0
        from nthmc import checkpoint as ckpt, paths
        index = paths.read_json(self.remote_ckpt / "index.json", {}) or {}
        def rank(p):
            entry = index.get(p.name, {})
            return (entry.get("created") or p.stat().st_mtime, p.name)
        candidates = sorted(self.remote_ckpt.glob("*.pt"), key=rank, reverse=True)
        for src in candidates:
            try:
                log(f"DriveSync: checking {src.name}")
                if not ckpt.validate_checkpoint(src)[0]:
                    continue
                dst = self.local_ckpt / src.name
                tmp = self.local_ckpt / ("." + src.name + ".seed.tmp")
                try:
                    shutil.copy2(src, tmp)
                    if ckpt._sha256(tmp) != ckpt._sha256(src):
                        raise IOError("checkpoint copy checksum mismatch")
                    os.replace(tmp, dst)
                finally:
                    tmp.unlink(missing_ok=True)
                local_index = paths.read_json(self.local_ckpt / "index.json", {}) or {}
                entry = dict(index.get(src.name, {}))
                entry.update(file=src.name, sha256=ckpt._sha256(dst),
                             bytes=dst.stat().st_size,
                             created=entry.get("created") or src.stat().st_mtime,
                             valid=True)
                local_index[src.name] = entry
                paths.write_json_atomic(self.local_ckpt / "index.json", local_index)
                log(f"DriveSync: staged newest valid checkpoint {src.name}")
                return 1
            except Exception as exc:
                self.last_error = repr(exc)
                log(f"DriveSync: candidate failed: {exc}")
        return 0

    def _sync_once(self) -> None:
        if self.remote_ckpt is None:
            return
        self.remote_ckpt.mkdir(parents=True, exist_ok=True)
        for src in sorted(self.local_ckpt.glob("*.pt")):
            key = f"{src.name}:{src.stat().st_size}:{int(src.stat().st_mtime)}"
            if key in self.synced:
                continue
            dst = self.remote_ckpt / src.name
            tmp = self.remote_ckpt / f".{src.name}.tmp"
            try:
                shutil.copy2(src, tmp)
                os.replace(tmp, dst)
                self.synced.add(key)
                self.files_synced += 1
            except Exception as exc:
                self.last_error = repr(exc)
                try:
                    tmp.unlink(missing_ok=True)
                except OSError:
                    pass
        idx = self.local_ckpt / "index.json"
        if idx.exists():
            try:
                shutil.copy2(idx, self.remote_ckpt / "index.json")
            except Exception:
                pass
        self.last_sync_at = time.time()

    def _loop(self) -> None:
        while not self._stop.wait(self.interval_s):
            try:
                self._sync_once()
            except Exception as exc:
                self.last_error = repr(exc)

    def start(self) -> None:
        if self.remote_ckpt is None or self._thread is not None:
            return
        self._thread = threading.Thread(target=self._loop, name="nthmc-drive-sync", daemon=True)
        self._thread.start()
        log(f"DriveSync: mirroring {self.local_ckpt} -> {self.remote_ckpt} every {self.interval_s}s")

    def stop(self) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=10)
            self._thread = None
        try:
            self._sync_once()
        except Exception:
            pass

    def status(self) -> dict:
        return {
            "enabled": self.remote_ckpt is not None,
            "remote": str(self.remote_ckpt) if self.remote_ckpt else None,
            "files_synced": self.files_synced,
            "last_sync_at": self.last_sync_at,
            "last_sync_age_s": (time.time() - self.last_sync_at) if self.last_sync_at else None,
            "last_error": self.last_error,
        }


# ---------------------------------------------------------------- training run

class TrainingRun:
    """Runs nthmc.engine.Trainer on a background thread."""

    def __init__(self, cfg: dict, resume_path: Path | None = None,
                 stage_cb=None):
        self.cfg = cfg
        self.resume_path = resume_path
        self.trainer = None
        self.error = None
        self._thread = None
        self._stage_cb = stage_cb
        self.result = None

    def _run(self) -> None:
        try:
            from nthmc.engine import Trainer
            if self.resume_path is not None:
                self.trainer = Trainer.from_checkpoint(
                    self.cfg, Path(self.resume_path), stage_cb=self._stage_cb)
            else:
                self.trainer = Trainer(self.cfg, stage_cb=self._stage_cb)
            actor_backend = ("gpu" if self.cfg.get("device") == "gpu"
                             and str(self.trainer.device) == "cuda" else "cpu")
            self.result = self.trainer.run(actor_backend=actor_backend)
        except Exception as exc:
            import traceback
            self.error = traceback.format_exc()
            log(f"training thread failed:\n{self.error}")

    def start(self) -> None:
        self._thread = threading.Thread(target=self._run, name="nthmc-train", daemon=True)
        self._thread.start()

    @property
    def running(self) -> bool:
        return self._thread is not None and self._thread.is_alive()

    def stop(self, quit_after_save: bool = True) -> None:
        """Graceful stop via control file (same mechanism as `nthmc stop`)."""
        from nthmc import paths
        paths.write_json_atomic(paths.control_path(),
                                {"stop": True, "quit": bool(quit_after_save)})

    def status(self) -> dict:
        st = None
        if self.trainer is not None:
            try:
                st = self.trainer.status_dict()
            except Exception:
                pass
        if st is None:
            from nthmc import paths
            st = paths.read_json(paths.status_path()) or {"state": "initializing"}
        if self.error:
            st["state"] = "failed"
        elif self.result is not None and not self.running:
            st = dict(self.result)
            st["state"] = "finished"
        st["thread_alive"] = self.running
        st["thread_error"] = self.error
        return st


# ---------------------------------------------------------------- dashboard

_CSS = """
body{background:#0a0a0c;color:#e8e8ea;font-family:ui-monospace,Menlo,Consolas,monospace;margin:0;padding:12px}
h2{color:#ff2a3c;font-size:15px;margin:0 0 8px;letter-spacing:1px}
.grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(200px,1fr));gap:8px}
.card{background:#141417;border:1px solid #26262c;border-radius:8px;padding:8px 10px}
.k{color:#8b95a5;font-size:10px;text-transform:uppercase;letter-spacing:.5px}
.v{font-size:16px;color:#fff;margin-top:2px;word-break:break-all}
.bar{height:6px;background:#26262c;border-radius:3px;margin-top:4px;overflow:hidden}
.bar>i{display:block;height:100%;background:linear-gradient(90deg,#ff2a3c,#ff7a3c)}
.dim{color:#8b95a5;font-size:10px}
.err{color:#ff5d6c}
"""


def _f(v, d=1):
    try:
        return f"{float(v):,.{d}f}" if v is not None else "N/A"
    except (TypeError, ValueError):
        return "N/A"


def _pct(v):
    try:
        return f"{100.0 * float(v):.1f}%" if v is not None else "N/A"
    except (TypeError, ValueError):
        return "N/A"


def _dur(s):
    try:
        s = max(0, int(s))
    except (TypeError, ValueError):
        return "N/A"
    return f"{s // 3600}h {(s % 3600) // 60}m {s % 60}s"


def _ago(t):
    try:
        return f"{max(0, int(time.time() - float(t)))}s ago"
    except (TypeError, ValueError):
        return "N/A"


def _card(k, v, sub="", bar=None):
    b = f'<div class="bar"><i style="width:{min(100.0, float(bar)):.0f}%"></i></div>' if bar is not None else ""
    s = f'<div class="dim">{sub}</div>' if sub else ""
    return (f'<div class="card"><div class="k">{k}</div>'
            f'<div class="v">{v}</div>{s}{b}</div>')


def render_dashboard(st: dict, extra: dict | None = None) -> str:
    """Server-side rendered black/crimson dashboard HTML."""
    extra = extra or {}
    m = st.get("matches") or {}
    ck = st.get("checkpoint") or {}
    drv = extra.get("drive") or {}
    wr100, wrall = m.get("win_rate_100"), m.get("win_rate")
    cards = [
        _card("state", st.get("state") or "init",
              f"{st.get('architecture') or ''} vs {st.get('opponent') or ''} · {st.get('curriculum_stage') or ''}"),
        _card("progress", (f"{_f(st.get('percent_done'), 1)}%" if st.get("percent_done") is not None else "N/A"),
              f"{_f(st.get('elapsed_s'), 0)}s elapsed · {_dur(st.get('remaining_s'))} left",
              st.get("percent_done")),
        _card("steps/s", _f(st.get("steps_per_second")),
              f"avg {_f(st.get('avg_steps_per_second'))} · peak {_f(st.get('peak_steps_per_second'))}"),
        _card("transitions", _f(st.get("session_steps"), 0),
              f"{_f(st.get('lifetime_steps'), 0)} lifetime · {_f(st.get('iteration'), 0)} iters · {_f(st.get('updates'), 0)} PPO updates"),
        _card("phase", extra.get("phase") or "rollout", extra.get("phase_detail") or ""),
        _card("matches", _f(m.get("completed"), 0),
              f"active arenas {_f(st.get('active_arenas'), 0)} · {_f(m.get('matches_per_second'), 2)}/s"),
        _card("W / L / D", f"{_f(m.get('wins'), 0)} / {_f(m.get('losses'), 0)} / {_f(m.get('draws'), 0)}",
              f"recent {_pct(wr100)} · all-time {_pct(wrall)}"),
        _card("damage dealt/taken", f"{_f(m.get('avg_damage_dealt'))} / {_f(m.get('avg_damage_taken'))}",
              "per-match averages"),
        _card("hit accuracy", _pct(m.get("hit_accuracy")),
              f"{_f(m.get('attacks_per_match'), 1)} atk · {_f(m.get('hits_per_match'), 1)} hits/match"),
        _card("match time", _dur(m.get("avg_match_seconds")), "avg survival"),
        _card("losses", f"π {_f(st.get('policy_loss'), 4)} · V {_f(st.get('critic_loss'), 4)}",
              f"opp-id {_f(st.get('opp_prediction_loss'), 4)} · KL {_f(st.get('ppo_kl'), 4)}"),
        _card("entropy/grads", f"H {_f(st.get('entropy'), 4)}",
              f"grad-norm {_f(st.get('grad_norm'), 4)} · attn-grad {_f(st.get('attention_grad_activity'), 3)}"),
        _card("hardware",
              f"CPU {_f(st.get('cpu_percent'), 0)}% · GPU {_f(st.get('gpu_util_percent'), 0)}%",
              f"temp {_f(st.get('gpu_temp_c'), 0)}°C · VRAM {_f(st.get('gpu_mem_mb'), 0)}/{_f(st.get('gpu_mem_total_mb'), 0)}MB · {_f(st.get('ram_percent'), 0)}% RAM"),
        _card("checkpoint", ck.get("file") or "none",
              f"step {_f(ck.get('step'), 0)} · {_f((ck.get('bytes') or 0) / 1048576, 1)}MB · next {_f(st.get('seconds_to_next_checkpoint'), 0)}s · kept {_f(st.get('checkpoint_retained'), 0)}/{_f(st.get('checkpoint_retain'), 0)}"),
        _card("device", st.get("torch_device") or st.get("device") or "?",
              f"{st.get('amp_dtype') or ''} · {st.get('device_name') or ''}"),
        _card("drive sync", "ON" if drv.get("enabled") else "OFF",
              (f"{_f(drv.get('files_synced'), 0)} files · last {_ago(drv.get('last_sync_at'))}"
               + (f" · <span class='err'>{drv.get('last_error')}</span>" if drv.get("last_error") else ""))
              if drv.get("enabled") else "no Drive mounted",
              75 if drv.get("enabled") else 10),
    ]
    opps = " · ".join(st.get("opponents") or []) or "—"
    err = ""
    if st.get("thread_error"):
        err = f'<div class="card"><div class="k err">thread error</div><div class="v err">{st["thread_error"][-500:]}</div></div>'
    return (f"<!doctype html><html><head><meta charset='utf-8'><style>{_CSS}</style></head>"
            f"<body><h2>NTHMC // NTH-LITE-V2 LIVE</h2>"
            f"<div class='grid'>{''.join(cards)}</div>{err}"
            f"<div class='card' style='margin-top:8px'><div class='k'>opponents</div>"
            f"<div class='v dim' style='font-size:11px'>{opps}</div></div></body></html>")


class LiveDashboard:
    """IPython live dashboard refreshed ~1/second from the trainer status."""

    def __init__(self, run: "TrainingRun", sync: "DriveSync | None" = None,
                 stage: str = ""):
        self.run = run
        self.sync = sync
        self.stage = stage
        self._stop = threading.Event()
        self._thread = None
        self._display = None

    def _loop(self) -> None:
        from IPython.display import HTML, display
        extra = dashboard_status_extra(self.run, self.sync, {"stage": self.stage})
        st = self.run.status()
        self._display = display(HTML(render_dashboard(st, extra)), display_id=True)
        while not self._stop.wait(1.0):
            try:
                extra = dashboard_status_extra(self.run, self.sync, {"stage": self.stage})
                it = st.get("iteration") or 0
                in_update = bool(getattr(self.run.trainer, "_in_ppo_update", False)) \
                    if self.run.trainer is not None else False
                extra["phase"] = "ppo-update" if in_update else "rollout"
                extra["phase_detail"] = (f"iteration {it} · "
                                         + ("optimizing" if in_update else "collecting transitions"))
                st = self.run.status()
                from IPython.display import HTML, update_display
                update_display(HTML(render_dashboard(st, extra)), display_id=self._display.display_id)
            except Exception as exc:
                log(f"dashboard refresh failed: {exc}")

    def start(self) -> None:
        self._thread = threading.Thread(target=self._loop, name="nthmc-dash", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=3)
            self._thread = None


def dashboard_status_extra(run: TrainingRun | None = None, sync: DriveSync | None = None,
                           extra: dict | None = None) -> dict:
    """Extra fields merged into the dashboard feed (phase, drive, stage)."""
    out = dict(extra or {})
    out["drive"] = sync.status() if sync else {"enabled": False}
    if run is not None and run.trainer is not None:
        st = run.trainer._status_extra or {}
        out["backend"] = st.get("backend_active")
    return out


def write_dashboard_feed(status_path: Path, extra_path: Path, run: TrainingRun,
                         sync: DriveSync | None = None, stage: str = "",
                         phase: str = "") -> None:
    """Called ~1/s by the notebook; merges trainer status + extras into feed files."""
    st = run.status()
    try:
        status_path.write_text(json.dumps(st))
    except Exception:
        pass
    extra = dashboard_status_extra(run, sync)
    extra["stage"] = stage
    # Distinguish rollout collection from PPO optimization so a zero-throughput
    # rollout window does not look like a frozen trainer.
    it = st.get("iteration") or 0
    if run.trainer is not None:
        try:
            in_update = getattr(run.trainer, "_in_ppo_update", False)
        except Exception:
            in_update = False
        extra["phase"] = "ppo-update" if in_update else "rollout"
        extra["phase_detail"] = (f"iteration {it} · collecting transitions"
                                 if not in_update else f"iteration {it} · optimizing")
    else:
        extra["phase"] = phase or "init"
    try:
        extra_path.write_text(json.dumps(extra))
    except Exception:
        pass


# ---------------------------------------------------------------- helpers

def checkpoint_info() -> dict:
    """Newest local checkpoint summary for display/download."""
    from nthmc import checkpoint as ckpt
    row = ckpt.latest_valid_checkpoint()
    if not row:
        return {"file": None}
    return {
        "file": row["file"], "path": row["path"], "step": row.get("step"),
        "bytes": row.get("bytes"), "created": row.get("created"),
        "age_s": (time.time() - row["created"]) if row.get("created") else None,
    }


def mount_drive() -> Path | None:
    """Mount Google Drive if available (Colab). Returns drive root or None."""
    try:
        from google.colab import drive
        drive.mount("/content/drive")
        return Path("/content/drive/MyDrive/NTHMC-Lite-V2")
    except Exception:
        return None
