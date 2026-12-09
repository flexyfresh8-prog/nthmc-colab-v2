from __future__ import annotations

import argparse
import json
import os
import re
import sys
import threading
import time
from pathlib import Path

from . import checkpoint as ckpt
from . import dashboard, model as M, opponents as O, paths, telemetry


def _live_status(holder: dict):
    tr = holder.get("trainer")
    if tr is not None:
        try:
            return tr.status_dict()
        except Exception:
            pass
    return {"state": "initializing",
            "elapsed_s": time.time() - holder.get("started", time.time())}


def _status_to_metrics(st: dict, cfg: dict, stage: str) -> dict:
    m = st.get("matches") or {}
    ck = st.get("checkpoint") or {}
    wr = m.get("win_rate_100")
    state = st.get("state")
    if state == "training":
        stage = "Training"
    elif state == "paused":
        stage = "Paused"
    elif state == "stopping":
        stage = "Stopping"
    return {
        "stage": stage,
        "model": st.get("architecture") or cfg.get("model"),
        "opponent": st.get("opponent") or cfg.get("opponent"),
        "backend": st.get("device") or cfg.get("device"),
        "elapsed_s": st.get("elapsed_s"),
        "duration_s": st.get("target_duration_s"),
        "target_steps": st.get("target_steps"),
        "progress_pct": st.get("percent_done"),
        "eta_s": st.get("remaining_s"),
        "session_steps": st.get("session_steps"),
        "lifetime_steps": st.get("lifetime_steps"),
        "steps_per_second": st.get("steps_per_second"),
        "average_steps_per_second": st.get("avg_steps_per_second"),
        "active_matches": st.get("active_arenas"),
        "completed_matches": m.get("completed"),
        "wins": m.get("wins"),
        "losses": m.get("losses"),
        "draws": m.get("draws"),
        "recent_win_rate_pct": wr * 100.0 if isinstance(wr, (int, float)) else None,
        "matches_per_second": m.get("matches_per_second"),
        "avg_match_seconds": m.get("avg_match_seconds"),
        "avg_damage_dealt": m.get("avg_damage_dealt"),
        "avg_damage_taken": m.get("avg_damage_taken"),
        "hit_accuracy": (m.get("hit_accuracy") or 0) * 100.0
                        if isinstance(m.get("hit_accuracy"), (int, float)) else None,
        "attacks_per_match": m.get("attacks_per_match"),
        "hits_per_match": m.get("hits_per_match"),
        "policy_loss": st.get("policy_loss"),
        "critic_loss": st.get("critic_loss"),
        "entropy": st.get("entropy"),
        "gradient_norm": st.get("grad_norm"),
        "ppo_updates": st.get("updates"),
        "cpu_pct": st.get("cpu_percent"),
        "gpu_pct": st.get("gpu_util_percent"),
        "ram_pct": st.get("ram_percent"),
        "last_checkpoint": ck.get("file") if ck else None,
        "next_save_s": st.get("seconds_to_next_checkpoint"),
        "checkpoint_count": st.get("checkpoint_count"),
        "checkpoint_retained": st.get("checkpoint_retained"),
        "checkpoint_keep": st.get("checkpoint_retain"),
        "recoverable_steps": st.get("recoverable_step"),
    }


class _DashboardView:
    """Adapter exposing the old LiveDashboard interface over nthmc_dashboard.Dashboard."""

    def __init__(self, ui, cfg: dict, holder: dict):
        self.ui = ui
        self.cfg = dict(cfg)
        self.holder = holder
        self._stage = "Initializing"
        self._meta: dict = {}
        self._stop = threading.Event()
        self._thread = None
        self._publish_meta()
        self._thread = threading.Thread(target=self._pump, name="nthmc-metrics", daemon=True)
        self._thread.start()

    def _publish_meta(self) -> None:
        self.ui.publish(
            model=self._meta.get("model") or self.cfg.get("model"),
            opponent=self._meta.get("opponent") or self.cfg.get("opponent"),
            backend=self._meta.get("backend") or self._meta.get("device") or self.cfg.get("device"),
            duration_s=self.cfg.get("duration_s"),
            target_steps=self.cfg.get("max_steps"),
        )

    def set_stage(self, msg: str) -> None:
        self._stage = msg
        try:
            self.ui.publish(stage=msg)
        except Exception:
            pass

    def set_meta(self, **kw) -> None:
        self._meta.update(kw)
        if "model" in kw:
            self.cfg["model"] = kw["model"]
        if "opponent" in kw:
            self.cfg["opponent"] = kw["opponent"]
        if "device" in kw:
            self.cfg["device"] = kw["device"]
        self._publish_meta()

    def _pump(self) -> None:
        while not self._stop.wait(0.5):
            try:
                st = _live_status(self.holder)
                self.ui.publish(**_status_to_metrics(st, self.cfg, self._stage))
            except Exception:
                pass

    def stop(self) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=2.0)
            self._thread = None
        try:
            self.ui.__exit__(None, None, None)
        except Exception:
            pass


def _start_live_dashboard(cfg: dict):
    if not cfg.get("live", True):
        return None, {"trainer": None, "started": time.time()}
    from .nthmc_dashboard import Dashboard
    ui = Dashboard()
    ui.__enter__()
    holder = {"trainer": None, "started": time.time()}
    return _DashboardView(ui, cfg, holder), holder

REFERENCE_CPU_SPS = 9632.70  # existing CPU-only benchmark for NTH-Lite-Speed


def _parse_duration(text: str) -> float | None:
    if text is None:
        return None
    m = re.fullmatch(r"\s*(\d+(?:\.\d+)?)\s*([smhSMH]?)\s*", str(text))
    if not m:
        raise ValueError(f"invalid duration {text!r}; use e.g. 30s, 30m, 2h")
    value = float(m.group(1))
    suffix = (m.group(2) or "s").lower()
    mult = {"s": 1.0, "m": 60.0, "h": 3600.0}[suffix]
    return value * mult


def _parse_steps(text: str) -> int | None:
    if text is None:
        return None
    m = re.fullmatch(r"\s*(\d+(?:\.\d+)?)\s*([KMBkmb]?)\s*", str(text))
    if not m:
        raise ValueError(f"invalid step count {text!r}; use e.g. 500K, 30M, 1B")
    value = float(m.group(1))
    suffix = (m.group(2) or "").upper()
    mult = {"": 1.0, "K": 1e3, "M": 1e6, "B": 1e9}[suffix]
    return int(value * mult)


def _build_config(args) -> dict:
    opponent = "selfplay" if getattr(args, "selfplay", False) else (args.opponent or "medium")
    duration = _parse_duration(getattr(args, "duration", None))
    steps = _parse_steps(getattr(args, "steps", None))
    if duration and steps:
        raise ValueError("choose either --duration or --steps, not both")
    cfg = {
        "model": getattr(args, "model", None) or "speed",
        "device": getattr(args, "device", None) or "auto",
        "opponent": opponent,
        "duration_s": duration,
        "max_steps": steps,
        "arenas": int(getattr(args, "arenas", None) or 256),
        "workers": int(getattr(args, "workers", None) or 4),
        "rollout_ticks": int(getattr(args, "rollout_ticks", None) or 128),
        "seed": int(getattr(args, "seed", None) or 7),
        "match_timeout_ticks": int(getattr(args, "match_timeout_ticks", None) or 2400),
        "checkpoint_interval_s": 5.0,
        "snapshot_every": 2_000_000,
        "league_pool": 8,
        "mirror_decay": 0.995,
        "live": not getattr(args, "no_dashboard", False),
    }
    if steps:
        # Rough ETA for LR schedule only.
        cfg["total_steps_estimate"] = steps
    groups = O.parse_opponent_spec(opponent, cfg["arenas"], cfg["workers"])
    cfg["opponent_groups"] = [g.__dict__ for g in groups]
    return cfg


def _pid_alive(pid: int) -> bool:
    try:
        import psutil
        return psutil.pid_exists(int(pid))
    except Exception:
        return False


def _trainer_running() -> dict | None:
    lock = paths.read_json(paths.lock_path())
    if lock and _pid_alive(lock.get("pid", -1)):
        return lock
    return None


def _resolve_device(cfg: dict) -> str:
    dev = cfg.get("device", "auto")
    if dev != "auto":
        return dev
    cache = paths.read_json(paths.data_dir() / "auto_device.json")
    if cache and cache.get("device"):
        return cache["device"]
    return "auto"


def _probe_backend(arch: str, spec: dict, backend: str, arenas: int = 64,
                   rollout_ticks: int = 64, iterations: int = 2) -> dict:
    """Measure complete training-loop throughput for a backend."""
    from .engine import Trainer

    groups = [{
        "name": "medium", "kind": "native", "native": "reference_chaser",
        "arenas": arenas, "workers": 4,
        "equipment": O.DIFFICULTY["medium"]["equipment"],
        "arena_width": 16.0, "arena_depth": 16.0, "label": "medium",
    }]
    cfg = {
        "model": arch if arch in ("speed", "balanced", "max") else "speed",
        "architecture_override": arch,
        "device": backend, "opponent": "medium", "opponent_groups": groups,
        "arenas": arenas, "workers": 4, "rollout_ticks": rollout_ticks,
        "seed": 99, "probe": True, "no_save": True, "live": False,
        "checkpoint_interval_s": 9999.0, "max_steps": arenas * rollout_ticks * iterations,
    }
    # cfg["model"] must be an alias the resolver understands.
    key = {v: k for k, v in M.ARCH_ALIASES.items()}.get(arch, "speed")
    cfg["model"] = key
    trainer = Trainer(cfg)
    t0 = time.perf_counter()
    trainer.run(actor_backend=backend)
    elapsed = time.perf_counter() - t0
    return {"backend": backend, "steps_per_second": trainer.steps / max(elapsed, 1e-9),
            "elapsed": elapsed, "steps": trainer.steps}


def cmd_train(args) -> int:
    cfg = _build_config(args)
    view, holder = _start_live_dashboard(cfg)
    try:
        return _cmd_train_inner(args, cfg, view, holder)
    finally:
        if view is not None:
            view.stop()


def _cmd_train_inner(args, cfg: dict, view, holder: dict) -> int:
    if view is not None:
        view.set_stage("checking for existing trainer")
    running = _trainer_running()
    if running and not args.force:
        print(f"nthmc: a training session is already running (pid {running['pid']}, "
              f"started {time.strftime('%H:%M:%S', time.localtime(running['started']))}). "
              "Use `nthmc stop` first, or --force to override.", file=sys.stderr)
        return 2
    device = _resolve_device(cfg)
    cfg["device"] = device
    if view is not None:
        view.set_meta(device=device)

    if device == "auto":
        # Verify complete training throughput per backend and pick the best.
        arch_key = cfg["model"]
        arch_name = M.ARCH_ALIASES.get(arch_key.lower(), arch_key)
        spec = M.load_configs()["variants"][arch_name]
        candidates = ["cpu"]
        if telemetry.openvino_devices():
            candidates.append("hybrid")
        results = []
        for b in candidates:
            if view is not None:
                view.set_stage(f"probing {b} backend throughput")
            try:
                results.append(_probe_backend(arch_key, spec, b))
            except Exception as exc:
                print(f"nthmc: probe for {b} failed: {exc}", file=sys.stderr)
        if results:
            best = max(results, key=lambda r: r["steps_per_second"])
            cfg["device"] = "hybrid" if best["backend"] == "hybrid" else "cpu"
            paths.write_json_atomic(paths.data_dir() / "auto_device.json",
                                    {"device": cfg["device"], "measured": results,
                                     "at": time.time()})
            print(f"nthmc: auto device -> {cfg['device']} "
                  f"({best['steps_per_second']:,.0f} steps/s complete training)")
        else:
            cfg["device"] = "cpu"
        if view is not None:
            view.set_meta(device=cfg["device"])

    fresh = bool(getattr(args, "fresh", False))
    resume_path = None
    if not fresh:
        # train continues from latest checkpoint unless --fresh
        row = ckpt.latest_valid_checkpoint()
        if row:
            try:
                from .engine import Trainer
                if view is not None:
                    view.set_stage(f"loading checkpoint {row['file']}")
                trainer = Trainer.from_checkpoint(
                    cfg, Path(row["path"]),
                    stage_cb=view.set_stage if view is not None else None)
                holder["trainer"] = trainer
                print(f"nthmc: resuming from {row['file']} (step {row.get('step')})")
                return _run_with_dashboard(trainer, cfg)
            except Exception as exc:
                print(f"nthmc: checkpoint load failed ({exc}); use --fresh to start over",
                      file=sys.stderr)
                return 3

    from .engine import Trainer
    if view is not None:
        view.set_stage("initializing trainer")
    trainer = Trainer(cfg, stage_cb=view.set_stage if view is not None else None)
    holder["trainer"] = trainer
    return _run_with_dashboard(trainer, cfg)


def _run_with_dashboard(trainer, cfg) -> int:
    backend = cfg.get("device", "cpu")
    actor_backend = "hybrid" if backend in ("hybrid", "gpu-openvino") else backend
    try:
        status = trainer.run(actor_backend=actor_backend)
    except KeyboardInterrupt:
        try:
            trainer._interrupted = True
            status = trainer.status_dict()
        except Exception:
            status = {}
    except Exception:
        import traceback
        try:
            log = paths.log_dir() / "nthmc-error.log"
            with open(log, "a", encoding="utf-8") as f:
                f.write(f"\n=== {time.strftime('%Y-%m-%d %H:%M:%S')} ===\n")
                traceback.print_exc(file=f)
            print(f"nthmc: fatal error logged to {log}", file=sys.stderr)
        except Exception:
            pass
        raise
    st = status.get("state", "done")
    m = status.get("matches", {})
    print(f"\nnthmc: {st} | steps={status.get('lifetime_steps', 0):,} "
          f"sps={status.get('avg_steps_per_second') or 0:,.1f} "
          f"matches={m.get('completed', 0)} W/L/D={m.get('wins',0)}/{m.get('losses',0)}/{m.get('draws',0)}")
    ck = status.get("checkpoint") or {}
    if ck.get("file"):
        print(f"nthmc: final checkpoint {ck['file']} (recoverable step {status.get('recoverable_step')})")
    return 0 if st in ("training", "done") or status else 1


def cmd_resume(args) -> int:
    cfg_live = not getattr(args, "no_dashboard", False)
    view, holder = _start_live_dashboard({"live": cfg_live, "model": getattr(args, "model", None),
                                          "device": getattr(args, "device", None),
                                          "opponent": getattr(args, "opponent", None)})
    try:
        return _cmd_resume_inner(args, view, holder)
    finally:
        if view is not None:
            view.stop()


def _cmd_resume_inner(args, view, holder: dict) -> int:
    overrides = {}
    for key in ("duration", "steps", "opponent", "model", "device"):
        val = getattr(args, key, None)
        if val is not None:
            overrides[key] = val
    if getattr(args, "selfplay", False):
        overrides["opponent"] = "selfplay"
    row = ckpt.latest_valid_checkpoint()
    rows = [r for r in ckpt.list_checkpoints() if r["valid"]]
    pinned = [r for r in ckpt.list_checkpoints(paths.pinned_dir()) if r["valid"]]
    all_rows = sorted(rows + pinned, key=lambda r: r["created"] or 0)
    if not all_rows:
        # Scan everything including league snapshots.
        for d in (paths.league_dir(),):
            all_rows += [r for r in ckpt.list_checkpoints(d) if r["valid"]]
        all_rows.sort(key=lambda r: r["created"] or 0)
    if not all_rows:
        print("nthmc: no valid checkpoints found. All checkpoint files are missing or corrupt.",
              file=sys.stderr)
        if args.yes or input("Start fresh training anyway? [y/N] ").strip().lower() == "y":
            ns = argparse.Namespace(**{k: getattr(args, k) for k in vars(args)})
            ns.fresh = True
            ns.force = getattr(args, "force", False)
            return cmd_train(ns)
        return 3
    latest = all_rows[-1]
    invalid = [r for r in ckpt.list_checkpoints() + ckpt.list_checkpoints(paths.pinned_dir())
               if not r["valid"]]
    if invalid:
        print(f"nthmc: warning - {len(invalid)} corrupt checkpoint(s) skipped; "
              f"using newest valid: {latest['file']}")

    cfg = {"model": overrides.get("model"), "device": overrides.get("device"),
           "opponent": overrides.get("opponent"), "duration_s": None,
           "max_steps": None, "arenas": getattr(args, "arenas", None),
           "workers": getattr(args, "workers", None), "rollout_ticks": None,
           "seed": None, "live": not getattr(args, "no_dashboard", False)}
    cfg["duration_s"] = _parse_duration(overrides.get("duration"))
    cfg["max_steps"] = _parse_steps(overrides.get("steps"))
    if cfg["arenas"] is not None:
        cfg["arenas"] = int(cfg["arenas"])
    if cfg["workers"] is not None:
        cfg["workers"] = int(cfg["workers"])
    # Only inject opponent groups when the opponent is explicitly overridden;
    # otherwise the saved run's groups are restored by from_checkpoint.
    if cfg["opponent"]:
        n_arenas = cfg["arenas"] or 256
        n_workers = cfg["workers"] or 4
        cfg["opponent_groups"] = [g.__dict__ for g in
                                  O.parse_opponent_spec(cfg["opponent"], n_arenas, n_workers)]

    running = _trainer_running()
    if running:
        print(f"nthmc: training already running (pid {running['pid']}); use `nthmc stop` first.",
              file=sys.stderr)
        return 2

    from .engine import Trainer
    try:
        if view is not None:
            view.set_stage(f"loading checkpoint {latest['file']}")
        trainer = Trainer.from_checkpoint(
            cfg, Path(latest["path"]),
            stage_cb=view.set_stage if view is not None else None)
        holder["trainer"] = trainer
        print(f"nthmc: resumed {latest['file']} -> step {trainer.steps:,}, "
              f"updates {trainer.updates}, lifetime matches {trainer.match_stats.completed:,}")
        return _run_with_dashboard(trainer, trainer.cfg)
    except Exception as exc:
        print(f"nthmc: resume failed: {exc}", file=sys.stderr)
        return 3


def cmd_pause(args) -> int:
    running = _trainer_running()
    if not running:
        print("nthmc: no training session is running.", file=sys.stderr)
        return 2
    paths.write_json_atomic(paths.control_path(), {"pause": True})
    print(f"nthmc: pause requested (pid {running['pid']})")
    return 0


def cmd_stop(args) -> int:
    running = _trainer_running()
    if not running:
        print("nthmc: no training session is running.", file=sys.stderr)
        return 2
    paths.write_json_atomic(paths.control_path(), {"stop": True})
    print(f"nthmc: graceful stop requested (pid {running['pid']}); checkpoint will be saved")
    return 0


def cmd_save(args) -> int:
    running = _trainer_running()
    if not running:
        print("nthmc: no training session is running; nothing to save.", file=sys.stderr)
        return 2
    paths.write_json_atomic(paths.control_path(), {"save": True})
    print("nthmc: checkpoint save requested")
    return 0


def cmd_status(args) -> int:
    st = paths.read_json(paths.status_path())
    if not st:
        running = _trainer_running()
        if running:
            print(f"nthmc: trainer running (pid {running['pid']}) but status not yet written.")
        else:
            print("nthmc: no active training session.")
        return 0
    keep = ["state", "architecture", "device", "elapsed_s", "session_steps",
            "lifetime_steps", "steps_per_second", "avg_steps_per_second",
            "percent_done", "remaining_s", "iteration", "updates", "learning_rate",
            "policy_loss", "critic_loss", "entropy", "ppo_kl", "cpu_percent",
            "gpu_util_percent", "ram_used_gb", "checkpoint", "pid"]
    out = {k: st.get(k) for k in keep}
    out["matches"] = {k: st.get("matches", {}).get(k) for k in
                      ("completed", "wins", "losses", "draws", "win_rate",
                       "current_win_streak", "longest_win_streak")}
    print(json.dumps(out, indent=2, default=str))
    return 0


def cmd_checkpoints(args) -> int:
    rows = []
    for label, d in (("auto", paths.checkpoint_dir()), ("pinned", paths.pinned_dir()),
                     ("league", paths.league_dir())):
        for r in ckpt.list_checkpoints(d):
            r["group"] = label
            rows.append(r)
    rows.sort(key=lambda r: r["created"] or 0)
    if not rows:
        print("nthmc: no checkpoints found.")
        return 0
    print(f"{'file':<28} {'group':<7} {'step':>12} {'MB':>8} {'valid':<6} {'created':<20}")
    for r in rows[-30:]:
        created = time.strftime("%m-%d %H:%M:%S", time.localtime(r["created"] or 0))
        print(f"{r['file']:<28} {r['group']:<7} {str(r['step']):>12} "
              f"{r['bytes']/1048576:>8.1f} {str(r['valid']):<6} {created:<20}"
              + ("" if r["valid"] else f"  ({r['error']})"))
    return 0


def cmd_stats(args) -> int:
    row = ckpt.latest_valid_checkpoint()
    if not row:
        print("nthmc: no checkpoints yet.")
        return 0
    state = ckpt.load_checkpoint(Path(row["path"]))
    ms = state.get("match_stats") or {}
    from .stats import MatchStats
    m = MatchStats.from_state(ms).to_dict()
    out = {
        "checkpoint": row["file"], "step": state.get("steps"),
        "updates": state.get("updates"),
        "architecture": (state.get("meta") or {}).get("architecture"),
        "matches": m,
    }
    print(json.dumps(out, indent=2, default=str))
    return 0


def cmd_config(args) -> int:
    cfg = {}
    row = ckpt.latest_valid_checkpoint()
    saved = None
    if row:
        try:
            state = ckpt.load_checkpoint(Path(row["path"]))
            saved = (state.get("meta") or {}).get("config")
        except Exception:
            pass
    out = {"defaults": cfg, "saved_checkpoint_config": saved,
           "resolved_device": _resolve_device(cfg) if cfg else None,
           "paths": {"root": str(paths.project_root()), "data": str(paths.data_dir()),
                     "checkpoints": str(paths.checkpoint_dir())}}
    print(json.dumps(out, indent=2, default=str))
    return 0


def cmd_benchmark(args) -> int:
    print("nthmc benchmark: complete training throughput probe")
    arch_key = getattr(args, "model", None) or "speed"
    arch_name = M.ARCH_ALIASES.get(arch_key.lower(), arch_key)
    spec = M.load_configs()["variants"][arch_name]
    arenas = int(getattr(args, "arenas", None) or 256)
    backend = getattr(args, "device", None) or "cpu"
    print(f"architecture={arch_name} arenas={arenas} backend={backend}")

    # 1) Pure simulator throughput.
    try:
        from nthpvp import Simulator
        sim = Simulator(arenas, 4, 16.0, 16.0)
        idle = [(0, 0, False, False, False, 0.0, 0.0)] * (arenas * 2)
        t = time.perf_counter()
        for _ in range(200):
            sim.step(idle)
        sim_sps = arenas * 200 / (time.perf_counter() - t)
        print(f"simulator-only:        {sim_sps:>12,.2f} arena-steps/s")
    except Exception as exc:
        sim_sps = None
        print(f"simulator-only:        failed ({exc})")

    # 2) Complete training probe (rollout + inference + PPO update + checkpointing cadence).
    try:
        res = _probe_backend(arch_key, spec, "cpu" if backend == "cpu" else backend,
                             arenas=arenas, rollout_ticks=128, iterations=2)
        sps = res["steps_per_second"]
        ratio = sps / REFERENCE_CPU_SPS if arch_key.lower() == "speed" else None
        print(f"complete training:     {sps:>12,.2f} steps/s  (steps={res['steps']}, {res['elapsed']:.1f}s)")
        if ratio:
            print(f"vs reference 9632.70:  {ratio:.3f}x")
    except Exception as exc:
        print(f"complete training:     failed ({exc})")
    return 0


def cmd_evaluate(args) -> int:
    from .evalcmd import run_evaluate
    res = run_evaluate(args.checkpoint, args.opponent, int(args.matches),
                       int(args.arenas or 128), int(args.workers or 4),
                       max_ticks=int(args.max_ticks or 1200),
                       trace_out=args.trace)
    print(json.dumps(res, indent=2, default=str))
    return 0


def cmd_replay(args) -> int:
    from .replaycmd import record_match
    ckpt_arg = args.checkpoint or ("latest" if args.latest else None)
    res = record_match(ckpt_arg, args.opponent, seed=int(args.seed or 4242),
                       max_ticks=int(args.max_ticks or 1200), render=not args.no_render,
                       camera=args.camera, resolution=args.resolution)
    print(json.dumps(res, indent=2, default=str))
    return 0


def cmd_doctor(args) -> int:
    checks = []

    def add(name, ok, detail=""):
        checks.append({"check": name, "ok": bool(ok), "detail": detail})

    add("python", sys.version_info >= (3, 10), sys.version.split()[0])
    try:
        import torch
        add("torch", True, torch.__version__ + ("+cpu" if not torch.cuda.is_available() else "+cuda"))
    except Exception as exc:
        add("torch", False, repr(exc))
    try:
        import numpy
        add("numpy", True, numpy.__version__)
    except Exception as exc:
        add("numpy", False, repr(exc))
    try:
        import psutil
        add("psutil", True, psutil.__version__)
    except Exception as exc:
        add("psutil", False, repr(exc))
    try:
        import nthpvp
        s = nthpvp.Simulator(2, 1)
        s.set_opponent("theo_hard_reconstructed")
        s.reset(1)
        add("native simulator", True, "nthpvp._native OK (theo_hard_reconstructed supported)")
    except Exception as exc:
        add("native simulator", False, repr(exc))
    try:
        import openvino
        devs = telemetry.openvino_devices()
        add("openvino", bool(devs), f"{openvino.__version__} devices={devs}")
    except Exception as exc:
        add("openvino", False, repr(exc))
    add("cuda", True, "available" if telemetry.cuda_available() else "unavailable (cpu torch; GPU via OpenVINO hybrid)")
    add("iris-xe-gpu", "GPU" in telemetry.openvino_devices(), telemetry.gpu_name() or "no OpenVINO GPU")
    add("project root", paths.project_root().exists(), str(paths.project_root()))
    ckpts = ckpt.list_checkpoints()
    valid = [c for c in ckpts if c["valid"]]
    add("checkpoints", True, f"{len(valid)} valid / {len(ckpts)} total")
    lock = _trainer_running()
    add("single instance", True, f"trainer pid {lock['pid']}" if lock else "no trainer running")
    status = paths.read_json(paths.status_path())
    add("status file", True, "present" if status else "none yet (created on first train run)")
    mem = telemetry.process_memory_mb()
    add("memory", True, f"{mem:.0f} MB process RSS")

    allok = all(c["ok"] for c in checks if c["check"] not in ("checkpoints",))
    for c in checks:
        mark = "OK " if c["ok"] else "FAIL"
        print(f"[{mark}] {c['check']:<22} {c['detail']}")
    print(f"nthmc doctor: {'PASS' if allok else 'ISSUES FOUND'}")
    return 0 if allok else 1


def cmd_help(args) -> int:
    build_parser().print_help()
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="nthmc",
        description="NthMC - native Windows neural training CLI for NTH-Hybrid-Lite V2 Minecraft PvP",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""examples:
  nthmc train --duration 30m --opponent hard
  nthmc train --steps 30M --model speed --device auto
  nthmc train --selfplay
  nthmc resume --duration 30m --opponent hard --device hybrid
  nthmc pause / nthmc stop / nthmc save / nthmc status
  nthmc evaluate --opponent hard --matches 1000
  nthmc replay --latest --opponent hard
  nthmc benchmark / nthmc checkpoints / nthmc stats / nthmc config / nthmc doctor""")
    sub = p.add_subparsers(dest="command")

    def common(sp):
        sp.add_argument("--model", choices=["speed", "balanced", "max"], default=None,
                        help="architecture (default: speed)")
        sp.add_argument("--device", choices=["cpu", "gpu", "hybrid", "auto"], default=None,
                        help="execution backend (default: auto)")
        sp.add_argument("--arenas", type=int, default=None)
        sp.add_argument("--workers", type=int, default=None)
        sp.add_argument("--rollout-ticks", type=int, default=None)
        sp.add_argument("--seed", type=int, default=None)
        sp.add_argument("--no-dashboard", action="store_true")

    sp = sub.add_parser("train", help="start or continue training")
    common(sp)
    sp.add_argument("--duration", help="e.g. 30s, 30m, 2h")
    sp.add_argument("--steps", help="e.g. 500K, 30M, 1B")
    sp.add_argument("--opponent", default=None,
                    help="easy|medium|hard|adaptive|random|selfplay|league|latest|<checkpoint>")
    sp.add_argument("--selfplay", action="store_true")
    sp.add_argument("--fresh", action="store_true", help="ignore existing checkpoints")
    sp.add_argument("--force", action="store_true", help="override running-instance check")

    sp = sub.add_parser("resume", help="resume from newest valid checkpoint")
    common(sp)
    sp.add_argument("--duration")
    sp.add_argument("--steps")
    sp.add_argument("--opponent", default=None)
    sp.add_argument("--selfplay", action="store_true")
    sp.add_argument("--yes", "-y", action="store_true", help="confirm fresh start if all checkpoints invalid")

    sub.add_parser("pause", help="pause running training")
    sub.add_parser("stop", help="graceful stop with checkpoint save")
    sub.add_parser("save", help="request immediate checkpoint")
    sub.add_parser("status", help="show live training status")
    sub.add_parser("checkpoints", help="list checkpoints")
    sub.add_parser("stats", help="show lifetime statistics from latest checkpoint")
    sub.add_parser("config", help="show effective configuration")
    sub.add_parser("doctor", help="environment diagnostics")
    sub.add_parser("help", help="show this help")

    sp = sub.add_parser("benchmark", help="measure training throughput")
    common(sp)
    sp.set_defaults(model="speed", device="cpu", arenas=256)

    sp = sub.add_parser("evaluate", help="evaluate checkpoint vs opponent (weights unmodified)")
    sp.add_argument("checkpoint", nargs="?", default=None, help="checkpoint file or name (default: latest)")
    sp.add_argument("--opponent", default="hard")
    sp.add_argument("--matches", type=int, default=100)
    sp.add_argument("--arenas", type=int, default=128)
    sp.add_argument("--workers", type=int, default=4)
    sp.add_argument("--max-ticks", type=int, default=1200)
    sp.add_argument("--trace", default=None, help="write replay trace JSON for renderer")

    sp = sub.add_parser("replay", help="record a match replay")
    sp.add_argument("checkpoint", nargs="?", default=None)
    sp.add_argument("--latest", action="store_true")
    sp.add_argument("--opponent", default="hard")
    sp.add_argument("--seed", type=int, default=4242)
    sp.add_argument("--max-ticks", type=int, default=1200)
    sp.add_argument("--camera", default="spectator",
                    choices=["spectator", "third", "cinematic", "orbit", "top",
                             "first_left", "first_right", "third_left", "third_right"])
    sp.add_argument("--resolution", default="720p", choices=["720p", "1080p"])
    sp.add_argument("--no-render", action="store_true")
    return p


COMMANDS = {
    "train": cmd_train, "resume": cmd_resume, "pause": cmd_pause, "stop": cmd_stop,
    "save": cmd_save, "status": cmd_status, "checkpoints": cmd_checkpoints,
    "stats": cmd_stats, "config": cmd_config, "benchmark": cmd_benchmark,
    "evaluate": cmd_evaluate, "replay": cmd_replay, "doctor": cmd_doctor,
    "help": cmd_help,
}


def main(argv=None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if not args.command:
        parser.print_help()
        return 0
    try:
        return COMMANDS[args.command](args)
    except KeyboardInterrupt:
        print("\nnthmc: interrupted", file=sys.stderr)
        return 130
    except Exception as exc:
        print(f"nthmc: error: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
