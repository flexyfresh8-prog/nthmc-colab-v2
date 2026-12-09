from __future__ import annotations

import json
import math
import time
from pathlib import Path

import numpy as np
import torch

from . import checkpoint as ckpt
from . import model as M, opponents as O, paths, stats as S


def wilson_ci(wins: int, n: int, z: float = 1.96) -> tuple[float, float] | None:
    if n == 0:
        return None
    p = wins / n
    denom = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return max(0.0, centre - half), min(1.0, centre + half)


def resolve_checkpoint(arg: str | None) -> Path:
    if arg and arg != "latest":
        p = Path(arg)
        if not p.is_absolute():
            p = paths.project_root() / p
        if not p.exists():
            # Try inside checkpoint dirs by name.
            for d in (paths.checkpoint_dir(), paths.pinned_dir(), paths.league_dir()):
                cand = d / arg
                if cand.exists():
                    return cand
                cand = d / f"{arg}.pt"
                if cand.exists():
                    return cand
        if p.exists():
            return p
        raise FileNotFoundError(f"checkpoint not found: {arg}")
    row = ckpt.latest_valid_checkpoint()
    if not row:
        raise RuntimeError("no valid checkpoint found; run `nthmc train` first")
    return Path(row["path"])


def run_evaluate(checkpoint_arg: str | None, opponent: str, matches: int,
                 arenas: int, workers: int, max_ticks: int = 1200,
                 record: bool = False, seed: int = 5150,
                 trace_out: str | None = None,
                 model_override=None, norm_override=None,
                 arena_width: float = 16.0, arena_depth: float = 16.0) -> dict:
    path = resolve_checkpoint(checkpoint_arg)
    state = ckpt.load_checkpoint(path)
    meta = state.get("meta", {})
    arch = meta.get("architecture") or "NTH-Lite-Speed"
    spec = M.load_configs()["variants"][arch]
    if model_override is not None:
        model = model_override
        norm = norm_override
    else:
        model = M.build_model(arch).eval()
        model.load_state_dict(state["model"])
        for p in model.parameters():
            p.requires_grad_(False)
        norm_state = state.get("norm")
        from .engine import RunningNorm
        norm = RunningNorm.from_state(norm_state) if norm_state else None

    from nthpvp import Simulator

    # Resolve opponent: native difficulty or neural checkpoint.
    groups = O.parse_opponent_spec(opponent, arenas, workers)
    if len(groups) != 1:
        raise ValueError("evaluate supports a single opponent group")
    gspec = groups[0]
    sim = Simulator(arenas, workers,
                    arena_width or gspec.arena_width or 16.0,
                    arena_depth or gspec.arena_depth or 16.0)
    opp_model = None
    opp_hidden = None
    if gspec.kind == "neural":
        target = gspec.neural_weights
        if target in (None, "latest", "best", "checkpoint", "historical"):
            opp_path = resolve_checkpoint("latest")
        else:
            opp_path = Path(str(target))
            if not opp_path.is_absolute():
                opp_path = paths.project_root() / opp_path
        ostate = ckpt.load_checkpoint(opp_path)
        oarch = ostate.get("meta", {}).get("architecture") or arch
        opp_model = M.build_model(oarch).eval()
        opp_model.load_state_dict(ostate["model"])
        for p in opp_model.parameters():
            p.requires_grad_(False)
        sim.set_opponent("none")
    else:
        sim.set_opponent(gspec.native or "reference_chaser")
        if gspec.equipment:
            eq = gspec.equipment
            sim.set_equipment(1, eq["attack_damage"], eq["attack_speed"],
                              eq["armor"], eq["toughness"], eq["knockback_resistance"])

    hidden = None
    stats = S.MatchStats()
    stats.begin_session()
    obs = np.asarray(sim.reset(seed), dtype=np.float32).reshape(arenas, 2, 32)
    done_mask = np.zeros(arenas, dtype=bool)
    dmg = np.zeros(arenas); taken = np.zeros(arenas); attacks = np.zeros(arenas)
    hit_events = np.zeros(arenas)
    completed = 0
    started = time.time()
    trace_frames = [] if trace_out else None

    while completed < matches:
        obs32 = obs[:, 0, :].copy()
        if norm is not None:
            xn = norm.normalize(obs32.reshape(-1, 32))
        else:
            xn = obs32
        x = M.obs_to_tensor(xn)
        with torch.no_grad():
            out = model(x, state=hidden, tactical=True)
            hidden = out["state"]
            actions, _, _, _ = M.sample_actions_torch(out["policy"].detach(), deterministic=True)
        opp_actions = None
        if opp_model is not None:
            b = arenas
            xo = np.zeros((b, 96), dtype=np.float32)
            xo[:, :32] = (norm.normalize(obs[:, 1, :].reshape(-1, 32)) if norm is not None
                          else obs[:, 1, :])
            with torch.no_grad():
                oout = opp_model(torch.from_numpy(xo), state=opp_hidden, tactical=True)
                opp_hidden = oout["state"]
                opp_actions = M.logits_to_actions_numpy(oout["policy"].numpy(), deterministic=True)
        combined = []
        for i, a in enumerate(actions):
            oa = opp_actions[i] if opp_actions else (0, 0, False, False, False, 0.0, 0.0)
            combined.extend([a, oa])
        nxt, reward, done = sim.step(combined)
        nxt = np.asarray(nxt, dtype=np.float32).reshape(arenas, 2, 32)
        done = np.asarray(done, dtype=bool)
        reward = np.asarray(reward, dtype=np.float32)
        rew0 = reward[0::2]
        dmg += nxt[:, 0, 28]
        taken += nxt[:, 0, 29]
        attacks += np.array([1 if a[4] else 0 for a in actions], dtype=np.float64)
        hits = (nxt[:, 0, 30] > 0.5)
        hit_events += hits.astype(np.float64)
        newly = done & ~done_mask
        for ai in np.nonzero(newly)[0]:
            h0, h1 = float(nxt[ai, 0, 8]), float(nxt[ai, 1, 8])
            if h0 > 0 and h1 <= 0:
                r = "win"
            elif h0 <= 0 and h1 > 0:
                r = "loss"
            else:
                r = "draw"
            stats.record(r, gspec.label or opponent, float(dmg[ai]), float(taken[ai]),
                         bool(hit_events[ai] > 0), bool(attacks[ai] > 0), int(sim.tick),
                         h0 if r == "win" else None,
                         attacks=int(attacks[ai]), hits=int(hit_events[ai]))
            dmg[ai] = taken[ai] = attacks[ai] = hit_events[ai] = 0.0
            completed += 1
            if completed >= matches:
                break
        done_mask = done.copy()
        if trace_frames is not None and len(trace_frames) < 4000:
            try:
                ts = np.asarray(sim.get_trace_state(), dtype=np.float64).reshape(arenas, 2, -1)
                ev = []
                for p in range(2):
                    ev.append({"damage_dealt": float(nxt[0, p, 28]),
                               "damage_taken": float(nxt[0, p, 29]),
                               "hit": bool(nxt[0, p, 30] > 0.5),
                               "critical": bool(nxt[0, p, 31] > 0.5)})
                trace_frames.append({
                    "tick": int(sim.tick),
                    "before": obs[0].tolist(), "after": nxt[0].tolist(),
                    "actions": [list(a) for a in combined[0:2]],
                    "state_before": None, "state_after": ts[0].tolist(),
                    "rewards": [float(reward[0]), float(reward[1])],
                    "events": ev, "terminated": bool(done[0]),
                })
            except Exception:
                pass
        obs = nxt
        epoch_over = done.all() or sim.tick >= max_ticks
        if epoch_over:
            # Force epoch reset; unfinished survivors count as draws (timeout rule).
            for ai in np.nonzero(~done_mask)[0]:
                stats.record("draw", gspec.label or opponent, float(dmg[ai]), float(taken[ai]),
                             bool(hit_events[ai] > 0), bool(attacks[ai] > 0), int(sim.tick), None,
                             attacks=int(attacks[ai]), hits=int(hit_events[ai]))
                dmg[ai] = taken[ai] = attacks[ai] = hit_events[ai] = 0.0
                completed += 1
                if completed >= matches:
                    break
            if completed >= matches:
                break
            obs = np.asarray(sim.reset(seed + sim.tick + 1), dtype=np.float32).reshape(arenas, 2, 32)
            done_mask[:] = False
            hidden = None
            opp_hidden = None

    elapsed = time.time() - started
    m = stats.to_dict()
    decided = m["wins"] + m["losses"]
    wr = m["wins"] / max(1, m["completed"])
    ci = wilson_ci(m["wins"], m["completed"])
    result = {
        "checkpoint": str(path),
        "architecture": arch,
        "parameters": M.PARAM_COUNTS.get(arch.split("-")[-1].lower(), meta.get("parameters")),
        "opponent": opponent,
        "matches": m["completed"],
        "wins": m["wins"],
        "losses": m["losses"],
        "draws": m["draws"],
        "win_rate": wr,
        "win_rate_decisive": m["wins"] / max(1, decided),
        "ci95": ci,
        "avg_match_ticks": m["avg_match_ticks"],
        "avg_match_seconds": (m["avg_match_ticks"] or 0) / 20.0,
        "avg_damage_dealt": m["avg_damage_dealt"],
        "avg_damage_taken": m["avg_damage_taken"],
        "hit_accuracy": m["hit_accuracy"],
        "attacks_per_match": m.get("attacks_per_match"),
        "hits_per_match": m.get("hits_per_match"),
        "avg_hp_after_win": m["avg_hp_after_win"],
        "elapsed_s": elapsed,
        "matches_per_second": m["completed"] / max(elapsed, 1e-9),
        "weights_unmodified": True,
    }
    if trace_out and trace_frames:
        try:
            trace = {"metadata": {"format": "NTHPVP_TRACE_V1", "name": "nthmc-eval",
                                  "seed": seed, "tick_rate": 20,
                                  "ticks_recorded": len(trace_frames),
                                  "outcome": "eval", "left": "neural", "right": opponent},
                     "frames": trace_frames}
            Path(trace_out).write_text(json.dumps(trace), encoding="utf-8")
            result["trace"] = str(trace_out)
        except Exception as exc:
            result["trace_error"] = repr(exc)
    return result
