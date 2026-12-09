from __future__ import annotations

import json
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import torch

from . import model as M, paths
from .evalcmd import resolve_checkpoint


def record_match(checkpoint_arg: str | None, opponent: str, seed: int = 4242,
                 max_ticks: int = 1200, render: bool = True,
                 camera: str = "spectator", resolution: str = "720p") -> dict:
    path = resolve_checkpoint(checkpoint_arg)
    from . import checkpoint as ckpt
    state = ckpt.load_checkpoint(path)
    meta = state.get("meta", {})
    arch = meta.get("architecture") or "NTH-Lite-Speed"
    model = M.build_model(arch).eval()
    model.load_state_dict(state["model"])
    for p in model.parameters():
        p.requires_grad_(False)
    from .engine import RunningNorm
    norm = RunningNorm.from_state(state["norm"]) if state.get("norm") else None

    from nthpvp import Simulator
    sim = Simulator(1, 1, 16.0, 16.0)
    # Audit configuration: identical full-diamond attributes in the actual simulator.
    full_diamond = (6.0, 1.6, 20.0, 8.0, 0.0)
    sim.set_equipment(0, *full_diamond)
    sim.set_equipment(1, *full_diamond)

    from . import opponents as O
    gspec = O.parse_opponent_spec(opponent, 1, 1)[0]
    opp_model = None
    opp_hidden = None
    if gspec.kind == "neural":
        target = gspec.neural_weights
        opp_path = (resolve_checkpoint("latest") if target in (None, "latest", "best", "checkpoint", "historical")
                    else Path(str(target)))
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

    obs = np.asarray(sim.reset(seed), dtype=np.float32).reshape(1, 2, 32)
    hidden = None
    frames = []
    outcome = "timeout"
    t0 = time.time()

    for tick in range(max_ticks):
        before = obs.copy()
        state_before = np.asarray(sim.get_trace_state(), dtype=np.float64).reshape(1, 2, -1)
        obs32 = obs[:, 0, :].copy()
        xn = norm.normalize(obs32.reshape(-1, 32)) if norm else obs32
        with torch.no_grad():
            out = model(M.obs_to_tensor(xn), state=hidden, tactical=True)
            hidden = out["state"]
            left_action = M.logits_to_actions_numpy(out["policy"].numpy(), deterministic=True)[0]
        if opp_model is not None:
            xo = np.zeros((1, 96), dtype=np.float32)
            xo[:, :32] = norm.normalize(obs[:, 1, :].reshape(-1, 32)) if norm else obs[:, 1, :]
            with torch.no_grad():
                oout = opp_model(torch.from_numpy(xo), state=opp_hidden, tactical=True)
                opp_hidden = oout["state"]
                right_action = M.logits_to_actions_numpy(oout["policy"].numpy(), deterministic=True)[0]
        elif gspec.native:
            right_action = (0, 0, False, False, False, 0.0, 0.0)  # native policy controls slot 1
        else:
            right_action = (0, 0, False, False, False, 0.0, 0.0)

        after_raw, reward, done = sim.step([left_action, right_action])
        # Native opponents replace slot 1 inside Simulator.step(). Record the
        # actions actually applied, never the caller's placeholder tuple.
        applied_actions = sim.get_last_actions()
        after = np.asarray(after_raw, dtype=np.float32).reshape(1, 2, 32)
        obs = after
        ts = np.asarray(sim.get_trace_state(), dtype=np.float64).reshape(1, 2, -1)
        events = [{"damage_dealt": float(after[0, p, 28]),
                   "damage_taken": float(after[0, p, 29]),
                   "hit": bool(after[0, p, 30] > 0.5),
                   "critical": bool(after[0, p, 31] > 0.5)} for p in range(2)]
        frames.append({
            "tick": tick + 1,
            "before": before[0].tolist(), "after": after[0].tolist(),
            "actions": [list(applied_actions[0]), list(applied_actions[1])],
            "requested_actions": [list(left_action), list(right_action)],
            "state_before": state_before[0].tolist(), "state_after": ts[0].tolist(),
            "rewards": [float(reward[0]), float(reward[1])],
            "events": events, "terminated": bool(done[0]),
        })
        if bool(done[0]):
            h0, h1 = float(after[0, 0, 8]), float(after[0, 1, 8])
            outcome = "left_win" if h0 > 0 and h1 <= 0 else ("right_win" if h1 > 0 and h0 <= 0 else "draw")
            break

    name = f"nthmc-{int(time.time())}"
    trace_path = paths.replays_dir() / f"{name}.json"
    trace = {"metadata": {
        "format": "NTHPVP_TRACE_V1", "name": name, "seed": seed, "tick_rate": 20,
        "max_ticks": max_ticks, "ticks_recorded": len(frames), "outcome": outcome,
        "left": "neural", "right": opponent, "left_checkpoint": str(path),
        "architecture": arch,
        "equipment": {"attack_damage": 6.0, "attack_speed": 1.6, "armor": 20.0, "toughness": 8.0, "knockback_resistance": 0.0},
        "state_layout": {"indices": {"health": 8, "yaw": 6, "pitch": 7}},
    }, "frames": frames}
    trace_path.write_text(json.dumps(trace), encoding="utf-8")

    result = {"trace": str(trace_path), "ticks": len(frames), "outcome": outcome,
              "record_seconds": time.time() - t0}

    if render:
        root = paths.project_root()
        output = paths.replays_dir() / f"{name}.mp4"
        renderer = root / "render_replay.py"
        cmd = [sys.executable, str(renderer), str(trace_path), "--output", str(output),
               "--camera", camera, "--resolution", resolution, "--fps", "30",
               "--speed", "1.0", "--backend", "auto"]
        try:
            proc = subprocess.run(cmd, capture_output=True, text=True, timeout=600,
                                  cwd=str(root))
            result["render"] = {"output": str(output), "returncode": proc.returncode,
                                "stdout": proc.stdout[-2000:], "stderr": proc.stderr[-2000:]}
            if proc.returncode != 0:
                result["render"]["error"] = "renderer failed; trace JSON is still usable"
        except Exception as exc:
            result["render"] = {"error": repr(exc)}
    return result
