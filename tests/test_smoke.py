"""Smoke tests for the Colab deployment package (CPU-only, CI-safe)."""
from __future__ import annotations

import os
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
os.environ.setdefault("NTHMC_ROOT", str(ROOT))


def test_native_simulator_import_and_step():
    from nthpvp import Simulator

    sim = Simulator(4, 2)
    obs = sim.reset(11)
    assert len(obs) == 8
    nxt, rew, done = sim.step([(0, 0, False, False, False, 0.0, 0.0)] * 8)
    assert len(nxt) == 8 and len(rew) == 8 and len(done) == 4
    arena_ticks, agent_steps, state_bytes = sim.benchmark(4)
    assert arena_ticks > 0 and agent_steps > 0 and state_bytes > 0


def test_model_variants_parameter_counts():
    from nthmc import model as M

    for key, expected in (("speed", 173474), ("balanced", 390183), ("max", 493003)):
        model = M.build_model(key).eval()
        total = sum(p.numel() for p in model.parameters())
        assert total == expected, (key, total, expected)


def test_opponent_specs():
    from nthmc import opponents as O

    easy = O.parse_opponent_spec("easy", 16, 4)[0]
    assert easy.native == "reference_chaser" and easy.equipment["armor"] == 20.0
    hard = O.parse_opponent_spec("hard", 16, 4)[0]
    assert hard.native == "hard_varied"
    assert O.parse_opponent_spec("medium", 16, 4)[0].native == "medium_varied"
    league = O.parse_opponent_spec("league", 48, 4)
    assert len(league) == 3
    sp = O.parse_opponent_spec("selfplay", 16, 4)[0]
    assert sp.kind == "neural" and sp.name == "selfplay"


def test_tiny_ppo_run_and_checkpoint(tmp_path, monkeypatch):
    """Genuine PPO smoke: a few iterations must update weights and checkpoint."""
    import torch
    from nthmc import checkpoint as ckpt, opponents as O, paths
    from nthmc.engine import Trainer

    data = tmp_path / "nthmc-data"
    monkeypatch.setattr(paths, "data_dir", lambda: data)
    monkeypatch.setattr(paths, "checkpoint_dir", lambda: data / "checkpoints")
    monkeypatch.setattr(paths, "league_dir", lambda: data / "checkpoints" / "league")
    monkeypatch.setattr(paths, "pinned_dir", lambda: data / "checkpoints" / "pinned")
    monkeypatch.setattr(paths, "run_dir", lambda: data / "run")
    monkeypatch.setattr(paths, "status_path", lambda: data / "run" / "status.json")
    monkeypatch.setattr(paths, "control_path", lambda: data / "run" / "control.json")
    monkeypatch.setattr(paths, "lock_path", lambda: data / "run" / "lock.json")

    arenas, ticks = 4, 8
    groups = O.parse_opponent_spec("easy", arenas, 1)
    cfg = {
        "model": "speed", "device": "cpu", "torch_device": "cpu", "amp": "off",
        "opponent": "easy", "duration_s": None, "max_steps": arenas * ticks * 2,
        "arenas": arenas, "workers": 1, "rollout_ticks": ticks, "seed": 3,
        "match_timeout_ticks": 400, "checkpoint_interval_s": 9999.0,
        "snapshot_every": 0, "league_pool": 8, "mirror_decay": 0.995,
        "live": False, "no_save": False, "total_steps_estimate": arenas * ticks * 2,
        "opponent_groups": [g.__dict__ for g in groups],
    }
    trainer = Trainer(cfg)
    before = {k: v.detach().clone() for k, v in trainer.learner.state_dict().items()}
    status = trainer.run(actor_backend="cpu")
    assert trainer.steps >= arenas * ticks
    assert trainer.updates >= 1
    after = trainer.learner.state_dict()
    assert any(not torch.equal(before[k].cpu(), after[k].cpu()) for k in before)
    assert status["state"] in ("training", "done") or status.get("lifetime_steps")
    latest = ckpt.latest_valid_checkpoint()
    assert latest is not None and latest["valid"]
    state = ckpt.load_checkpoint(Path(latest["path"]))
    assert state["meta"]["format"] == ckpt.FORMAT
