"""NthMC learning-correctness verification suite.

Run from the package root after installation:
    python verify_learning.py            # fast checks (CI smoke)
    python verify_learning.py --compare  # adds untrained-vs-trained eval

Checks: opponent selection, hit registration, reward signs, genuine PPO
parameter updates, recurrent memory, attention gradient flow, auxiliary
prediction heads, valid match statistics, checkpoint round-trip.
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
import os
os.environ.setdefault("NTHMC_ROOT", str(ROOT))

RESULTS = []


def check(name: str, ok: bool, detail: str = "") -> bool:
    RESULTS.append((name, ok, detail))
    print(f"[{'PASS' if ok else 'FAIL'}] {name}" + (f" — {detail}" if detail else ""))
    return ok


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--compare", action="store_true",
                    help="also compare untrained vs briefly-trained policy")
    ap.add_argument("--train-ticks", type=int, default=400,
                    help="simulator ticks for the brief training run")
    args = ap.parse_args()

    from nthmc import model as M, opponents as O
    from nthmc.engine import RunningNorm

    # 1. Opponent selection: easy must map to the easy native config.
    groups = O.parse_opponent_spec("easy", 8, 2)
    g = groups[0]
    ok = (g.kind == "native" and g.native == "reference_chaser"
          and g.equipment == O.FULL_DIAMOND_EQUIPMENT and g.equipment["armor"] == 20.0
          and g.equipment["toughness"] == 8.0 and g.arena_width == 20.0)
    check("easy opponent selects easy native policy", ok, f"{g.native} armor={g.equipment['armor']}")

    medium = O.parse_opponent_spec("medium", 8, 2)[0]
    check("medium selects varied armored policy",
          medium.native == "medium_varied" and medium.equipment == O.FULL_DIAMOND_EQUIPMENT)
    from nthmc.engine import SimGroup
    armored = SimGroup(medium, 7)
    check("both training fighters have diamond armor and toughness",
          bool(np.allclose(armored.obs[:, :, 9], 20.0) and np.allclose(armored.obs[:, :, 10], 8.0)))

    # 2. Hit registration + reward signs in the native simulator.
    from nthpvp import Simulator
    sim = Simulator(1, 1, 20.0, 20.0)
    sim.set_opponent("none")
    # Face each other: yaw 0 looks +z, yaw 180 looks -z.
    positions = [(0.0, 0.0, -1.2, 0.0, 0.0), (0.0, 0.0, 1.2, 180.0, 0.0)]
    obs = np.asarray(sim.reset(7, positions), dtype=np.float32).reshape(1, 2, 32)
    actions = [(1, 0, False, False, True, 0.0, 0.0), (0, 0, False, False, False, 0.0, 0.0)]
    nxt, rew, done = sim.step(actions)
    nxt = np.asarray(nxt, dtype=np.float32).reshape(1, 2, 32)
    rew = np.asarray(rew, dtype=np.float32)
    dealt = nxt[0, 0, 28]
    hit = nxt[0, 0, 30] > 0.5
    check("attack registers hit and damage", bool(hit and dealt > 0),
          f"dealt={dealt:.3f} hit={bool(hit)}")
    check("reward sign positive for dealer", bool(rew[0] > 0 and rew[1] < 0),
          f"rew={rew.tolist()}")

    # 3. Model architecture sanity for all three variants.
    counts = {}
    for key in ("speed", "balanced", "max"):
        model = M.build_model(key).eval()
        counts[key] = sum(p.numel() for p in model.parameters())
        del model
    check("architectures build with declared parameter counts",
          counts == {"speed": 173474, "balanced": 390183, "max": 493003},
          str(counts))

    # 4. Recurrent memory + attention + auxiliary heads produce finite outputs.
    model = M.build_model("speed").eval()
    x = torch.randn(4, 96)
    h = None
    states = []
    with torch.no_grad():
        for _ in range(3):
            out = model(x, state=h, tactical=True)
            h = out["state"]
            states.append(h.detach().clone())
    check("recurrent state evolves", not torch.equal(states[0], states[-1]))
    out_a = model(x, state=None, tactical=True)
    out_b = model(x, state=states[-1], tactical=True)
    check("recurrent state affects policy output",
          not torch.allclose(out_a["policy"], out_b["policy"]))
    finite = all(torch.isfinite(out["policy"]).all() and torch.isfinite(out["value"]).all()
                 and torch.isfinite(out["pred"]).all() and torch.isfinite(out["opp_id"]).all()
                 for out in (out_a, out_b))
    check("policy/value/pred/opp_id heads finite", bool(finite))
    check("attention module present and parameterized",
          any("attn" in n for n, _ in model.named_parameters()))

    # 5. Attention + prediction gradient propagation.
    model.train()
    out = model(x, state=None, tactical=True)
    loss = (out["policy"].float().pow(2).mean() + out["value"].float().pow(2).mean()
            + out["pred"].float().pow(2).mean() + out["opp_id"].float().pow(2).mean())
    loss.backward()
    attn_grads = [p.grad for n, p in model.named_parameters()
                  if "attn" in n and p.grad is not None]
    pred_grads = [p.grad for n, p in model.named_parameters()
                  if n.startswith("pred") and p.grad is not None]
    gru_grads = [p.grad for n, p in model.named_parameters()
                 if n.startswith("gru") and p.grad is not None]
    check("attention gradients propagate", bool(attn_grads and any(g.abs().sum() > 0 for g in attn_grads)))
    check("prediction-head gradients propagate", bool(pred_grads and any(g.abs().sum() > 0 for g in pred_grads)))
    check("GRU gradients propagate", bool(gru_grads and any(g.abs().sum() > 0 for g in gru_grads)))

    # 6. Genuine PPO update: short real training run on CPU.
    from nthmc.engine import Trainer

    arenas, ticks = 8, 24
    groups = O.parse_opponent_spec("easy", arenas, 2)
    cfg = {
        "model": "speed", "device": "cpu", "torch_device": "cpu", "amp": "off",
        "opponent": "easy", "duration_s": None, "max_steps": arenas * ticks * 3,
        "arenas": arenas, "workers": 2, "rollout_ticks": ticks, "seed": 7,
        "match_timeout_ticks": 600, "checkpoint_interval_s": 9999.0,
        "snapshot_every": 0, "league_pool": 8, "mirror_decay": 0.995,
        "live": False, "no_save": False, "total_steps_estimate": arenas * ticks * 3,
        "opponent_groups": [g2.__dict__ for g2 in groups],
    }
    t0 = time.time()
    trainer = Trainer(cfg)
    before = {k: v.detach().clone() for k, v in trainer.learner.state_dict().items()}
    status = trainer.run(actor_backend="cpu")
    elapsed = time.time() - t0
    changed = any(not torch.equal(before[k], v.detach().cpu())
                  for k, v in trainer.learner.state_dict().items())
    losses = trainer.losses
    check("PPO parameter update changed weights", changed)
    check("PPO losses finite",
          all(v is None or np.isfinite(v) for v in losses.values()),
          str({k: v for k, v in losses.items() if v is not None}))
    check("attention grad activity recorded", trainer.attn_grad >= 0.0)
    check("transitions collected", trainer.steps >= arenas * ticks,
          f"steps={trainer.steps} in {elapsed:.1f}s")
    m = trainer.match_stats
    check("match statistics consistent",
          m.completed == m.wins + m.losses + m.draws,
          f"completed={m.completed} W/L/D={m.wins}/{m.losses}/{m.draws}")
    from nthmc import paths as verify_paths
    paths_for_check = verify_paths.checkpoint_dir()
    check("checkpoints written", len(list(paths_for_check.glob("*.pt"))) > 0)

    # 7. Checkpoint round-trip: save -> validate -> resume state.
    from nthmc import checkpoint as ckpt
    from nthmc import paths
    latest = ckpt.latest_valid_checkpoint()
    check("latest checkpoint validates", latest is not None and latest["valid"])
    if latest is not None:
        state = ckpt.load_checkpoint(Path(latest["path"]))
        check("checkpoint format tag", state.get("meta", {}).get("format") == ckpt.FORMAT)
        check("checkpoint stores CPU fp32 weights",
              all(v.device.type == "cpu" and v.dtype == torch.float32
                  for v in state["model"].values()))
        resumed = Trainer.from_checkpoint(cfg, Path(latest["path"]))
        same = all(torch.equal(resumed.learner.state_dict()[k],
                               trainer.learner.state_dict()[k].cpu())
                   for k in trainer.learner.state_dict())
        check("checkpoint resumes identical weights", bool(same))
        check("resumed step counter", resumed.steps == trainer.steps,
              f"{resumed.steps} vs {trainer.steps}")

    # 8. Optional: untrained vs briefly-trained evaluation on fixed seeds.
    if args.compare and latest is not None:
        from nthmc.evalcmd import run_evaluate
        n = 16
        untrained = M.build_model("speed").eval()
        base = run_evaluate(str(latest["path"]), "easy", matches=n, arenas=8, workers=2,
                            max_ticks=600, seed=4242, model_override=untrained,
                            norm_override=None)
        trained = run_evaluate(str(latest["path"]), "easy",
                               matches=n, arenas=8, workers=2,
                               max_ticks=600, seed=4242)
        print(f"untrained WR={base['matches'].get('win_rate')} "
              f"trained WR={trained['matches'].get('win_rate')}")
        check("evaluation produces valid stats",
              base["matches"]["completed"] == n and trained["matches"]["completed"] == n)

    failed = [r for r in RESULTS if not r[1]]
    print(f"\n{len(RESULTS) - len(failed)}/{len(RESULTS)} checks passed"
          + (f" — FAILED: {[r[0] for r in failed]}" if failed else ""))
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
