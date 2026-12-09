"""Complete-training-throughput benchmark for the Colab deployment.

Measures end-to-end steps/sec (sim rollout + NN inference + PPO update),
not isolated inference. Usage:

    python benchmark_training.py --model speed --opponent medium \
        --arenas 256 --iterations 8
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
os.environ.setdefault("NTHMC_ROOT", str(ROOT))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="speed", choices=["speed", "balanced", "max"])
    ap.add_argument("--opponent", default="medium")
    ap.add_argument("--arenas", type=int, default=0, help="0 = auto")
    ap.add_argument("--workers", type=int, default=0)
    ap.add_argument("--rollout-ticks", type=int, default=64)
    ap.add_argument("--iterations", type=int, default=6)
    ap.add_argument("--device", default="auto", choices=["auto", "cpu", "gpu"])
    ap.add_argument("--amp", default="auto", choices=["auto", "fp16", "bf16", "off"])
    args = ap.parse_args()

    sys.path.insert(0, str(ROOT / "colab"))
    import nthmc_colab as nc

    env = nc.detect_environment()
    print(json.dumps(env, indent=2))
    if args.arenas and args.workers:
        arenas, workers = args.arenas, args.workers
    else:
        auto = nc.auto_config(args.model, args.opponent, env)
        arenas = args.arenas or auto["arenas"]
        workers = args.workers or auto["workers"]
        print("auto:", {k: auto[k] for k in ("arenas", "workers", "rollout_ticks", "sim_probe_at_s")})

    device = "gpu" if (args.device == "auto" and env["cuda_available"]) or args.device == "gpu" else "cpu"
    torch_device = "cuda" if device == "gpu" and env["cuda_available"] else "cpu"
    if args.device == "gpu" and not env["cuda_available"]:
        print("WARNING: --device gpu but CUDA unavailable; falling back to CPU")
        device, torch_device = "cpu", "cpu"

    cfg = nc.build_trainer_config(
        model=args.model, opponent=args.opponent, arenas=arenas, workers=workers,
        rollout_ticks=args.rollout_ticks, max_steps=arenas * args.rollout_ticks * args.iterations,
        device=device, torch_device=torch_device, amp=args.amp, seed=11)
    cfg["no_save"] = True
    cfg["checkpoint_interval_s"] = 99999.0

    from nthmc.engine import Trainer
    trainer = Trainer(cfg)
    t0 = time.perf_counter()
    trainer.run(actor_backend="gpu" if torch_device == "cuda" else "cpu")
    elapsed = time.perf_counter() - t0
    sps = trainer.steps / max(elapsed, 1e-9)
    result = {
        "model": args.model, "opponent": args.opponent, "arenas": arenas,
        "workers": workers, "device": torch_device, "amp": trainer.amp_dtype,
        "iterations": trainer.iteration, "updates": trainer.updates,
        "steps": trainer.steps, "elapsed_s": round(elapsed, 2),
        "complete_training_steps_per_second": round(sps, 1),
        "matches_completed": trainer.match_stats.completed,
        "losses": {k: v for k, v in trainer.losses.items() if v is not None},
        "gpu": env.get("gpu_name"),
    }
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
