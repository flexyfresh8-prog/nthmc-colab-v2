# NTHMC Colab V2 — Deployment Notes

## Architecture

- `nthpvp._native` — Rust cdylib via PyO3/maturin. Batched arenas stepped in
  parallel with Rayon; deterministic seeded resets; replays; native opponents
  (`reference_chaser`, `theo_map14_hard_base`, `theo_hard_reconstructed`).
- `nthmc` — trainer package. `engine.Trainer` runs rollout → GAE → PPO epochs
  → checkpoint/status loop. `model.VariantModel` (in `benchmark_nth_lite_v2.py`)
  implements encoder + BudgetedFiLM + GRU reflex + tactical GatedAttention
  (headwise sigmoid gates, relative bias, residual gates) + policy/pred/opp_id
  /HL-Gauss-value heads.

## Linux compatibility measures

- All archive paths forward slashes; no `\\` path literals anywhere.
- `Cargo.toml`: pyo3 `extension-module` + numpy optional deps only; rayon +
  sysinfo (sysinfo used by `src/bin/bench.rs` only). No target-specific code.
- maturin builds the wheel on Linux; `pip install .` works on ubuntu.
- `nthmc` deps trimmed to numpy+psutil so installing it cannot clobber Colab's
  CUDA PyTorch. torch/openvino/rich are extras.
- `telemetry.gpu_stats()` uses `nvidia-smi` (util/mem/temp) with the original
  Windows performance-counter path as fallback.
- `dashboard.poll_keys` is a no-op off Windows (msvcrt guarded).

## GPU training path (engine.py)

- `cfg["device"]="gpu"` + CUDA → `trainer.device=cuda`; learner/mirror/opponents
  `.to(cuda)`; `actor_backend="gpu"` uses the learner directly (no duplicate
  per-group actors).
- Rollout: obs → normalize (CPU numpy) → GPU forward under autocast → CPU
  sampling (Generator stays on CPU) → sim.step on CPU → CPU transition storage.
- PPO update: transitions moved to GPU once per update; autocast forward;
  GradScaler only for fp16 (bf16 needs no scaler); grad-clip after unscale.
- `state_dict()` stores CPU FP32 weights → checkpoint identical in format to
  the Windows CLI (`nthmc-checkpoint/1`).

## Checkpoint interoperability

Format unchanged: `torch.save` dict with `model` (CPU fp32), `optimizer`,
`norm`, `match_stats`, `hidden`, `rng`, `meta{format, architecture, config}`.
Windows `nthmc resume` loads via `map_location="cpu"`; GPU-trained checkpoints
resume on both CPU and CUDA.

## Failure modes addressed

- Corrupt checkpoint → `rotate_auto_checkpoints` deletes invalid autos, keeps
  newest valid; `load_checkpoint` validates sha256 + format before use.
- Drive I/O stalls → sync is a background thread; training never blocks on it.
- Colab disconnect → 5 s checkpoints + Drive mirror allow resume next session.
- NaN loss → minibatch skipped, `nan_detected` flag in status.
- Import failure → notebook asserts `IMPORT_OK` with full stderr shown.
