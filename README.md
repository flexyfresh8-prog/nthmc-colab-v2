# NTHMC Colab V2 — NTH-Lite V2 Neural Combat Trainer

Verified Google Colab GPU deployment of the NTHMC trainer (NTH-Hybrid-Lite V2).
Packages the working trainer unchanged in capability: Speed / Balanced / Max
architectures, genuine gated multi-head attention, recurrent GRU (PPO with
recurrent state), the native Rust/Rayon Minecraft-PvP simulator, all opponent
difficulties (easy / medium / hard / adaptive / selfplay / league / random),
reward functions, auxiliary prediction objectives, training statistics and
checkpoint-compatible `.pt` files that resume in the Windows `nthmc` CLI.

## Contents

| Path | Purpose |
|---|---|
| `src/`, `Cargo.toml`, `pyproject.toml`, `python/nthpvp/` | Native Rust simulator (PyO3/maturin) |
| `nthmc-dist/` | `nthmc` trainer package (GPU-enabled engine) |
| `benchmark_nth_lite_v2.py`, `nth-lite-v2-configs.json` | Neural architectures + configs |
| `NTHMC_Colab.ipynb` | Colab notebook (Run all) |
| `colab/nthmc_colab.py` | Setup, auto-tuning, Drive sync, live dashboard |
| `colab/setup_colab.sh`, `colab/requirements.txt` | Manual Linux setup |
| `verify_learning.py` | Correctness suite (22 checks + optional eval compare) |
| `benchmark_training.py` | Complete-training throughput benchmark |
| `tests/` | CPU smoke tests |
| `.github/workflows/ci.yml` | Ubuntu CI: build, import, Rust tests, PPO smoke |

## Google Colab

1. Runtime → Change runtime type → GPU (T4).
2. Upload `nthmc-colab-v2.zip` to `/content` (or clone this repo).
3. Open `NTHMC_Colab.ipynb` → Runtime → Run all.
4. Edit the config cell: model, opponent, duration/steps, resume, AMP.

The notebook installs maturin + builds the native simulator, runs the
learning-correctness gate, auto-sizes arenas/batch for the detected GPU,
launches training on a background thread and shows a live black/crimson
dashboard refreshed every second.

## GPU path

- Learner, mirror and neural opponents live on CUDA when available.
- Rollout inference, critic, backprop, optimizer and recurrent/attention
  compute are GPU-resident; simulator stays on CPU (Rust/Rayon parallel).
- AMP: bf16 where supported, else fp16 with `GradScaler`; `amp="off"` for FP32.
- Checkpoints always store CPU FP32 weights → fully compatible with the
  Windows `nthmc resume` CLI.

## Checkpoints & Drive

- 5-second atomic checkpoints, 5 rolling `auto-*` versions, sha256 index,
  corrupt-checkpoint recovery (unchanged `nthmc` format).
- Local staging in `nthmc-data/checkpoints/`; `DriveSync` mirrors to
  `MyDrive/NTHMC-Lite-V2/checkpoints/` every 20 s.
- Resume seeds local staging from Drive automatically when `RESUME=True`.
- Download any `auto-*.pt` and run `nthmc resume` on Windows to continue.

## Linux / CI

```bash
pip install maturin numpy psutil pytest
pip install torch --index-url https://download.pytorch.org/whl/cpu   # CPU torch for CI
pip install .            # maturin builds nthpvp._native
pip install ./nthmc-dist
export NTHMC_ROOT=$PWD
python -m pytest tests/ -x -q
python verify_learning.py
```

Windows paths in the archive were normalized to forward slashes; Cargo.toml
and all Rust sources are platform-clean (no Windows-only assumptions; PyO3
0.27 via maturin). `nthmc` no longer hard-requires torch/openvino at install
time (extras: `train`, `openvino`, `dashboard`).

## Benchmark

```bash
python benchmark_training.py --model speed --opponent medium --iterations 8
```

reports complete training throughput (rollout + inference + PPO update).
