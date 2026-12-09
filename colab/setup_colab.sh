#!/usr/bin/env bash
# NTHMC Colab/Linux setup — run from the unpacked package root.
# Safe to re-run. Uses PyPI for maturin/numpy (never the torch index).
set -euo pipefail
cd "$(dirname "$0")/.."
PKG_ROOT="$(pwd)"
PY="${PYTHON:-python3}"

echo "== NTHMC Colab setup =="
"$PY" -m pip install --upgrade pip
"$PY" -m pip install --upgrade "numpy>=1.26" "psutil>=5.9" "maturin>=1.8,<2"

if ! command -v cargo >/dev/null 2>&1; then
  echo "== installing Rust stable via rustup =="
  curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh -s -- -y --default-toolchain stable --profile minimal
  export PATH="$HOME/.cargo/bin:$PATH"
fi
cargo --version
maturin --version

echo "== building native simulator (release) =="
"$PY" -m pip install --no-build-isolation .

echo "== installing nthmc trainer package =="
"$PY" -m pip install ./nthmc-dist

export NTHMC_ROOT="$PKG_ROOT"
"$PY" - <<'EOF'
import torch, numpy, psutil
from nthpvp import Simulator
import nthmc, nthmc.engine, nthmc.model
s = Simulator(4, 2)
obs = s.reset(1)
nxt, rew, done = s.step([(0,0,False,False,False,0.0,0.0)]*8)
assert len(nxt) == 8 and len(rew) == 8
print("IMPORT_OK torch", torch.__version__, "cuda", torch.cuda.is_available())
EOF

echo "== optional correctness suite =="
"$PY" verify_learning.py || echo "verify_learning reported failures (see above)"
echo "== setup complete =="
