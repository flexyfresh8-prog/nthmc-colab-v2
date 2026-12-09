from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import torch
from torch import nn

from . import paths

ARCH_ALIASES = {
    "speed": "NTH-Lite-Speed",
    "balanced": "NTH-Lite-Balanced",
    "max": "NTH-Lite-Max",
}

PARAM_COUNTS = {
    "speed": 173474,
    "balanced": 390183,
    "max": 493003,
}

YAW_BINS = [-45, -36, -27, -20, -15, -11, -8, -6, -4, -3, -2, -1.5, -1, -0.5, -0.25, 0, 0.25, 0.5, 1, 1.5, 2, 3, 4, 6, 8, 11, 15, 20, 27, 36, 45]
PITCH_BINS = [-25, -18, -12, -8, -5, -3, -2, -1, -0.5, -0.25, 0, 0.25, 0.5, 1, 2, 3, 5, 8, 12, 18, 25]

# Logit layout follows configs.json action_heads order.
HEADS = [
    ("move_fwd", 0, 3),
    ("strafe", 3, 6),
    ("jump", 6, 8),
    ("sprint", 8, 10),
    ("sneak", 10, 12),
    ("attack", 12, 14),
    ("use", 14, 16),
    ("yaw_delta", 16, 47),
    ("pitch_delta", 47, 68),
]

_VARIANT_MODEL = None
_CONFIGS = None


def load_configs() -> dict:
    global _CONFIGS
    if _CONFIGS is None:
        _CONFIGS = __import__("json").loads(
            (paths.project_root() / "nth-lite-v2-configs.json").read_text()
        )
    return _CONFIGS


def variant_model_cls():
    global _VARIANT_MODEL
    if _VARIANT_MODEL is None:
        root = str(paths.project_root())
        if root not in sys.path:
            sys.path.insert(0, root)
        from benchmark_nth_lite_v2 import VariantModel  # noqa: WPS433

        _VARIANT_MODEL = VariantModel
    return _VARIANT_MODEL


def resolve_arch(name: str) -> tuple[str, dict, int]:
    key = (name or "speed").lower()
    if key not in ARCH_ALIASES:
        raise ValueError(
            f"unknown architecture {name!r}; choose speed, balanced or max"
        )
    arch = ARCH_ALIASES[key]
    spec = load_configs()["variants"][arch]
    return arch, spec, PARAM_COUNTS[key]


def build_model(name: str) -> nn.Module:
    key = (name or "speed").lower()
    variants = load_configs()["variants"]
    if key in ARCH_ALIASES:
        arch = ARCH_ALIASES[key]
    elif name in variants:
        arch = name
    else:
        raise ValueError(f"unknown architecture {name!r}; choose speed, balanced or max")
    return variant_model_cls()(arch, variants[arch])


def obs_to_tensor(obs32: np.ndarray) -> torch.Tensor:
    b = obs32.shape[0]
    x = np.zeros((b, 96), dtype=np.float32)
    x[:, : min(obs32.shape[1], 96)] = obs32[:, :96]
    return torch.from_numpy(x)


def head_log_probs(logits: torch.Tensor) -> tuple[torch.Tensor, list[torch.Tensor]]:
    parts = []
    for _, lo, hi in HEADS:
        parts.append(torch.log_softmax(logits[:, lo:hi].float(), dim=-1))
    return torch.stack(parts, dim=1), parts


def sample_actions_torch(logits: torch.Tensor, deterministic: bool = False, generator: torch.Generator | None = None):
    """Returns (actions, logp, entropy, choices dict name->LongTensor)."""
    b = logits.shape[0]
    logps = torch.zeros(b)
    entropies = torch.zeros(b)
    choices = []
    for name, lo, hi in HEADS:
        head = logits[:, lo:hi].float()
        logp = torch.log_softmax(head, dim=-1)
        if deterministic:
            idx = logp.argmax(dim=-1)
        else:
            probs = logp.exp()
            idx = torch.multinomial(probs, 1, generator=generator).squeeze(1)
        lp = logp.gather(1, idx[:, None]).squeeze(1)
        logps = logps + lp
        p = logp.exp()
        entropies = entropies + -(p * logp).sum(-1)
        choices.append(idx)
    ch = {name: c for (name, _, _), c in zip(HEADS, choices)}
    cn = {name: c.detach().cpu().numpy() for name, c in ch.items()}
    yaw_bins = np.asarray(YAW_BINS, dtype=np.float32)
    pitch_bins = np.asarray(PITCH_BINS, dtype=np.float32)
    cols = (
        cn["move_fwd"] - 1,
        cn["strafe"] - 1,
        cn["jump"] == 1,
        cn["sprint"] == 1,
        cn["attack"] == 1,
        yaw_bins[cn["yaw_delta"]],
        pitch_bins[cn["pitch_delta"]],
    )
    actions = [tuple(r) for r in zip(*(c.tolist() for c in cols))]
    return actions, logps, entropies, ch


def logits_to_actions_numpy(policy_logits: np.ndarray, deterministic: bool = True):
    """Argmax action mapping for inference engines returning numpy logits."""
    logits = torch.from_numpy(np.asarray(policy_logits, dtype=np.float32))
    actions, _, _, _ = sample_actions_torch(logits, deterministic=True)
    return actions


def value_expectation(value_logits: torch.Tensor) -> torch.Tensor:
    """HL-Gauss value head: 51 bins over [-3, 3]; return expected value."""
    n = value_logits.shape[-1]
    bins = torch.linspace(-3.0, 3.0, n, device=value_logits.device, dtype=torch.float32)
    p = torch.softmax(value_logits.float(), dim=-1)
    return (p * bins).sum(-1)


def attention_grad_activity(model: nn.Module) -> float:
    total = 0.0
    for n, p in model.named_parameters():
        if "attn" in n and p.grad is not None:
            total += float(p.grad.abs().sum())
    return total


def set_cpu_threads(workers: int) -> int:
    import os

    cpus = os.cpu_count() or 4
    threads = max(1, min(8, cpus - 1))
    torch.set_num_threads(threads)
    try:
        torch.set_num_interop_threads(1)
    except RuntimeError:
        pass
    return threads
