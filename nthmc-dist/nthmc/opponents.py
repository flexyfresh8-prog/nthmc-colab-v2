from __future__ import annotations

import random
from dataclasses import dataclass, field

NATIVE_OPPONENTS = ("reference_chaser", "medium_varied", "hard_varied", "theo_map14_hard_base", "theo_hard_reconstructed")

# Symmetric Minecraft-style diamond combat attributes. Policy behavior remains
# selected by the native opponent IDs and seeded profiles below.
FULL_DIAMOND_EQUIPMENT = {"attack_damage": 6.0, "attack_speed": 1.6, "armor": 20.0, "toughness": 8.0, "knockback_resistance": 0.0}

# Difficulty mapping onto genuinely different native policies plus equipment
# handicaps applied to slot 1 (the opponent) via Simulator.set_equipment.
DIFFICULTY = {
    "easy": {
        "native": "reference_chaser",
        "equipment": FULL_DIAMOND_EQUIPMENT.copy(),
        "arena_width": 20.0,
        "arena_depth": 20.0,
        "label": "easy",
    },
    "medium": {
        "native": "medium_varied",
        "equipment": FULL_DIAMOND_EQUIPMENT.copy(),
        "arena_width": 16.0,
        "arena_depth": 16.0,
        "label": "medium",
    },
    "hard": {
        "native": "hard_varied",
        "equipment": FULL_DIAMOND_EQUIPMENT.copy(),
        "arena_width": 14.0,
        "arena_depth": 14.0,
        "label": "hard",
    },
}

ADAPTIVE_STAGES = ["easy", "medium", "hard"]


@dataclass
class OpponentGroup:
    """One simulator group with a homogeneous opponent configuration."""

    name: str
    kind: str  # native | neural | mixed-slot
    native: str | None = None
    arenas: int = 0
    workers: int = 1
    equipment: dict | None = None
    arena_width: float = 16.0
    arena_depth: float = 16.0
    neural_weights: str | None = None  # checkpoint path for neural opponent
    ema: bool = False
    label: str = ""


def parse_opponent_spec(spec: str, arenas: int, workers: int) -> list[OpponentGroup]:
    """Resolve an opponent selector into simulator groups."""
    spec = (spec or "medium").lower().replace("-", "_").replace(" ", "_")
    aliases = {
        "random": "random",
        "selfplay": "selfplay",
        "self_play": "selfplay",
        "mirror": "selfplay",
        "adaptive": "adaptive",
        "league": "league",
        "mixed": "league",
    }
    spec = aliases.get(spec, spec)

    if spec in DIFFICULTY:
        d = DIFFICULTY[spec]
        return [OpponentGroup(name=spec, kind="native", native=d["native"], arenas=arenas,
                              workers=workers, equipment=d["equipment"],
                              arena_width=d["arena_width"], arena_depth=d["arena_depth"],
                              label=d["label"])]
    if spec == "random":
        # Rotating native opponents; engine re-rolls each reset epoch.
        return [OpponentGroup(name="random", kind="native", native="reference_chaser",
                              arenas=arenas, workers=workers, label="random")]
    if spec == "adaptive":
        return [OpponentGroup(name="adaptive", kind="native", native="reference_chaser",
                              arenas=arenas, workers=workers, label="adaptive")]
    if spec == "selfplay":
        return [OpponentGroup(name="selfplay", kind="neural", native=None, arenas=arenas,
                              workers=workers, ema=True, label="selfplay")]
    if spec == "league":
        # Mixed league: split arenas across difficulty tiers.
        per = arenas // 3
        groups = []
        remaining = arenas
        for i, level in enumerate(("easy", "medium", "hard")):
            n = per + int(i < arenas % 3) if i < 2 else remaining
            if n <= 0:
                continue
            d = DIFFICULTY[level]
            groups.append(OpponentGroup(name=f"league-{level}", kind="native", native=d["native"],
                                        arenas=n, workers=max(1, workers // 3),
                                        equipment=d["equipment"], arena_width=d["arena_width"],
                                        arena_depth=d["arena_depth"], label=f"league:{level}"))
            remaining -= n
        return groups
    # Historical neural checkpoint: spec may be a path or "latest"/"best".
    if spec in ("latest", "best", "checkpoint", "historical"):
        return [OpponentGroup(name="historical", kind="neural", native=None, arenas=arenas,
                              workers=workers, neural_weights=spec, label="historical")]
    # Anything else: try as a file path to a checkpoint.
    from pathlib import Path

    if Path(spec).exists() or spec.endswith(".pt"):
        return [OpponentGroup(name="historical", kind="neural", native=None, arenas=arenas,
                              workers=workers, neural_weights=spec, label=f"ckpt:{spec}")]
    raise ValueError(
        f"unknown opponent {spec!r}; choose easy, medium, hard, adaptive, random, "
        "selfplay, league, latest, or a checkpoint path"
    )


def adaptive_level(win_rate: float | None, matches: int) -> str:
    """Map recent performance to a difficulty stage."""
    if win_rate is None or matches < 20:
        return "medium"
    if win_rate > 0.65:
        return "hard"
    if win_rate < 0.35:
        return "easy"
    return "medium"
