from __future__ import annotations

import math
import time
from collections import deque
from dataclasses import dataclass, field


@dataclass
class OpponentBucket:
    matches: int = 0
    wins: int = 0
    losses: int = 0
    draws: int = 0
    damage_dealt: float = 0.0
    damage_taken: float = 0.0
    hit_events: int = 0
    attack_presses: int = 0
    landed_hits: int = 0
    durations: deque = field(default_factory=lambda: deque(maxlen=256))

    def record(self, result: str, dmg_dealt: float, dmg_taken: float, hit: bool,
               duration_ticks: int, attacks: int = 0, hits: int = 0) -> None:
        self.matches += 1
        if result == "win":
            self.wins += 1
        elif result == "loss":
            self.losses += 1
        else:
            self.draws += 1
        self.damage_dealt += dmg_dealt
        self.damage_taken += dmg_taken
        self.hit_events += int(hit)
        self.attack_presses += int(attacks)
        self.landed_hits += int(hits)
        self.durations.append(duration_ticks)

    def win_rate(self) -> float | None:
        return self.wins / self.matches if self.matches else None

    def to_dict(self) -> dict:
        return {
            "matches": self.matches,
            "wins": self.wins,
            "losses": self.losses,
            "draws": self.draws,
            "win_rate": self.win_rate(),
            "avg_damage_dealt": self.damage_dealt / self.matches if self.matches else None,
            "avg_damage_taken": self.damage_taken / self.matches if self.matches else None,
            "hit_accuracy": self.landed_hits / self.attack_presses if self.attack_presses else None,
            "attacks_per_match": self.attack_presses / self.matches if self.matches else None,
            "hits_per_match": self.landed_hits / self.matches if self.matches else None,
        }


class MatchStats:
    """Lifetime + session match statistics. Invariant: completed = wins + losses + draws."""

    def __init__(self, window: int = 1000):
        self.window = window
        self.recent = deque(maxlen=window)  # 1 win, 0 draw, -1 loss
        self.completed = 0
        self.wins = 0
        self.losses = 0
        self.draws = 0
        self.session_completed = 0
        self.session_wins = 0
        self.session_losses = 0
        self.session_draws = 0
        self.session_matches_started = 0
        self.matches_started = 0
        self.current_win_streak = 0
        self.longest_win_streak = 0
        self.current_loss_streak = 0
        self.longest_loss_streak = 0
        self.damage_dealt = 0.0
        self.damage_taken = 0.0
        self.hit_events = 0
        self.attack_events = 0
        self.attack_presses = 0
        self.landed_hits = 0
        self.duration_ticks_total = 0
        self.session_duration_ticks_total = 0
        self.hp_remaining_victories = deque(maxlen=512)
        self.by_opponent: dict[str, OpponentBucket] = {}
        self.elo = 1500.0
        self.elo_matches = 0
        self.last_completed_at = None

    def begin_session(self) -> None:
        self.session_completed = self.session_wins = self.session_losses = self.session_draws = 0
        self.session_matches_started = 0
        self.session_duration_ticks_total = 0

    def note_matches_started(self, n: int) -> None:
        self.matches_started += n
        self.session_matches_started += n

    def record(self, result: str, opponent: str, dmg_dealt: float, dmg_taken: float,
               hit: bool, attacked: bool, duration_ticks: int, hp_remaining: float | None,
               attacks: int = 0, hits: int = 0) -> None:
        assert result in ("win", "loss", "draw")
        self.completed += 1
        self.session_completed += 1
        if result == "win":
            self.wins += 1
            self.session_wins += 1
            self.current_win_streak += 1
            self.longest_win_streak = max(self.longest_win_streak, self.current_win_streak)
            self.current_loss_streak = 0
        elif result == "loss":
            self.losses += 1
            self.session_losses += 1
            self.current_loss_streak += 1
            self.longest_loss_streak = max(self.longest_loss_streak, self.current_loss_streak)
            self.current_win_streak = 0
        else:
            self.draws += 1
            self.session_draws += 1
            self.current_win_streak = 0
            self.current_loss_streak = 0
        self.recent.append(1 if result == "win" else (-1 if result == "loss" else 0))
        self.damage_dealt += dmg_dealt
        self.damage_taken += dmg_taken
        self.hit_events += int(hit)
        self.attack_events += int(attacked)
        self.attack_presses += int(attacks)
        self.landed_hits += int(hits)
        self.duration_ticks_total += duration_ticks
        self.session_duration_ticks_total += duration_ticks
        if hp_remaining is not None and result == "win":
            self.hp_remaining_victories.append(hp_remaining)
        self.last_completed_at = time.time()

        bucket = self.by_opponent.setdefault(opponent, OpponentBucket())
        bucket.record(result, dmg_dealt, dmg_taken, hit, duration_ticks, attacks, hits)

        # Elo vs the opponent bucket's running rating (genuine rating, meaningful only with enough matches).
        opp_bucket = self.by_opponent[opponent]
        opp_elo = getattr(opp_bucket, "elo", 1500.0)
        expected = 1.0 / (1.0 + 10 ** ((opp_elo - self.elo) / 400.0))
        score = 1.0 if result == "win" else (0.5 if result == "draw" else 0.0)
        k = 32.0 if self.elo_matches < 150 else 16.0
        self.elo += k * (score - expected)
        opp_bucket.elo = getattr(opp_bucket, "elo", 1500.0) + k * ((1 - score) - (1 - expected))
        self.elo_matches += 1

    def win_rate(self, n: int | None = None) -> float | None:
        if n is None:
            return self.wins / self.completed if self.completed else None
        window = list(self.recent)[-n:]
        if not window:
            return None
        decided = [w for w in window if w != 0]
        return sum(1 for w in decided if w == 1) / len(decided) if decided else None

    def recent_win_rate(self, n: int) -> float | None:
        return self.win_rate(n)

    def avg_match_ticks(self) -> float | None:
        return self.duration_ticks_total / self.completed if self.completed else None

    def hit_accuracy(self) -> float | None:
        if self.attack_presses:
            return self.landed_hits / self.attack_presses
        return self.hit_events / self.attack_events if self.attack_events else None

    def avg_hp_after_win(self) -> float | None:
        return sum(self.hp_remaining_victories) / len(self.hp_remaining_victories) if self.hp_remaining_victories else None

    def matches_per_second(self, elapsed_s: float) -> float:
        return self.session_completed / max(elapsed_s, 1e-9)

    def invariant_ok(self) -> bool:
        return self.completed == self.wins + self.losses + self.draws

    def to_dict(self) -> dict:
        return {
            "matches_started": self.matches_started,
            "completed": self.completed,
            "wins": self.wins,
            "losses": self.losses,
            "draws": self.draws,
            "session_matches_started": self.session_matches_started,
            "session_completed": self.session_completed,
            "session_wins": self.session_wins,
            "session_losses": self.session_losses,
            "session_draws": self.session_draws,
            "win_rate": self.win_rate(),
            "win_rate_100": self.recent_win_rate(100),
            "win_rate_1000": self.recent_win_rate(1000),
            "current_win_streak": self.current_win_streak,
            "longest_win_streak": self.longest_win_streak,
            "current_loss_streak": self.current_loss_streak,
            "longest_loss_streak": self.longest_loss_streak,
            "avg_match_ticks": self.avg_match_ticks(),
            "avg_damage_dealt": self.damage_dealt / self.completed if self.completed else None,
            "avg_damage_taken": self.damage_taken / self.completed if self.completed else None,
            "hit_accuracy": self.hit_accuracy(),
            "attack_presses": self.attack_presses,
            "landed_hits": self.landed_hits,
            "attacks_per_match": self.attack_presses / self.completed if self.completed else None,
            "hits_per_match": self.landed_hits / self.completed if self.completed else None,
            "avg_match_seconds": ((self.duration_ticks_total / self.completed) / 20.0
                                  if self.completed else None),
            "avg_hp_after_win": self.avg_hp_after_win(),
            "elo": round(self.elo, 1) if self.elo_matches >= 20 else None,
            "elo_matches": self.elo_matches,
            "by_opponent": {k: v.to_dict() for k, v in sorted(self.by_opponent.items())},
            "last_completed_at": self.last_completed_at,
            "invariant_ok": self.invariant_ok(),
        }

    def state_dict(self) -> dict:
        d = self.to_dict()
        d["damage_dealt"] = self.damage_dealt
        d["damage_taken"] = self.damage_taken
        d["hit_events"] = self.hit_events
        d["attack_events"] = self.attack_events
        d["attack_presses"] = self.attack_presses
        d["landed_hits"] = self.landed_hits
        d["duration_ticks_total"] = self.duration_ticks_total
        d["session_duration_ticks_total"] = self.session_duration_ticks_total
        d["session_matches_started"] = self.session_matches_started
        d["recent"] = list(self.recent)
        d["hp_remaining_victories"] = list(self.hp_remaining_victories)
        d["by_opponent_raw"] = {
            k: {
                "matches": v.matches, "wins": v.wins, "losses": v.losses, "draws": v.draws,
                "damage_dealt": v.damage_dealt, "damage_taken": v.damage_taken,
                "hit_events": v.hit_events, "durations": list(v.durations),
                "attack_presses": v.attack_presses, "landed_hits": v.landed_hits,
                "elo": getattr(v, "elo", 1500.0),
            }
            for k, v in self.by_opponent.items()
        }
        return d

    @classmethod
    def from_state(cls, state: dict | None) -> "MatchStats":
        obj = cls()
        if not state:
            return obj
        obj.matches_started = int(state.get("matches_started", 0))
        obj.completed = int(state.get("completed", 0))
        obj.wins = int(state.get("wins", 0))
        obj.losses = int(state.get("losses", 0))
        obj.draws = int(state.get("draws", 0))
        obj.session_completed = int(state.get("session_completed", 0))
        obj.session_wins = int(state.get("session_wins", 0))
        obj.session_losses = int(state.get("session_losses", 0))
        obj.session_draws = int(state.get("session_draws", 0))
        obj.session_matches_started = int(state.get("session_matches_started", 0))
        obj.session_duration_ticks_total = float(state.get("session_duration_ticks_total", 0.0))
        obj.current_win_streak = int(state.get("current_win_streak", 0))
        obj.longest_win_streak = int(state.get("longest_win_streak", 0))
        obj.current_loss_streak = int(state.get("current_loss_streak", 0))
        obj.longest_loss_streak = int(state.get("longest_loss_streak", 0))
        avg_d = state.get("avg_damage_dealt") or 0.0
        avg_t = state.get("avg_damage_taken") or 0.0
        obj.damage_dealt = float(state.get("damage_dealt", avg_d * max(1, obj.completed)))
        obj.damage_taken = float(state.get("damage_taken", avg_t * max(1, obj.completed)))
        obj.hit_events = int(state.get("hit_events", 0))
        obj.attack_events = int(state.get("attack_events", 0))
        obj.attack_presses = int(state.get("attack_presses", 0))
        obj.landed_hits = int(state.get("landed_hits", 0))
        ticks = state.get("duration_ticks_total")
        if ticks is None and state.get("avg_match_ticks"):
            ticks = state["avg_match_ticks"] * max(1, obj.completed)
        obj.duration_ticks_total = float(ticks or 0.0)
        obj.elo = float(state.get("elo") or 1500.0)
        obj.elo_matches = int(state.get("elo_matches", 0))
        obj.last_completed_at = state.get("last_completed_at")
        obj.recent = deque(state.get("recent", []), maxlen=obj.window)
        obj.hp_remaining_victories = deque(state.get("hp_remaining_victories", []), maxlen=512)
        raw = state.get("by_opponent_raw") or {}
        for name, b in (state.get("by_opponent") or {}).items():
            r = raw.get(name, {})
            bucket = OpponentBucket()
            bucket.matches = int(b.get("matches", r.get("matches", 0)))
            bucket.wins = int(b.get("wins", r.get("wins", 0)))
            bucket.losses = int(b.get("losses", r.get("losses", 0)))
            bucket.draws = int(b.get("draws", r.get("draws", 0)))
            bucket.damage_dealt = float(r.get("damage_dealt", 0.0))
            bucket.damage_taken = float(r.get("damage_taken", 0.0))
            bucket.hit_events = int(r.get("hit_events", 0))
            bucket.attack_presses = int(r.get("attack_presses", 0))
            bucket.landed_hits = int(r.get("landed_hits", 0))
            bucket.durations = deque(r.get("durations", []), maxlen=256)
            bucket.elo = float(r.get("elo", 1500.0))
            obj.by_opponent[name] = bucket
        # Recompute missing raw fields for older checkpoints.
        for name, bucket in obj.by_opponent.items():
            if bucket.damage_dealt == 0.0 and bucket.matches:
                pass
        return obj
