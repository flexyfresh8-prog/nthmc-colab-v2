"""CPU-first PPO training utilities for the NthPvP simulator.

The actor only consumes the public 32-value simulator observation.  The
trainer is deliberately dependency-light beyond NumPy and optional PyTorch,
and keeps all environment stepping batched through the native Simulator.
"""
from __future__ import annotations

import json
import math
import os
import random
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Sequence, Tuple

import numpy as np
import torch
from torch import nn
from torch.distributions import Bernoulli, Categorical, Normal

ActionTuple = Tuple[int, int, bool, bool, bool, float, float]


@dataclass
class TrainConfig:
    arenas: int = 128
    workers: int = 4
    rollout_steps: int = 128
    updates: int = 10
    epochs: int = 4
    minibatch: int = 1024
    hidden: int = 128
    learning_rate: float = 3e-4
    gamma: float = 0.99
    gae_lambda: float = 0.95
    clip: float = 0.2
    entropy: float = 0.01
    value_coef: float = 0.5
    max_grad_norm: float = 0.5
    checkpoint_every: int = 5
    seed: int = 7
    opponent: str = "reference_chaser"
    out_dir: str = "checkpoints"


class RunningNorm:
    def __init__(self, size: int):
        self.mean = np.zeros(size, dtype=np.float64)
        self.var = np.ones(size, dtype=np.float64)
        self.count = 1e-4

    def update(self, x: np.ndarray) -> None:
        x = np.asarray(x, dtype=np.float64)
        batch_mean = x.mean(axis=0)
        batch_var = x.var(axis=0)
        batch_count = x.shape[0]
        delta = batch_mean - self.mean
        total = self.count + batch_count
        self.mean += delta * batch_count / total
        m_a = self.var * self.count
        m_b = batch_var * batch_count
        self.var = (m_a + m_b + delta * delta * self.count * batch_count / total) / total
        self.count = total

    def normalize(self, x: np.ndarray) -> np.ndarray:
        return ((x - self.mean) / np.sqrt(self.var + 1e-8)).clip(-10, 10).astype(np.float32)

    def state_dict(self) -> dict:
        return {"mean": self.mean.tolist(), "var": self.var.tolist(), "count": self.count}

    @classmethod
    def from_state(cls, state: dict) -> "RunningNorm":
        obj = cls(len(state["mean"]))
        obj.mean = np.asarray(state["mean"], dtype=np.float64)
        obj.var = np.asarray(state["var"], dtype=np.float64)
        obj.count = float(state["count"])
        return obj


class CombatPolicy(nn.Module):
    """Small orthogonally initialized actor-critic with masked movement logits."""
    def __init__(self, obs_dim: int = 32, hidden: int = 128):
        super().__init__()
        self.obs_dim = obs_dim
        self.trunk = nn.Sequential(nn.Linear(obs_dim, hidden), nn.Tanh(), nn.Linear(hidden, hidden), nn.Tanh())
        self.move = nn.Linear(hidden, 6)       # forward and strafe, 3 classes each
        self.flags = nn.Linear(hidden, 3)      # jump, sprint, attack
        self.look = nn.Linear(hidden, 2)       # yaw and pitch means
        self.value = nn.Linear(hidden, 1)
        self.log_std = nn.Parameter(torch.full((2,), math.log(4.0)))
        self.apply(self._init)

    @staticmethod
    def _init(module: nn.Module) -> None:
        if isinstance(module, nn.Linear):
            nn.init.orthogonal_(module.weight, gain=math.sqrt(2))
            nn.init.zeros_(module.bias)

    def forward(self, obs: torch.Tensor):
        h = self.trunk(obs)
        return self.move(h), self.flags(h), self.look(h).tanh() * 15.0, self.value(h).squeeze(-1)

    def sample(self, obs: torch.Tensor, deterministic: bool = False):
        move, flags, look, value = self(obs)
        fdist, sdist = Categorical(logits=move[:, :3]), Categorical(logits=move[:, 3:])
        bdist = Bernoulli(logits=flags)
        std = self.log_std.exp().expand_as(look)
        ldist = Normal(look, std)
        f = fdist.probs.argmax(-1) if deterministic else fdist.sample()
        s = sdist.probs.argmax(-1) if deterministic else sdist.sample()
        b = (bdist.probs >= 0.5).to(torch.int64) if deterministic else bdist.sample().to(torch.int64)
        yaw = look if deterministic else ldist.sample()
        logp = fdist.log_prob(f) + sdist.log_prob(s) + bdist.log_prob(b.float()).sum(-1) + ldist.log_prob(yaw).sum(-1)
        entropy = fdist.entropy() + sdist.entropy() + bdist.entropy().sum(-1) + ldist.entropy().sum(-1)
        action = torch.cat([f[:, None], s[:, None], b, yaw], dim=1)
        return action, logp, entropy, value

    def evaluate(self, obs: torch.Tensor, action: torch.Tensor):
        move, flags, look, value = self(obs)
        fdist, sdist = Categorical(logits=move[:, :3]), Categorical(logits=move[:, 3:])
        bdist = Bernoulli(logits=flags)
        ldist = Normal(look, self.log_std.exp().expand_as(look))
        logp = (fdist.log_prob(action[:, 0].long()) + sdist.log_prob(action[:, 1].long())
                + bdist.log_prob(action[:, 2:5]).sum(-1) + ldist.log_prob(action[:, 5:7]).sum(-1))
        entropy = fdist.entropy() + sdist.entropy() + bdist.entropy().sum(-1) + ldist.entropy().sum(-1)
        return logp, entropy, value


def action_tuples(raw: np.ndarray) -> List[ActionTuple]:
    out = []
    for row in raw:
        out.append((int(row[0]) - 1, int(row[1]) - 1, bool(row[2]), bool(row[3]), bool(row[4]), float(row[5]), float(row[6])))
    return out


def set_cpu_threads() -> None:
    # Avoid oversubscription with the simulator's Rayon workers.
    threads = max(1, min(4, (os.cpu_count() or 4) // 2))
    torch.set_num_threads(threads)
    try:
        torch.set_num_interop_threads(1)
    except RuntimeError:
        # PyTorch permits inter-op configuration only before parallel work starts.
        pass


class PPOTrainer:
    def __init__(self, config: TrainConfig):
        from . import Simulator
        set_cpu_threads()
        self.cfg = config
        random.seed(config.seed); np.random.seed(config.seed); torch.manual_seed(config.seed)
        self.sim = Simulator(config.arenas, config.workers)
        self.sim.set_opponent(config.opponent)
        self.policy = CombatPolicy(32, config.hidden)
        self.optim = torch.optim.Adam(self.policy.parameters(), lr=config.learning_rate, eps=1e-5)
        self.norm = RunningNorm(32)
        self.steps = 0
        self.matches = 0
        self.stats = {"updates": [], "best_win_rate": 0.0, "started": time.time()}
        Path(config.out_dir).mkdir(parents=True, exist_ok=True)

    def rollout(self):
        n = self.cfg.arenas
        obs = np.asarray(self.sim.reset(self.cfg.seed + self.steps), dtype=np.float32).reshape(n, 2, 32)[:, 0, :]
        data = {k: [] for k in ("obs", "action", "logp", "value", "reward", "done")}
        for _ in range(self.cfg.rollout_steps):
            self.norm.update(obs)
            x = torch.from_numpy(self.norm.normalize(obs))
            with torch.no_grad():
                action, logp, _, value = self.policy.sample(x)
            raw = action.numpy()
            env_actions = np.zeros((n * 2, 7), dtype=object)
            env_actions[:, :] = (0, 0, False, False, False, 0.0, 0.0)
            tuples = action_tuples(raw)
            # Agent controls slot 0; slot 1 is replaced by the native opponent.
            combined = []
            for i in range(n):
                combined.extend([tuples[i], (0, 0, False, False, False, 0.0, 0.0)])
            next_obs, reward, done = self.sim.step(combined)
            next_obs = np.asarray(next_obs, dtype=np.float32).reshape(n, 2, 32)[:, 0, :]
            data["obs"].append(x.numpy()); data["action"].append(raw)
            data["logp"].append(logp.numpy()); data["value"].append(value.numpy())
            data["reward"].append(np.asarray(reward, dtype=np.float32)[::2]); data["done"].append(np.asarray(done, dtype=np.float32))
            obs = next_obs; self.steps += n; self.matches += int(np.asarray(done).sum())
        with torch.no_grad():
            last = self.policy(torch.from_numpy(self.norm.normalize(obs)))[-1].numpy()
        rewards = np.asarray(data["reward"], dtype=np.float32)
        values = np.asarray(data["value"], dtype=np.float32)
        dones = np.asarray(data["done"], dtype=np.float32)
        adv = np.zeros_like(rewards); gae = np.zeros(n, dtype=np.float32)
        for t in range(self.cfg.rollout_steps - 1, -1, -1):
            nonterminal = 1.0 - dones[t]
            delta = rewards[t] + self.cfg.gamma * last * nonterminal - values[t]
            gae = delta + self.cfg.gamma * self.cfg.gae_lambda * nonterminal * gae
            adv[t] = gae; last = values[t]
        observations = torch.from_numpy(np.asarray(data["obs"], dtype=np.float32).reshape(-1, 32))
        logp = torch.from_numpy(np.asarray(data["logp"], dtype=np.float32).reshape(-1))
        actions = torch.from_numpy(np.asarray(data["action"], dtype=np.float32).reshape(-1, 7))
        return observations, actions, logp, torch.from_numpy((adv + values).reshape(-1)), torch.from_numpy(adv.reshape(-1))

    def update(self, batch) -> Dict[str, float]:
        obs, actions, old_logp, returns, adv = batch
        adv = (adv - adv.mean()) / (adv.std() + 1e-8)
        size = obs.shape[0]; losses = []; kls = []; entropies = []
        for _ in range(self.cfg.epochs):
            order = torch.randperm(size)
            for start in range(0, size, self.cfg.minibatch):
                idx = order[start:start + self.cfg.minibatch]
                logp, entropy, value = self.policy.evaluate(obs[idx], actions[idx])
                ratio = (logp - old_logp[idx]).exp()
                policy_loss = -torch.minimum(ratio * adv[idx], ratio.clamp(1 - self.cfg.clip, 1 + self.cfg.clip) * adv[idx]).mean()
                value_loss = 0.5 * (returns[idx] - value).pow(2).mean()
                loss = policy_loss + self.cfg.value_coef * value_loss - self.cfg.entropy * entropy.mean()
                self.optim.zero_grad(set_to_none=True); loss.backward()
                nn.utils.clip_grad_norm_(self.policy.parameters(), self.cfg.max_grad_norm); self.optim.step()
                losses.append(float(loss.detach())); kls.append(float((old_logp[idx] - logp).mean().detach())); entropies.append(float(entropy.mean().detach()))
        return {"loss": float(np.mean(losses)), "approx_kl": float(np.mean(kls)), "entropy": float(np.mean(entropies)), "steps": self.steps}

    def checkpoint(self, name: str) -> Path:
        path = Path(self.cfg.out_dir) / name
        torch.save({"config": asdict(self.cfg), "policy": self.policy.state_dict(), "optimizer": self.optim.state_dict(), "norm": self.norm.state_dict(), "steps": self.steps, "matches": self.matches, "stats": self.stats}, path)
        return path

    def load(self, path: str | Path) -> None:
        state = torch.load(path, map_location="cpu", weights_only=False)
        self.policy.load_state_dict(state["policy"]); self.optim.load_state_dict(state["optimizer"])
        self.norm = RunningNorm.from_state(state["norm"]); self.steps = int(state["steps"]); self.matches = int(state["matches"]); self.stats = state.get("stats", self.stats)

    def train(self) -> Dict[str, object]:
        for update in range(1, self.cfg.updates + 1):
            batch = self.rollout(); metrics = self.update(batch); metrics["update"] = update
            self.stats["updates"].append(metrics)
            if update % self.cfg.checkpoint_every == 0: self.checkpoint(f"latest-{update:06d}.pt")
            self.checkpoint("latest.pt")
        self.stats["elapsed_s"] = time.time() - self.stats["started"]
        self.checkpoint("latest.pt")
        (Path(self.cfg.out_dir) / "metrics.json").write_text(json.dumps(self.stats, indent=2))
        return self.stats


def evaluate(checkpoint: str, arenas: int = 128, workers: int = 4, matches: int = 128, opponent: str = "theo_map14_hard_base") -> Dict[str, float]:
    from . import Simulator
    state = torch.load(checkpoint, map_location="cpu", weights_only=False)
    policy = CombatPolicy(32, int(state["config"].get("hidden", 128))); policy.load_state_dict(state["policy"]); policy.eval()
    norm = RunningNorm.from_state(state["norm"]); sim = Simulator(arenas, workers); sim.set_opponent(opponent)
    wins = damage = taken = 0.0; completed = 0
    while completed < matches:
        obs = np.asarray(sim.reset(1000 + completed), dtype=np.float32).reshape(arenas, 2, 32)[:, 0, :]
        for _ in range(600):
            with torch.no_grad(): action = policy.sample(torch.from_numpy(norm.normalize(obs)), deterministic=True)[0].numpy()
            tuples = action_tuples(action); combined = []
            for i in range(arenas): combined.extend([tuples[i], (0, 0, False, False, False, 0.0, 0.0)])
            next_obs, reward, done = sim.step(combined); next_obs = np.asarray(next_obs, dtype=np.float32).reshape(arenas, 2, 32)
            damage += float(np.maximum(np.asarray(reward)[::2], 0).sum()); taken += float(np.maximum(-np.asarray(reward)[::2], 0).sum())
            done = np.asarray(done); wins += float(((done) & (next_obs[:, 1, 8] <= 0)).sum()); completed += int(done.sum()); obs = next_obs[:, 0, :]
            if completed >= matches: break
    return {"matches": completed, "wins": wins, "win_rate": wins / max(1, completed), "damage_reward": damage / max(1, completed), "damage_taken_reward": taken / max(1, completed)}
