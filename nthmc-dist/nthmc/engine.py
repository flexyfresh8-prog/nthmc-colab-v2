from __future__ import annotations

import os
import random
import signal
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn

from . import checkpoint as ckpt
from . import devices, model as M, opponents as O, paths, stats as S, telemetry

DUMMY_ACTION = (0, 0, False, False, False, 0.0, 0.0)
OPP_CLASS = {"easy": 1, "medium": 2, "hard": 3, "theo_map14_hard_base": 4,
             "theo_hard_reconstructed": 5, "reference_chaser": 6,
             "selfplay": 8, "historical": 9, "random": 10, "adaptive": 11,
             "league-easy": 12, "league-medium": 13, "league-hard": 14}


class RunningNorm:
    def __init__(self, size: int):
        self.mean = np.zeros(size, dtype=np.float64)
        self.var = np.ones(size, dtype=np.float64)
        self.count = 1e-4

    def update(self, x: np.ndarray) -> None:
        x = np.asarray(x, dtype=np.float64)
        bm = x.mean(axis=0)
        bv = x.var(axis=0)
        bc = x.shape[0]
        d = bm - self.mean
        t = self.count + bc
        self.mean += d * bc / t
        self.var = (self.var * self.count + bv * bc + d * d * self.count * bc / t) / t
        self.count = t

    def normalize(self, x: np.ndarray) -> np.ndarray:
        return ((x - self.mean) / np.sqrt(self.var + 1e-8)).clip(-10, 10).astype(np.float32)

    def state_dict(self):
        return {"mean": self.mean.tolist(), "var": self.var.tolist(), "count": self.count}

    @classmethod
    def from_state(cls, s):
        o = cls(len(s["mean"]))
        o.mean = np.asarray(s["mean"], dtype=np.float64)
        o.var = np.asarray(s["var"], dtype=np.float64)
        o.count = float(s["count"])
        return o


class SimGroup:
    def __init__(self, spec: O.OpponentGroup, seed: int):
        from nthpvp import Simulator

        self.spec = spec
        self.sim = Simulator(spec.arenas, spec.workers, spec.arena_width, spec.arena_depth)
        self.actor = None
        self.hidden = None
        self.opp_model = None
        self.opp_hidden = None
        self.opp_label = spec.label or spec.name
        self.difficulty = None
        self.obs = None
        self.prev_done = np.zeros(spec.arenas, dtype=bool)
        self.dmg_dealt = np.zeros(spec.arenas, dtype=np.float64)
        self.dmg_taken = np.zeros(spec.arenas, dtype=np.float64)
        self.hit_count = np.zeros(spec.arenas, dtype=np.int64)
        self.attack_count = np.zeros(spec.arenas, dtype=np.int64)
        self.match_ticks = np.zeros(spec.arenas, dtype=np.int64)
        self.reset(seed)

    def _configure_equipment(self) -> None:
        eq = O.FULL_DIAMOND_EQUIPMENT
        for slot in (0, 1):
            self.sim.set_equipment(slot, eq["attack_damage"], eq["attack_speed"],
                                   eq["armor"], eq["toughness"], eq["knockback_resistance"])

    def reset(self, seed: int) -> None:
        if self.spec.kind == "native" and self.spec.native:
            d = O.DIFFICULTY.get(self.difficulty) if self.difficulty else None
            self.sim.set_opponent(d["native"] if d else self.spec.native)
        else:
            self.sim.set_opponent("none")
        # Apply to both actual simulator slots, including neural/self-play groups.
        self._configure_equipment()
        obs = np.asarray(self.sim.reset(seed), dtype=np.float32)
        self.obs = obs.reshape(self.spec.arenas, 2, 32)
        self.prev_done[:] = False
        self.dmg_dealt[:] = 0.0
        self.dmg_taken[:] = 0.0
        self.hit_count[:] = 0
        self.attack_count[:] = 0
        self.match_ticks[:] = 0
        self.hidden = None
        self.opp_hidden = None

    def apply_difficulty(self, level: str) -> None:
        d = O.DIFFICULTY[level]
        self.sim.set_opponent(d["native"])
        self._configure_equipment()
        self.difficulty = level
        self.opp_label = level

    def set_neural_opponent(self, model: nn.Module | None) -> None:
        self.opp_model = model
        self.opp_hidden = None


class Trainer:
    def __init__(self, cfg: dict, stage_cb=None):
        self.cfg = cfg
        self._stage_cb = stage_cb
        self.started_wall = time.time()
        self.started_perf = time.time()
        self.arch, self.spec, self.param_count = M.resolve_arch(cfg["model"])
        self.spec_key = cfg["model"].lower()
        M.set_cpu_threads(int(cfg.get("workers", 4)))
        seed = int(cfg.get("seed", 7))
        random.seed(seed)
        np.random.seed(seed % (2**32))
        torch.manual_seed(seed)

        torch_device = cfg.get("torch_device")
        if not torch_device:
            torch_device = ("cuda" if cfg.get("device") == "gpu"
                            and torch.cuda.is_available() else "cpu")
        self.device = torch.device(torch_device)
        self.amp_dtype = None
        self.scaler = None
        amp_mode = str(cfg.get("amp", "auto")).lower()
        if self.device.type == "cuda" and amp_mode != "off":
            want = {"auto": None, "fp16": torch.float16, "bf16": torch.bfloat16}.get(amp_mode)
            if want is None:
                want = (torch.bfloat16 if torch.cuda.is_bf16_supported()
                        else torch.float16)
            elif want == torch.bfloat16 and not torch.cuda.is_bf16_supported():
                want = torch.float16
            if want == torch.float16:
                self.scaler = torch.amp.GradScaler("cuda")
            self.amp_dtype = want

        self._stage("creating simulator groups")
        group_specs = [g if isinstance(g, O.OpponentGroup) else O.OpponentGroup(**g)
                       for g in cfg["opponent_groups"]]
        self.groups = [SimGroup(g, seed + i * 977) for i, g in enumerate(group_specs)]
        self._stage("building policy network")
        self.learner = M.build_model(self.arch).train().to(self.device)
        ppo = self.spec["ppo"]
        self.opt = torch.optim.AdamW(
            self.learner.parameters(), lr=float(ppo["lr"]),
            betas=tuple(ppo["adam_betas"]), eps=float(ppo["adam_eps"]))
        self.norm = RunningNorm(32)
        self.match_stats = S.MatchStats()
        self.match_stats.begin_session()
        self.match_stats.note_matches_started(sum(g.spec.arenas for g in self.groups))

        self.steps = 0
        self.session_steps = 0
        self.updates = 0
        self.iteration = 0
        self.rate_samples = []
        self.peak_sps = 0.0
        self.losses = {"policy": None, "value": None, "entropy": None, "opp_id": None,
                       "kl": None, "grad_norm": None, "lr": float(ppo["lr"])}
        self.attn_grad = 0.0
        self.paused = False
        self.stop_requested = False
        self.quit_after_save = False
        self.last_checkpoint = None
        self.checkpoint_count = 0
        self.recoverable_step = 0
        self._interrupted = False
        self._in_ppo_update = False
        self._mirror = None
        self._next_snapshot_step = int(cfg.get("snapshot_every", 2_000_000))
        self._last_status_write = 0.0
        self._status_extra = {}
        self._install_signal_handlers()
        self._stage("restoring neural opponents")
        self._maybe_restore_neural_opponents()

    def _stage(self, msg: str) -> None:
        cb = getattr(self, "_stage_cb", None)
        if cb is not None:
            try:
                cb(msg)
            except Exception:
                pass

    def _install_signal_handlers(self):
        def handler(signum, frame):
            self._interrupted = True
        try:
            signal.signal(signal.SIGINT, handler)
            signal.signal(signal.SIGTERM, handler)
        except (ValueError, OSError):
            pass

    # ---------- neural opponents ----------

    def _ensure_mirror(self):
        if self._mirror is None:
            self._mirror = M.build_model(self.arch).eval().to(self.device)
            self._mirror.load_state_dict(self.learner.state_dict())
            for p in self._mirror.parameters():
                p.requires_grad_(False)

    def _load_opponent_model(self, path: Path):
        state = ckpt.load_checkpoint(path)
        arch = state.get("meta", {}).get("architecture") or self.arch
        opp = M.build_model(arch).eval().to(self.device)
        opp.load_state_dict(state["model"])
        for p in opp.parameters():
            p.requires_grad_(False)
        return opp

    def _maybe_restore_neural_opponents(self):
        for g in self.groups:
            if g.spec.kind != "neural":
                continue
            if g.spec.name == "selfplay":
                self._ensure_mirror()
                g.set_neural_opponent(self._mirror)
                continue
            target = g.spec.neural_weights
            path = None
            if target in (None, "latest", "best", "checkpoint", "historical"):
                row = ckpt.latest_valid_checkpoint()
                path = Path(row["path"]) if row else None
            else:
                p = Path(str(target))
                if not p.is_absolute():
                    p = paths.project_root() / p
                path = p if p.exists() else None
            if path is None:
                self._fallback_native(g)
                continue
            try:
                g.set_neural_opponent(self._load_opponent_model(path))
                g.opp_label = f"ckpt:{path.stem}"
            except Exception:
                self._fallback_native(g)

    def _fallback_native(self, g: SimGroup):
        g.spec.kind = "native"
        g.spec.native = "reference_chaser"
        g.opp_label = "reference_chaser(fallback)"
        g.reset(int(time.time()) % 100000)

    # ---------- control ----------

    def poll_control(self):
        if getattr(self, "_probe", False):
            return
        ctrl = paths.read_json(paths.control_path(), {}) or {}
        pause = bool(ctrl.get("pause"))
        if pause != self.paused:
            self.paused = pause
            self._status_extra["paused_by"] = "control-file" if pause else None
        if ctrl.get("stop"):
            self.stop_requested = True
        if ctrl.get("quit"):
            self.quit_after_save = True
            self.stop_requested = True
        if ctrl.get("save"):
            self._do_manual_save()
            ctrl["save"] = False
            paths.write_json_atomic(paths.control_path(), ctrl)

    # ---------- inference ----------

    def _infer(self, group: SimGroup, obs32: np.ndarray):
        """Returns (policy_logits, value_logits, new_hidden, normalized_obs)."""
        self.norm.update(obs32.reshape(-1, 32))
        xn = self.norm.normalize(obs32.reshape(-1, 32))
        if group.actor is not None:
            policy, value, hidden = group.actor.act(xn, group.hidden)
            group.hidden = hidden
            return policy, value, hidden, xn
        x = M.obs_to_tensor(xn).to(self.device)
        h = group.hidden.to(self.device) if group.hidden is not None else None
        with torch.no_grad(), torch.autocast(
                self.device.type, dtype=self.amp_dtype,
                enabled=self.amp_dtype is not None):
            out = self.learner(x, state=h, tactical=True)
        group.hidden = out["state"]
        return out["policy"].detach(), out["value"].detach(), group.hidden, xn

    def _neural_opponent_act(self, group: SimGroup, obs32: np.ndarray):
        if group.opp_model is None:
            return [DUMMY_ACTION] * obs32.shape[0]
        b = obs32.shape[0]
        x = np.zeros((b, 96), dtype=np.float32)
        x[:, :32] = self.norm.normalize(obs32.reshape(-1, 32)).reshape(b, 32)
        xt = torch.from_numpy(x).to(self.device)
        h = (group.opp_hidden.to(self.device)
             if group.opp_hidden is not None else None)
        with torch.no_grad(), torch.autocast(
                self.device.type, dtype=self.amp_dtype,
                enabled=self.amp_dtype is not None):
            out = group.opp_model(xt, state=h, tactical=True)
            group.opp_hidden = out["state"]
            logits = out["policy"].detach().float().cpu().numpy()
        return M.logits_to_actions_numpy(logits, deterministic=True)

    def _opp_class(self, group: SimGroup) -> int:
        if group.spec.kind == "neural":
            return OPP_CLASS["selfplay" if group.spec.name == "selfplay" else "historical"]
        label = group.opp_label
        if label in OPP_CLASS:
            return OPP_CLASS[label]
        tail = label.split(":")[-1].split("-")[-1]
        return OPP_CLASS.get(tail, OPP_CLASS.get(group.spec.name, 7))

    # ---------- rollout ----------

    def rollout_group(self, group: SimGroup, ticks: int, seed: int):
        sim = group.sim
        transitions = []
        gen = torch.Generator().manual_seed(seed)
        for _ in range(ticks):
            obs = group.obs
            active = ~group.prev_done
            obs32 = obs[:, 0, :].copy()
            hidden_in = group.hidden
            logits, value_logits, _, xn = self._infer(group, obs32)
            logits = logits.detach().cpu()
            actions, logp, entropy, choices = M.sample_actions_torch(
                logits, deterministic=False, generator=gen)
            value = M.value_expectation(value_logits).detach().cpu()

            opp_actions = None
            if group.spec.kind == "neural":
                opp_actions = self._neural_opponent_act(group, obs[:, 1, :].copy())

            combined = []
            for i, a in enumerate(actions):
                oa = opp_actions[i] if opp_actions is not None else DUMMY_ACTION
                combined.extend([a, oa])
            nxt, reward, done = sim.step(combined)
            nxt = np.asarray(nxt, dtype=np.float32).reshape(group.spec.arenas, 2, 32)
            reward = np.asarray(reward, dtype=np.float32)
            done = np.asarray(done, dtype=bool)
            rew0 = reward[0::2].copy()

            dealt = nxt[:, 0, 28].astype(np.float64)
            taken = nxt[:, 0, 29].astype(np.float64)
            hits = (nxt[:, 0, 30] > 0.5).astype(np.int64)
            # Reward shaping only: the native combat engine still accepts every swing.
            # Observation index 11 is attack strength before the next simulation tick.
            # Both fighters use attack speed 1.6, so the next tick adds 1/12.5 charge.
            swings = np.fromiter((bool(a[4]) for a in actions), dtype=bool,
                                 count=group.spec.arenas) & active
            charge = np.clip(obs32[:, 11] + 1.6 / 20.0, 0.0, 1.0)
            if self.cfg.get("attack_discipline", False):
                penalty = np.select(
                    [charge < 0.25, charge < 0.50, charge < 0.75],
                    [0.015, 0.008, 0.003], default=0.0)
                # Preserve useful low-charge finishing blows and tactical hits.
                penalty = np.where(hits > 0, penalty * 0.25, penalty)
                bonus = np.where((charge >= 0.90) & (hits > 0) & (dealt > 0), 0.02, 0.0)
                rew0 += np.where(swings, bonus - penalty, 0.0).astype(np.float32)
            group.attack_count += swings.astype(np.int64)
            group.dmg_dealt[active] += dealt[active]
            group.dmg_taken[active] += taken[active]
            group.hit_count[active] += hits[active]
            group.match_ticks[active] += 1

            transitions.append({
                "obs": torch.from_numpy(xn),
                "logits": logits,
                "logp": logp.detach(),
                "entropy": entropy.detach(),
                "choices": choices,
                "value": value,
                "reward": torch.from_numpy(rew0),
                "done": torch.from_numpy(done.astype(np.float32)),
                "valid": torch.from_numpy(active.copy()),
                "opp_id": self._opp_class(group),
                "hidden": (None if hidden_in is None
                           else hidden_in.detach().to(device="cpu", dtype=torch.float32, copy=True)),
            })

            new_done = done & ~group.prev_done
            if new_done.any():
                idxs = np.nonzero(new_done)[0]
                hp0 = nxt[idxs, 0, 8]
                hp1 = nxt[idxs, 1, 8]
                for j, ai in enumerate(idxs):
                    h0, h1 = float(hp0[j]), float(hp1[j])
                    if h0 > 0 and h1 <= 0:
                        result = "win"
                    elif h0 <= 0 and h1 > 0:
                        result = "loss"
                    else:
                        result = "draw"
                    self.match_stats.record(
                        result, group.opp_label,
                        float(group.dmg_dealt[ai]), float(group.dmg_taken[ai]),
                        bool(group.hit_count[ai] > 0), bool(group.attack_count[ai] > 0),
                        int(group.match_ticks[ai]), h0 if result == "win" else None,
                        attacks=int(group.attack_count[ai]), hits=int(group.hit_count[ai]))
                group.dmg_dealt[idxs] = 0.0
                group.dmg_taken[idxs] = 0.0
                group.hit_count[idxs] = 0
                group.attack_count[idxs] = 0
            group.prev_done = done.copy()
            group.obs = nxt
            self.steps += group.spec.arenas
            self.session_steps += group.spec.arenas

        return transitions

    def _maybe_reset_group(self, group: SimGroup) -> None:
        """Recycle arenas: reset the epoch when all matches ended, the match
        timeout elapsed, or nearly all arenas finished (survivors forfeit as draws)."""
        frac = float(group.prev_done.mean()) if group.spec.arenas else 0.0
        timeout = int(self.cfg.get("match_timeout_ticks", 2400))
        recycle = bool(group.prev_done.all()) or group.sim.tick >= timeout or frac >= 0.98
        if not recycle:
            return
        alive = ~group.prev_done
        idxs = np.nonzero(alive)[0]
        for ai in idxs:
            self.match_stats.record("draw", group.opp_label,
                                    float(group.dmg_dealt[ai]), float(group.dmg_taken[ai]),
                                    bool(group.hit_count[ai] > 0), False,
                                    int(group.match_ticks[ai]), None,
                                    attacks=int(group.attack_count[ai]),
                                    hits=int(group.hit_count[ai]))
        if len(idxs):
            group.dmg_dealt[idxs] = 0.0
            group.dmg_taken[idxs] = 0.0
            group.hit_count[idxs] = 0
            group.attack_count[idxs] = 0
            group.match_ticks[idxs] = 0
        group.reset((int(time.time() * 1000) + group.spec.arenas * 31) % (2**31))
        self.match_stats.note_matches_started(group.spec.arenas)

    # ---------- PPO ----------

    def _gae(self, rewards, dones, values, last_value, gamma, lam):
        T = len(rewards)
        advantages = []
        lastgaelam = torch.zeros_like(rewards[0])
        for t in range(T - 1, -1, -1):
            next_val = last_value if t == T - 1 else values[t + 1]
            nonterm = 1.0 - dones[t]
            delta = rewards[t] + gamma * next_val * nonterm - values[t]
            lastgaelam = delta + gamma * lam * nonterm * lastgaelam
            advantages.append(lastgaelam)
        advantages.reverse()
        return advantages

    @staticmethod
    def _logp_of(logits: torch.Tensor, choices: dict) -> torch.Tensor:
        total = torch.zeros(logits.shape[0], device=logits.device)
        for name, lo, hi in M.HEADS:
            head = logits[:, lo:hi].float()
            logp = torch.log_softmax(head, dim=-1)
            idx = choices[name].to(logits.device)
            total = total + logp.gather(1, idx[:, None].long()).squeeze(1)
        return total

    def ppo_update(self, all_transitions, last_values):
        ppo = self.spec["ppo"]
        gamma = float(ppo.get("gamma", 0.995))
        lam = float(ppo.get("gae_lambda", 0.95))
        clip = float(ppo.get("clip", 0.2))
        entropy_coef = self._entropy_coef()
        value_coef = float(ppo.get("value_coef", 0.5))
        opp_coef = float(ppo.get("opp_id_coef", 0.05))
        epochs = int(ppo.get("epochs", 2))
        minibatches = int(ppo.get("minibatches", 4))

        flat = []
        choice_names = [n for n, _, _ in M.HEADS]
        for gi, trans in enumerate(all_transitions):
            if not trans:
                continue
            rewards = [t["reward"] for t in trans]
            dones = [t["done"] for t in trans]
            values = [t["value"] for t in trans]
            last_v = last_values.get(gi, values[-1])
            advs = self._gae(rewards, dones, values, last_v, gamma, lam)
            for t, adv in zip(trans, advs):
                valid = t["valid"]
                if not bool(valid.any()):
                    continue
                flat.append({
                    "obs": t["obs"][valid], "logp": t["logp"][valid], "adv": adv[valid],
                    "value": t["value"][valid], "opp_id": t["opp_id"],
                    "choices": {n: v[valid] for n, v in t["choices"].items()},
                    "hidden": (None if t.get("hidden") is None else t["hidden"][:, valid]),
                })
        if not flat:
            return

        dev = self.device
        obs = torch.cat([f["obs"] for f in flat]).to(dev)
        old_logp = torch.cat([f["logp"] for f in flat]).to(dev)
        adv = torch.cat([f["adv"] for f in flat]).to(dev)
        vals = torch.cat([f["value"] for f in flat]).to(dev)
        hidden_size = int(self.spec["reflex_gru"]["hidden"])
        hidden_states = torch.cat([
            (f["hidden"] if f["hidden"] is not None
             else torch.zeros(1, f["obs"].shape[0], hidden_size))
            for f in flat
        ], dim=1).to(dev)
        rets = adv + vals
        adv = (adv - adv.mean()) / (adv.std() + 1e-8)
        opp_ids = torch.repeat_interleave(
            torch.tensor([f["opp_id"] for f in flat], dtype=torch.long),
            torch.tensor([f["obs"].shape[0] for f in flat])).to(dev)
        choices = {n: torch.cat([f["choices"][n] for f in flat]).to(dev)
                   for n in choice_names}

        total = obs.shape[0]
        mb = max(1, total // minibatches)
        metrics = {}
        self._in_ppo_update = True
        try:
            for _ in range(epochs):
                order = torch.randperm(total, device=dev)
                for start in range(0, total, mb):
                    idx = order[start:start + mb]
                    sub_choices = {n: choices[n][idx] for n in choice_names}
                    with torch.autocast(
                            dev.type, dtype=self.amp_dtype,
                            enabled=self.amp_dtype is not None):
                        out = self.learner(obs[idx], state=hidden_states.index_select(1, idx),
                                           tactical=True)
                        logits = out["policy"]
                        new_logp = self._logp_of(logits, sub_choices)
                        ratio = (new_logp - old_logp[idx]).exp()
                        surr1 = ratio * adv[idx]
                        surr2 = ratio.clamp(1 - clip, 1 + clip) * adv[idx]
                        policy_loss = -torch.min(surr1, surr2).mean()

                        ent = torch.zeros(idx.numel(), device=dev)
                        for _, lo, hi in M.HEADS:
                            head = logits[:, lo:hi].float()
                            logp = torch.log_softmax(head, dim=-1)
                            ent = ent - (logp.exp() * logp).sum(-1)

                        value_pred = M.value_expectation(out["value"])
                        value_loss = 0.5 * (rets[idx] - value_pred).pow(2).mean()
                        opp_loss = (nn.functional.cross_entropy(out["opp_id"].float(), opp_ids[idx])
                                    if opp_coef else torch.tensor(0.0, device=dev))
                        loss = (policy_loss + value_coef * value_loss
                                - entropy_coef * ent.mean() + opp_coef * opp_loss)

                    self.opt.zero_grad(set_to_none=True)
                    if self.scaler is not None:
                        self.scaler.scale(loss).backward()
                    else:
                        loss.backward()
                    if not torch.isfinite(loss):
                        self.opt.zero_grad(set_to_none=True)
                        raise FloatingPointError("Non-finite PPO loss; training stopped before optimizer step")
                    if self.scaler is not None:
                        self.scaler.unscale_(self.opt)
                    grad_norm = torch.nn.utils.clip_grad_norm_(
                        self.learner.parameters(), float(ppo.get("max_grad_norm", 0.5)))
                    if self.scaler is not None:
                        self.scaler.step(self.opt)
                        self.scaler.update()
                    else:
                        self.opt.step()
                    metrics = {
                        "policy": float(policy_loss.detach()),
                        "value": float(value_loss.detach()),
                        "entropy": float(ent.mean().detach()),
                        "opp_id": float(opp_loss.detach()) if opp_coef else None,
                        "kl": float((old_logp[idx] - new_logp).mean().detach()),
                        "grad_norm": float(grad_norm),
                        "attn_grad": M.attention_grad_activity(self.learner),
                    }
        finally:
            self._in_ppo_update = False
        if metrics:
            self.losses.update({k: v for k, v in metrics.items() if v is not None})
            self.attn_grad = metrics.get("attn_grad") or 0.0
        self.updates += 1
        self._update_mirror()
        self._maybe_snapshot()

    def _entropy_coef(self) -> float:
        ent = self.spec["ppo"].get("entropy_coef", {})
        if isinstance(ent, dict):
            start, end = float(ent.get("start", 0.01)), float(ent.get("end", 0.001))
            anneal = float(ent.get("anneal_steps", 30_000_000))
        else:
            start, end, anneal = float(ent), float(ent) * 0.1, 30_000_000
        progress = min(1.0, self.steps / max(anneal, 1))
        return start + (end - start) * progress

    def _lr(self) -> float:
        base = float(self.spec["ppo"]["lr"])
        horizon = self.cfg.get("total_steps_estimate")
        progress = min(1.0, self.steps / horizon) if horizon else min(1.0, self.updates / 20000.0)
        lr = base * (1.0 - 0.75 * progress)
        for g in self.opt.param_groups:
            g["lr"] = lr
        return lr

    def _update_mirror(self):
        if self._mirror is None:
            return
        decay = float(self.cfg.get("mirror_decay", 0.995))
        with torch.no_grad():
            for mp, lp in zip(self._mirror.parameters(), self.learner.parameters()):
                mp.mul_(decay).add_(lp.detach(), alpha=1.0 - decay)
            for mb, lb in zip(self._mirror.buffers(), self.learner.buffers()):
                mb.copy_(lb)

    def _maybe_snapshot(self):
        every = int(self.cfg.get("snapshot_every", 2_000_000))
        if every <= 0 or self.steps < self._next_snapshot_step:
            return
        self._next_snapshot_step += every
        try:
            snap = {
                "model": {k: v.detach().cpu().clone() for k, v in self.learner.state_dict().items()},
                "meta": {"format": ckpt.FORMAT, "architecture": self.arch,
                         "step": self.steps, "kind": "league-snapshot"},
            }
            ckpt.save_checkpoint(snap, paths.league_dir(), f"snap-{self.steps:010d}", pinned=True)
            ckpt.prune_league()
        except Exception:
            pass

    # ---------- checkpointing ----------

    def state_dict(self) -> dict:
        hidden_state = {}
        for i, g in enumerate(self.groups):
            if g.hidden is not None:
                hidden_state[f"group{i}"] = g.hidden.detach().cpu()
        return {
            "model": {k: v.detach().cpu() for k, v in self.learner.state_dict().items()},
            "optimizer": self.opt.state_dict(),
            "steps": self.steps,
            "session_steps": self.session_steps,
            "updates": self.updates,
            "iteration": self.iteration,
            "match_stats": self.match_stats.state_dict(),
            "norm": self.norm.state_dict(),
            "hidden": hidden_state,
            "rng": {
                "torch": torch.get_rng_state(),
                "numpy": np.random.get_state(),
                "python": random.getstate(),
            },
            "next_snapshot_step": self._next_snapshot_step,
            "mirror": ({k: v.detach().cpu() for k, v in self._mirror.state_dict().items()}
                       if self._mirror is not None else None),
            "meta": {
                "format": ckpt.FORMAT,
                "architecture": self.arch,
                "architecture_key": self.spec_key,
                "config": self.cfg,
                "created": time.time(),
                "steps": self.steps,
                "updates": self.updates,
                "recoverable_step": self.recoverable_step,
            },
        }

    def save_auto(self) -> Path | None:
        self.recoverable_step = self.steps
        self.checkpoint_count += 1
        path = ckpt.save_checkpoint(self.state_dict(), paths.checkpoint_dir(),
                                    f"auto-{self.recoverable_step:010d}")
        ckpt.rotate_auto_checkpoints()
        self.last_checkpoint = {"file": path.name, "path": str(path), "step": self.steps,
                                "bytes": path.stat().st_size, "saved_at": time.time()}
        return path

    def _do_manual_save(self) -> Path | None:
        try:
            path = ckpt.save_checkpoint(self.state_dict(), paths.pinned_dir(),
                                        f"manual-{int(time.time())}", pinned=True)
            self._status_extra["last_manual_save"] = str(path)
            return path
        except Exception as exc:
            self._status_extra["save_error"] = repr(exc)
            return None

    def final_save(self) -> Path | None:
        return self.save_auto()

    # ---------- status ----------

    def _avg_sps(self):
        elapsed = time.time() - self.started_perf
        return self.session_steps / max(elapsed, 1e-9) if elapsed > 0.5 else None

    def _current_sps(self):
        if len(self.rate_samples) < 2:
            return self._avg_sps()
        (t1, s1), (t0, s0) = self.rate_samples[-1], self.rate_samples[-2]
        return (s1 - s0) / max(t1 - t0, 1e-9)

    def status_dict(self) -> dict:
        now = time.time()
        elapsed = now - self.started_wall
        cfg = self.cfg
        duration = cfg.get("duration_s")
        max_steps = cfg.get("max_steps")
        pct = remaining = eta = None
        if duration:
            pct = min(100.0, 100.0 * elapsed / duration)
            remaining = max(0.0, duration - elapsed)
            eta = now + remaining
        elif max_steps:
            pct = min(100.0, 100.0 * self.session_steps / max(max_steps, 1))
            sps = self._avg_sps()
            if sps:
                remaining = max(0.0, (max_steps - self.session_steps) / sps)
                eta = now + remaining
        sps = self._current_sps()
        est_final = None
        if sps and sps > 0:
            horizon = duration or ((max_steps - self.steps) / sps if max_steps and max_steps > self.steps else None)
            if horizon:
                est_final = self.steps + sps * horizon
        try:
            ckpt_bytes = sum(p.stat().st_size for p in paths.checkpoint_dir().glob("*.pt"))
        except OSError:
            ckpt_bytes = 0
        try:
            retained = len(list(paths.checkpoint_dir().glob("auto-*.pt")))
        except OSError:
            retained = 0
        next_save_in = None
        if self.last_checkpoint and self.last_checkpoint.get("saved_at"):
            next_save_in = max(0.0, 5.0 - (now - self.last_checkpoint["saved_at"]))
        hw = telemetry.cpu_stats()
        hw.update(telemetry.gpu_stats())
        backend = self._status_extra.get("backend_active", "cpu")
        match_dict = self.match_stats.to_dict()
        match_dict["matches_per_second"] = self.match_stats.matches_per_second(elapsed)
        return {
            "pid": os.getpid(),
            "state": "paused" if self.paused else ("stopping" if self.stop_requested else "training"),
            "architecture": self.arch,
            "model_key": self.spec_key,
            "opponent": cfg.get("opponent"),
            "parameters": self.param_count,
            "device": backend,
            "device_name": self._status_extra.get("device_name"),
            "torch_device": str(self.device),
            "amp_dtype": str(self.amp_dtype) if self.amp_dtype is not None else None,
            "elapsed_s": elapsed,
            "session_steps": self.session_steps,
            "lifetime_steps": self.steps,
            "target_steps": cfg.get("max_steps"),
            "target_duration_s": cfg.get("duration_s"),
            "steps_per_second": sps,
            "avg_steps_per_second": self._avg_sps(),
            "peak_steps_per_second": self.peak_sps,
            "percent_done": pct,
            "estimated_final_steps": est_final,
            "remaining_s": remaining,
            "eta_epoch": eta,
            "iteration": self.iteration,
            "updates": self.updates,
            "learning_rate": self.opt.param_groups[0]["lr"],
            "policy_loss": self.losses.get("policy"),
            "critic_loss": self.losses.get("value"),
            "entropy": self.losses.get("entropy"),
            "grad_norm": self.losses.get("grad_norm"),
            "ppo_kl": self.losses.get("kl"),
            "opp_prediction_loss": self.losses.get("opp_id"),
            "attention_grad_activity": self.attn_grad,
            "curriculum_stage": self._status_extra.get("curriculum", "-"),
            "matches": match_dict,
            "active_arenas": sum(g.spec.arenas for g in self.groups),
            "parallel_groups": len(self.groups),
            "workers": self.cfg.get("workers", 4),
            "threads": torch.get_num_threads(),
            "checkpoint": self.last_checkpoint,
            "checkpoint_count": self.checkpoint_count,
            "seconds_to_next_checkpoint": next_save_in,
            "checkpoint_retain": ckpt.AUTO_KEEP,
            "checkpoint_retained": retained,
            "checkpoint_storage_mb": ckpt_bytes / 1048576,
            "recoverable_step": self.recoverable_step,
            "opponents": [g.opp_label for g in self.groups],
            **hw,
            "timestamp": now,
        }

    def write_status(self, force: bool = False):
        now = time.time()
        if not force and now - self._last_status_write < 0.5:
            return
        self._last_status_write = now
        try:
            paths.write_json_atomic(paths.status_path(), self.status_dict())
        except Exception:
            pass

    # ---------- main loop ----------

    def run(self, actor_backend: str = "cpu"):
        self._stage(f"initializing {actor_backend} actor backend")
        # Per-group actors for offload backends; CPU uses the learner directly.
        backend_info = {"backend_active": actor_backend, "device_name": None}
        for g in self.groups:
            if actor_backend in ("hybrid", "gpu-openvino"):
                try:
                    g.actor, info = devices.make_actor(
                        actor_backend, self.arch, self.spec, g.spec.arenas)
                    backend_info.update(info)
                except Exception as exc:
                    backend_info["backend_active"] = "cpu"
                    backend_info["fallback_reason"] = repr(exc)
                    g.actor = None
            elif actor_backend == "gpu":
                if self.device.type == "cuda":
                    # The learner itself runs on CUDA; no per-group actor needed.
                    g.actor = None
                    backend_info.update(
                        backend_active="gpu-cuda",
                        device_name=torch.cuda.get_device_name(0))
                else:
                    g.actor, info = devices.make_actor(
                        "gpu", self.arch, self.spec, g.spec.arenas)
                    backend_info.update(info)
            else:
                g.actor = None
        self._status_extra.update(backend_info)
        self._probe = bool(self.cfg.get("probe"))
        if not self._probe:
            try:
                paths.write_json_atomic(paths.lock_path(), {
                    "pid": os.getpid(), "started": time.time(),
                    "architecture": self.arch, "opponent": self.cfg.get("opponent", "")})
                paths.write_json_atomic(paths.control_path(), {})
            except Exception:
                pass

        last_ckpt_time = time.time()
        next_status = 0.0
        self._stage("training loop started")
        try:
            while True:
                self.poll_control()
                if self._interrupted or self.stop_requested:
                    break
                if self.paused:
                    time.sleep(0.25)
                    self.write_status()
                    continue

                self._schedule_opponents()
                t_iter = time.time()
                all_transitions = []
                last_values = {}
                for gi, g in enumerate(self.groups):
                    trans = self.rollout_group(g, int(self.cfg.get("rollout_ticks", 16)),
                                               seed=int(t_iter * 1000) + gi)
                    all_transitions.append(trans)
                    if trans:
                        try:
                            obs32 = self._last_obs32(g)
                            self.norm.update(obs32.reshape(-1, 32))
                            xn = self.norm.normalize(obs32.reshape(-1, 32))
                            xt = M.obs_to_tensor(xn).to(self.device)
                            h = (g.hidden.to(self.device)
                                 if g.hidden is not None else None)
                            with torch.no_grad(), torch.autocast(
                                    self.device.type, dtype=self.amp_dtype,
                                    enabled=self.amp_dtype is not None):
                                out = self.learner(xt, state=h, tactical=True)
                            last_values[gi] = M.value_expectation(out["value"]).detach().cpu()
                        except Exception:
                            last_values[gi] = trans[-1]["value"]
                    self._maybe_reset_group(g)

                # Sync inference actors to the latest learner weights.
                for g in self.groups:
                    if g.actor is not None:
                        try:
                            g.actor.maybe_sync(self.learner, self.updates)
                        except Exception:
                            pass

                self._lr()
                self.iteration += 1
                self.ppo_update(all_transitions, last_values)

                now = time.time()
                dt = now - t_iter
                if dt > 0:
                    produced = sum(len(t) * g.spec.arenas for t, g in zip(all_transitions, self.groups))
                    inst = produced / dt
                    self.rate_samples.append((now, self.session_steps))
                    if len(self.rate_samples) > 64:
                        self.rate_samples.pop(0)
                    self.peak_sps = max(self.peak_sps, inst)

                wr = self.match_stats.recent_win_rate(200)
                if self.cfg.get("opponent") in ("adaptive", "random"):
                    lvl = self._adaptive_level(wr)
                    self._status_extra["curriculum"] = f"{lvl} (wr200={wr and round(wr, 2)})"

                if now - last_ckpt_time >= float(self.cfg.get("checkpoint_interval_s", 5.0)):
                    if not self.cfg.get("no_save"):
                        try:
                            self.save_auto()
                        except Exception as exc:
                            self._status_extra["checkpoint_error"] = repr(exc)
                    last_ckpt_time = now

                if self.iteration % 20 == 0:
                    if any(not torch.isfinite(p).all() for p in self.learner.parameters()):
                        self._status_extra["nan_weights"] = True
                        break

                if self._done():
                    break
                if now >= next_status:
                    if not self._probe:
                        self.write_status()
                        if self.cfg.get("live", True):
                            try:
                                from . import dashboard
                                dashboard.poll_keys(self)
                            except Exception:
                                pass
                    next_status = now + 1.0
        finally:
            for g in self.groups:
                if g.actor is not None:
                    try:
                        g.actor.close()
                    except Exception:
                        pass
            if not self._probe:
                try:
                    paths.lock_path().unlink(missing_ok=True)
                except OSError:
                    pass

        if not self.cfg.get("no_save"):
            try:
                self.final_save()
            except Exception:
                pass
        if not self._probe:
            self.write_status(force=True)
        return self.status_dict()

    def _last_obs32(self, group: SimGroup) -> np.ndarray:
        obs = np.asarray(group.sim.get_observations(), dtype=np.float32)
        return obs.reshape(group.spec.arenas, 2, 32)[:, 0, :]

    def _schedule_opponents(self):
        opp = self.cfg.get("opponent", "medium")
        level = None
        if opp == "adaptive":
            level = self._adaptive_level(self.match_stats.recent_win_rate(200))
        elif opp == "random":
            level = random.choice(["easy", "medium", "hard"])
        if level:
            for g in self.groups:
                if g.spec.name in ("adaptive", "random") and g.difficulty != level and g.sim.tick == 0:
                    g.apply_difficulty(level)

    def _adaptive_level(self, win_rate):
        return O.adaptive_level(win_rate, self.match_stats.completed)

    def _done(self) -> bool:
        if self._interrupted or self.stop_requested:
            return True
        duration = self.cfg.get("duration_s")
        if duration and (time.time() - self.started_wall) >= duration:
            return True
        max_steps = self.cfg.get("max_steps")
        if max_steps and self.session_steps >= max_steps:
            return True
        return False

    # ---------- resume ----------

    @classmethod
    def from_checkpoint(cls, cfg: dict, checkpoint_path: Path, stage_cb=None) -> "Trainer":
        state = ckpt.load_checkpoint(checkpoint_path)
        meta = state.get("meta", {})
        saved_cfg = dict(meta.get("config") or {})
        overrides = {k: v for k, v in cfg.items() if v is not None}
        merged = dict(saved_cfg)
        merged.update(overrides)
        saved_key = meta.get("architecture_key")
        if cfg.get("model") and cfg["model"] != "auto" and saved_key:
            if cfg["model"].lower() != saved_key:
                raise RuntimeError(
                    f"checkpoint architecture {saved_key} differs from requested "
                    f"{cfg['model']}; refusing to silently switch architectures")
        merged["model"] = saved_key or merged.get("model", "speed")
        trainer = cls(merged, stage_cb=stage_cb)
        trainer._stage("restoring checkpoint state")
        trainer._restore_state(state)
        return trainer

    def _restore_state(self, state: dict):
        self.learner.load_state_dict(state["model"])
        self.opt.load_state_dict(state["optimizer"])
        self.steps = int(state.get("steps", 0))
        self.session_steps = 0
        self.updates = int(state.get("updates", 0))
        self.iteration = int(state.get("iteration", 0))
        self.match_stats = S.MatchStats.from_state(state.get("match_stats"))
        self.match_stats.begin_session()
        self.match_stats.note_matches_started(sum(g.spec.arenas for g in self.groups))
        if state.get("norm"):
            self.norm = RunningNorm.from_state(state["norm"])
        rng = state.get("rng") or {}
        try:
            if rng.get("torch") is not None:
                torch.set_rng_state(rng["torch"])
            if rng.get("numpy") is not None:
                np.random.set_state(rng["numpy"])
            if rng.get("python") is not None:
                random.setstate(rng["python"])
        except Exception:
            pass
        hidden = state.get("hidden") or {}
        for i, g in enumerate(self.groups):
            key = f"group{i}"
            if key in hidden:
                try:
                    h = hidden[key].detach().to(torch.float32)
                    if h.shape[1] == g.spec.arenas:
                        g.hidden = h
                except Exception:
                    pass
        if state.get("mirror"):
            self._ensure_mirror()
            self._mirror.load_state_dict(state["mirror"])
        self._next_snapshot_step = int(state.get("next_snapshot_step", self._next_snapshot_step))
        self.recoverable_step = self.steps
        self._maybe_restore_neural_opponents()
