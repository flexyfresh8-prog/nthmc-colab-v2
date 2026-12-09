from __future__ import annotations

import time

import numpy as np
import torch
from torch import nn

from .model import build_model, load_configs, obs_to_tensor


class TorchActor:
    """CPU PyTorch inference path (also used for GPU if CUDA were available)."""

    name = "cpu"

    def __init__(self, model: nn.Module, device: str = "cpu"):
        self.model = model
        self.device = device
        self._torch_device = torch.device(device)

    def act(self, obs32: np.ndarray, hidden):
        x = obs_to_tensor(obs32).to(self._torch_device)
        h = hidden.to(self._torch_device) if hidden is not None else None
        with torch.no_grad():
            out = self.model(x, state=h, tactical=True)
        return out["policy"], out["value"], out["state"]

    def maybe_sync(self, model: nn.Module, update_idx: int) -> None:
        self.sync_from(model)

    def sync_from(self, model: nn.Module) -> None:
        self.model.load_state_dict(model.state_dict())

    def close(self) -> None:
        pass


class _CompiledPolicy:
    """One compiled OpenVINO inference engine (single-threaded use)."""

    def __init__(self, arch: str, spec: dict, batch: int, ov_device: str, weights=None):
        from openvino import Core, convert_model

        model = build_model(arch)
        if weights is not None:
            model.load_state_dict(weights)
        model.eval()
        hidden = spec["reflex_gru"]["hidden"]

        class Wrapper(nn.Module):
            def __init__(self, m):
                super().__init__()
                self.m = m

            def forward(self, obs, hidden_state):
                out = self.m(obs, state=hidden_state, tactical=True)
                return out["policy"], out["pred"], out["opp_id"], out["value"], out["state"]

        wrapper = Wrapper(model).eval()
        ov = convert_model(
            wrapper,
            example_input=(torch.zeros(batch, 96), torch.zeros(1, batch, hidden)),
        )
        core = Core()
        self.compiled = core.compile_model(ov, ov_device)
        self.device_name = core.get_property(ov_device, "FULL_DEVICE_NAME")
        self.hidden_size = hidden
        self.batch = batch
        self._request = None

    def act(self, obs96: np.ndarray, hidden: np.ndarray):
        b = obs96.shape[0]
        if self._request is None:
            self._request = self.compiled.create_infer_request()
        inputs = self.compiled.inputs
        result = self._request.infer({inputs[0]: obs96, inputs[1]: hidden})
        vals = list(result.values())
        return vals[0], vals[3], vals[4]  # policy logits, value logits, new hidden

    def close(self) -> None:
        self.compiled = None
        self._request = None


class OpenVINOActor:
    """Hybrid actor: OpenVINO-compiled recurrent policy on Iris Xe/CPU.

    Weight syncs rebuild the compiled model on a background thread so the
    training loop never stalls; inference keeps using the previous compile
    until the new one is ready.
    """

    name = "hybrid-openvino"

    _MISSING = object()

    def __init__(self, arch: str, spec: dict, batch: int, ov_device: str, weights=None):
        self.arch = arch
        self.spec = spec
        self.batch = batch
        self.ov_device = ov_device
        self.impl = _CompiledPolicy(arch, spec, batch, ov_device, weights)
        self._pending = None
        self._result = self._MISSING
        self.syncs = 0

    @property
    def device_name(self):
        return self.impl.device_name

    @property
    def hidden_size(self):
        return self.impl.hidden_size

    def act(self, obs32: np.ndarray, hidden):
        b = obs32.shape[0]
        x = np.zeros((b, 96), dtype=np.float32)
        x[:, : min(obs32.shape[1], 96)] = obs32[:, :96]
        h = hidden
        if h is None:
            h = np.zeros((1, b, self.impl.hidden_size), dtype=np.float32)
        elif isinstance(h, torch.Tensor):
            h = h.detach().cpu().numpy().astype(np.float32)
        policy, value, new_hidden = self.impl.act(x, h)
        return (
            torch.from_numpy(np.asarray(policy, dtype=np.float32)),
            torch.from_numpy(np.asarray(value, dtype=np.float32)),
            torch.from_numpy(np.asarray(new_hidden, dtype=np.float32)),
        )

    def maybe_sync(self, model: nn.Module, update_idx: int) -> None:
        self._collect()
        if self._pending is not None and self._pending.is_alive():
            return
        weights = {k: v.detach().to("cpu", copy=True) for k, v in model.state_dict().items()}
        args = (self.arch, self.spec, self.batch, self.ov_device)

        def job():
            try:
                return _CompiledPolicy(*args, weights)
            except Exception:
                return None

        import threading
        self._pending = threading.Thread(target=lambda: setattr(self, "_result", job()),
                                         daemon=True)
        self._pending.start()

    def _collect(self) -> None:
        result = self._result
        self._result = self._MISSING
        if result is self._MISSING or result is None:
            return
        old = self.impl
        self.impl = result
        try:
            old.close()
        except Exception:
            pass
        self.syncs += 1

    def close(self) -> None:
        try:
            self.impl.close()
        except Exception:
            pass


def make_actor(backend: str, arch: str, spec: dict, arenas: int, weights=None):
    """Returns (actor, info_dict)."""
    info = {"backend_requested": backend, "backend_active": None, "device_name": None}
    if backend == "gpu":
        try:
            import torch as _t

            if _t.cuda.is_available():
                model = build_model(arch)
                if weights is not None:
                    model.load_state_dict(weights)
                model = model.to("cuda").eval()
                info.update(backend_active="gpu-cuda", device_name=_t.cuda.get_device_name(0))
                return TorchActor(model, "cuda"), info
        except Exception:
            pass
        info["backend_active"] = "cpu"
        info["fallback_reason"] = "CUDA unavailable or failed; fell back to CPU"
        model = build_model(arch)
        if weights is not None:
            model.load_state_dict(weights)
        return TorchActor(model.eval()), info

    if backend in ("hybrid", "gpu-openvino"):
        try:
            from .telemetry import openvino_devices

            devs = openvino_devices()
            ov_dev = "GPU" if "GPU" in devs else ("CPU" if "CPU" in devs else None)
            if ov_dev is None:
                raise RuntimeError("OpenVINO has no usable device")
            actor = OpenVINOActor(arch, spec, arenas, ov_dev, weights)
            info.update(backend_active=f"hybrid-openvino:{ov_dev.lower()}",
                        device_name=actor.device_name)
            return actor, info
        except Exception as exc:
            info["backend_active"] = "cpu"
            info["fallback_reason"] = f"OpenVINO hybrid failed ({exc}); fell back to CPU"

    model = build_model(arch)
    if weights is not None:
        model.load_state_dict(weights)
    info["backend_active"] = "cpu"
    info["device_name"] = None
    return TorchActor(model.eval()), info
