from __future__ import annotations

import os
import re
import shutil
import sys
import threading
import time

from . import paths
from .telemetry import process_memory_mb

try:
    import msvcrt
except ImportError:  # non-Windows fallback
    msvcrt = None

C = {
    "reset": "\033[0m", "bold": "\033[1m", "dim": "\033[2m",
    "green": "\033[32m", "red": "\033[31m", "yellow": "\033[33m",
    "blue": "\033[36m", "magenta": "\033[35m", "white": "\033[37m",
    "gray": "\033[90m", "bg": "\033[40m",
}


def _fmt(v, spec="{}", na="N/A"):
    if v is None:
        return na
    try:
        return spec.format(v)
    except Exception:
        return str(v)


def _bar(pct, width=20):
    pct = max(0.0, min(100.0, pct or 0.0))
    filled = int(round(width * pct / 100.0))
    color = C["green"] if pct < 70 else (C["yellow"] if pct < 95 else C["red"])
    return f"{color}{'█' * filled}{C['gray']}{'░' * (width - filled)}{C['reset']} {pct:5.1f}%"


def _kv(k, v):
    return f"{C['gray']}{k:<22}{C['reset']}{v}"


def render(st: dict, detail: bool = False) -> str:
    m = st.get("matches") or {}
    lines = []
    add = lines.append
    add(f"{C['bg']}{C['bold']}{C['white']} NTHMC {C['reset']}{C['bg']}{C['dim']} {st.get('architecture','?')} "
        f"| {st.get('device','cpu')} | {_fmt(st.get('parameters'), '{:,}')} params{C['reset']}")
    state = st.get("state", "?")
    state_color = {"training": C["green"], "paused": C["yellow"], "stopping": C["red"]}.get(state, C["white"])
    add(f"{C['bg']}{state_color}●{C['reset']}{C['bg']} {state.upper()}  "
        f"{_kv('elapsed', _fmt(st.get('elapsed_s'), '{:.0f}s'))}"
        f"{_kv('session', _fmt(st.get('session_steps'), '{:,}'))}"
        f"{_kv('lifetime', _fmt(st.get('lifetime_steps'), '{:,}'))}{C['reset']}")
    target = st.get("target_steps") or st.get("target_duration_s")
    target_txt = _fmt(target, "{:,} steps") if st.get("target_steps") else (
        _fmt(st.get("target_duration_s"), "{:.0f}s") if st.get("target_duration_s") else "continuous")
    add(f"{C['bg']}progress {_bar(st.get('percent_done'))}  "
        f"{_kv('target', target_txt)}"
        f"{_kv('remaining', _fmt(st.get('remaining_s'), '{:.0f}s'))}"
        f"{_kv('eta', time.strftime('%H:%M', time.localtime(st['eta_epoch'])) if st.get('eta_epoch') else 'N/A')}{C['reset']}")
    add(f"{C['bg']}{_kv('steps/s', _fmt(st.get('steps_per_second'), '{:,.1f}'))}"
        f"{_kv('avg', _fmt(st.get('avg_steps_per_second'), '{:,.1f}'))}"
        f"{_kv('peak', _fmt(st.get('peak_steps_per_second'), '{:,.1f}'))}"
        f"{_kv('est.final', _fmt(st.get('estimated_final_steps'), '{:,}'))}{C['reset']}")
    add(f"{C['bg']}{_kv('iter', _fmt(st.get('iteration'), '{}'))}"
        f"{_kv('updates', _fmt(st.get('updates'), '{}'))}"
        f"{_kv('lr', _fmt(st.get('learning_rate'), '{:.2e}'))}{C['reset']}")
    add(f"{C['bg']}{C['bold']}MATCHES{C['reset']}{C['bg']}  "
        f"{_kv('active', _fmt(st.get('active_arenas'), '{}'))}"
        f"{_kv('started', _fmt(m.get('matches_started'), '{:,}'))}"
        f"{_kv('done', _fmt(m.get('completed'), '{:,}'))}"
        f"{_kv('rate', _fmt(m.get('matches_per_second') if 'matches_per_second' in m else None, '{:.2f}'))}{C['reset']}")
    wr100 = m.get("win_rate_100")
    wr1000 = m.get("win_rate_1000")
    wld = f"{m.get('wins', 0)}/{m.get('losses', 0)}/{m.get('draws', 0)}"
    streak = f"{m.get('current_win_streak', 0)}/{m.get('current_loss_streak', 0)}"
    sesswl = f"{m.get('session_wins', 0)}/{m.get('session_losses', 0)}"
    add(f"{C['bg']}{_kv('W/L/D', wld)}"
        f"{_kv('winrate', _fmt(m.get('win_rate'), '{:.1%}'))}"
        f"{_kv('@100', _fmt(wr100, '{:.1%}'))}"
        f"{_kv('@1000', _fmt(wr1000, '{:.1%}'))}"
        f"{_kv('streak', streak)}{C['reset']}")
    add(f"{C['bg']}{_kv('sess W/L', sesswl)}"
        f"{_kv('avg dur', _fmt(m.get('avg_match_ticks'), '{:.0f}t'))}"
        f"{_kv('dmg', _fmt(m.get('avg_damage_dealt'), '{:.2f}'))}"
        f"{_kv('taken', _fmt(m.get('avg_damage_taken'), '{:.2f}'))}"
        f"{_kv('acc', _fmt(m.get('hit_accuracy'), '{:.1%}'))}"
        f"{_kv('atk/m', _fmt(m.get('attacks_per_match'), '{:.1f}'))}"
        f"{_kv('hit/m', _fmt(m.get('hits_per_match'), '{:.1f}'))}"
        f"{_kv('hp@win', _fmt(m.get('avg_hp_after_win'), '{:.1f}'))}"
        f"{_kv('elo', _fmt(m.get('elo'), '{:.0f}'))}{C['reset']}")
    if detail:
        for name, b in (m.get("by_opponent") or {}).items():
            add(f"{C['bg']}{C['gray']}  vs {name:<18} {b.get('wins',0)}W {b.get('losses',0)}L "
                f"{b.get('draws',0)}D  wr={_fmt(b.get('win_rate'), '{:.0%}')}{C['reset']}")
    add(f"{C['bg']}{C['bold']}NN{C['reset']}{C['bg']}  "
        f"{_kv('pol', _fmt(st.get('policy_loss'), '{:.4f}'))}"
        f"{_kv('crit', _fmt(st.get('critic_loss'), '{:.4f}'))}"
        f"{_kv('ent', _fmt(st.get('entropy'), '{:.4f}'))}"
        f"{_kv('kl', _fmt(st.get('ppo_kl'), '{:.4f}'))}"
        f"{_kv('opp-pred', _fmt(st.get('opp_prediction_loss'), '{:.4f}'))}"
        f"{_kv('attn∇', _fmt(st.get('attention_grad_activity'), '{:.3f}'))}"
        f"{_kv('stage', st.get('curriculum_stage') or '-')}{C['reset']}")
    add(f"{C['bg']}{C['bold']}HW{C['reset']}{C['bg']}  "
        f"{_kv('cpu', _fmt(st.get('cpu_percent'), '{:.0f}%'))}"
        f"{_kv('gpu', _fmt(st.get('gpu_util_percent'), '{:.0f}%'))}"
        f"{_kv('ram', _fmt(st.get('ram_used_gb'), '{:.1f}G'))}"
        f"{_kv('cpuT', _fmt(st.get('cpu_temp_c'), '{:.0f}C'))}"
        f"{_kv('clk', _fmt(st.get('cpu_clock_mhz'), '{:.0f}MHz'))}"
        f"{_kv('thr', _fmt(st.get('threads'), '{}'))}"
        f"{_kv('procMB', _fmt(process_memory_mb(), '{:.0f}'))}{C['reset']}")
    ck = st.get("checkpoint") or {}
    add(f"{C['bg']}{C['bold']}CKPT{C['reset']}{C['bg']}  "
        f"{_kv('last', ck.get('file', 'none'))}"
        f"{_kv('step', _fmt(ck.get('step'), '{:,}'))}"
        f"{_kv('next-in', _fmt(st.get('seconds_to_next_checkpoint'), '{:.1f}s'))}"
        f"{_kv('sizeMB', _fmt((ck.get('bytes') or 0) / 1048576, '{:.1f}'))}"
        f"{_kv('retained', _fmt(st.get('checkpoint_retained'), '{}') + '/' + _fmt(st.get('checkpoint_retain'), '{}'))}"
        f"{_kv('storeMB', _fmt(st.get('checkpoint_storage_mb'), '{:.1f}'))}"
        f"{_kv('recover@', _fmt(st.get('recoverable_step'), '{:,}'))}{C['reset']}")
    add(f"{C['bg']}{C['dim']}P pause  R resume  S save  Q save+quit  M details  H help  Ctrl+C graceful{C['reset']}")
    return "\n".join(lines)


def poll_keys(trainer) -> None:
    """Non-blocking keyboard handling; mutates trainer state / control file."""
    if msvcrt is None:
        return
    while msvcrt.kbhit():
        ch = msvcrt.getwch()
        if ch in ("\x00", "\xe0"):
            try:
                ch = msvcrt.getwch()
            except Exception:
                continue
        low = ch.lower()
        if low == "p":
            trainer.paused = not trainer.paused
            trainer._status_extra["paused_by"] = "keyboard" if trainer.paused else None
        elif low == "r":
            trainer.paused = False
            trainer._status_extra.pop("paused_by", None)
        elif low == "s":
            try:
                trainer._do_manual_save()
            except Exception:
                pass
        elif low == "q":
            trainer.quit_after_save = True
            trainer.stop_requested = True
            try:
                trainer._do_manual_save()
            except Exception:
                pass
        elif low == "m":
            trainer._status_extra["detail"] = not trainer._status_extra.get("detail", False)
        elif low == "h":
            trainer._status_extra["show_help"] = True


_ANSI_RE = re.compile(r"\033\[[0-9;]*[A-Za-z]")


def strip_ansi(text: str) -> str:
    return _ANSI_RE.sub("", text)


def _enable_windows_vt() -> bool:
    try:
        import ctypes

        kernel32 = ctypes.windll.kernel32
        handle = kernel32.GetStdHandle(-11)  # STD_OUTPUT_HANDLE
        mode = ctypes.c_ulong(0)
        if not kernel32.GetConsoleMode(handle, ctypes.byref(mode)):
            return False
        ENABLE_VIRTUAL_TERMINAL_PROCESSING = 0x0004
        if mode.value & ENABLE_VIRTUAL_TERMINAL_PROCESSING:
            return True
        return bool(kernel32.SetConsoleMode(handle, mode.value | ENABLE_VIRTUAL_TERMINAL_PROCESSING))
    except Exception:
        return False


def ansi_supported() -> bool:
    """True when the terminal understands ANSI escape sequences (CMD/PS/SSH)."""
    try:
        if not sys.stdout.isatty():
            return False
        if os.environ.get("NO_COLOR") or os.environ.get("TERM") == "dumb":
            return False
        if os.name == "nt":
            return _enable_windows_vt()
        term = os.environ.get("TERM", "")
        return bool(term) and "dumb" not in term
    except Exception:
        return False


def _truncate_lines(text: str, width: int) -> str:
    out = []
    for line in text.split("\n"):
        plain = strip_ansi(line)
        if len(plain) > width:
            line = line[: len(line) - (len(plain) - width)]
        out.append(line)
    return "\n".join(out)


def _console_safe(text: str) -> str:
    enc = getattr(sys.stdout, "encoding", None) or "utf-8"
    try:
        text.encode(enc)
        return text
    except (UnicodeEncodeError, LookupError):
        return (text.replace("█", "#").replace("░", "-").replace("●", "*")
                    .replace("∇", "d").replace("—", "-"))


class LiveDashboard:
    """Background-thread terminal dashboard.

    A provider callable returns a status dict (same shape as
    ``Trainer.status_dict``); the view refreshes every ``interval`` seconds
    regardless of what the training loop is doing.  Falls back to plain-text
    output when ANSI is unavailable or rendering fails.
    """

    def __init__(self, interval: float = 1.0):
        self.interval = interval
        self._lock = threading.Lock()
        self._stage = "starting"
        self._history: list[tuple[float, str]] = []
        self._provider = None
        self._snapshot = None
        self._meta: dict = {}
        self._stop = threading.Event()
        self._thread = None
        self._started = False
        self._ansi = False
        self._tty = False
        self._last_plain_stage = None

    # ----- configuration (main thread) -----

    def set_stage(self, msg: str) -> None:
        with self._lock:
            now = time.time()
            if self._history and self._history[-1][1] == msg:
                return
            self._history.append((now, msg))
            del self._history[:-8]
            self._stage = msg

    def set_provider(self, fn) -> None:
        self._provider = fn

    def set_meta(self, **kw) -> None:
        with self._lock:
            self._meta.update(kw)

    # ----- lifecycle -----

    def start(self) -> None:
        if self._started:
            return
        self._started = True
        self._tty = bool(sys.stdout.isatty())
        self._ansi = ansi_supported()
        self._thread = threading.Thread(target=self._loop, name="nthmc-dashboard", daemon=True)
        self._thread.start()
        self._tick()  # paint immediately, do not wait a full interval

    def stop(self) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=2.0)
            self._thread = None
        self._started = False

    # ----- internals -----

    def _snapshot_status(self):
        fn = self._provider
        if fn is None:
            return None
        try:
            st = fn()
        except Exception:
            return self._snapshot
        if isinstance(st, dict):
            self._snapshot = st
        return self._snapshot

    def _loop(self) -> None:
        while not self._stop.wait(self.interval):
            self._tick()

    def _current(self):
        with self._lock:
            stage = self._stage
            history = list(self._history)
            meta = dict(self._meta)
        return stage, history, meta

    def _render_init(self, st) -> str:
        stage, history, meta = self._current()
        lines = []
        add = lines.append
        add(f"{C['bg']}{C['bold']}{C['white']} NTHMC {C['reset']}{C['bg']}{C['dim']} "
            f"{meta.get('architecture', '?')} | {meta.get('device', 'auto')} | initializing{C['reset']}")
        add(f"{C['bg']}{C['yellow']}●{C['reset']}{C['bg']} INITIALIZING  "
            f"{_kv('elapsed', _fmt(st.get('elapsed_s') if st else None, '{:.0f}s'))}"
            f"{_kv('stage', stage)}{C['reset']}")
        if st and st.get("stage_detail"):
            add(f"{C['bg']}{C['gray']}  {st['stage_detail']}{C['reset']}")
        for ts, msg in history[-5:]:
            add(f"{C['bg']}{C['gray']}  {time.strftime('%H:%M:%S', time.localtime(ts))}  {msg}{C['reset']}")
        add(f"{C['bg']}{C['dim']}P pause  S save  Q save+quit  Ctrl+C graceful{C['reset']}")
        return "\n".join(lines)

    def _tick(self) -> None:
        try:
            st = self._snapshot_status()
            if not self._tty:
                self._tick_non_tty(st)
                return
            stage, _, _ = self._current()
            state = (st or {}).get("state", "")
            initializing = state in ("", "initializing", "starting") or st is None
            if initializing and stage and stage != self._last_plain_stage:
                self._last_plain_stage = stage
            width = min(shutil.get_terminal_size((100, 30)).columns, 120)
            if initializing:
                text = self._render_init(st)
            else:
                detail = bool((st or {}).get("detail"))
                try:
                    text = render(st or {}, detail)
                except Exception:
                    text = self._render_init(st)
            text = _truncate_lines(_console_safe(text), width)
            if self._ansi:
                sys.stdout.write("\033[H\033[2J" + text + "\n")
            else:
                sys.stdout.write("\n" + strip_ansi(text) + "\n")
            sys.stdout.flush()
        except Exception:
            # ANSI/rendering failure: permanently drop to plain text.
            if self._ansi:
                self._ansi = False
                try:
                    sys.stdout.write("\n")
                    sys.stdout.flush()
                except Exception:
                    pass
            try:
                self._tick_plain_fallback()
            except Exception:
                pass

    def _tick_non_tty(self, st) -> None:
        stage, _, _ = self._current()
        if stage != self._last_plain_stage:
            self._last_plain_stage = stage
            try:
                print(f"nthmc: {stage}", flush=True)
            except Exception:
                pass

    def _tick_plain_fallback(self) -> None:
        st = self._snapshot
        stage, _, _ = self._current()
        state = (st or {}).get("state", "")
        if not state or state in ("initializing", "starting"):
            line = f"nthmc: {stage}"
        else:
            m = (st or {}).get("matches") or {}
            line = (f"nthmc: {state} steps={((st or {}).get('lifetime_steps') or 0):,} "
                    f"sps={((st or {}).get('steps_per_second') or 0):,.1f} "
                    f"matches={m.get('completed', 0)} "
                    f"W/L/D={m.get('wins', 0)}/{m.get('losses', 0)}/{m.get('draws', 0)}")
        if line != getattr(self, "_last_plain_line", None):
            self._last_plain_line = line
            try:
                print(line, flush=True)
            except Exception:
                pass


def draw(trainer, st: dict) -> None:
    detail = bool(trainer._status_extra.get("detail"))
    text = render(st, detail)
    if trainer._status_extra.get("show_help"):
        text += (f"\n{C['bg']}{C['yellow']}  P=pause/resume  R=resume  S=save now  Q=save+quit  "
                 f"M=toggle per-opponent stats  H=toggle this help  Ctrl+C=graceful shutdown{C['reset']}")
        trainer._status_extra["show_help"] = False
    w = min(shutil.get_terminal_size((100, 30)).columns, 120)
    out = []
    for line in text.split("\n"):
        # strip ANSI for width calc
        plain = __import__("re").sub(r"\033\[[0-9;]*m", "", line)
        if len(plain) > w:
            line = line[: len(line) - (len(plain) - w)]
        out.append(line)
    sys.stdout.write("\033[H\033[2J" + "\n".join(out) + "\n")
    sys.stdout.flush()
