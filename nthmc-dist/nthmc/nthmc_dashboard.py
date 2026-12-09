"""NTHMC live terminal dashboard. UI only; no training or checkpoint mutations."""
import math
import sys
import time
import threading
from collections import deque
from rich.console import Console, Group
from rich.live import Live
from rich.panel import Panel
from rich.table import Table
from rich.text import Text

RED = "#ef5350"
GREEN = "#64e6a3"
MUTED = "#8b95a5"

def number(v):
    if v is None:
        return "N/A"
    try:
        return f"{float(v):,.0f}" if math.isfinite(float(v)) else "N/A"
    except (TypeError, ValueError):
        return str(v)

def clock(v):
    if v is None:
        return "N/A"
    try:
        s = max(0, int(v))
        return f"{s//3600:02d}:{s//60%60:02d}:{s%60:02d}"
    except (ValueError, TypeError, OverflowError):
        return "N/A"

def percent(v):
    try:
        return f"{float(v):.1f}%" if math.isfinite(float(v)) else "N/A"
    except (ValueError, TypeError):
        return "N/A"

def bar(value, width=30, color=RED):
    try:
        n = round(max(0, min(100, float(value))) * width / 100)
    except (TypeError, ValueError, OverflowError):
        n = 0
    return Text("━"*n, style=color) + Text("━"*(width-n), style="#343942")

def spark(values):
    values = list(values)
    if not values:
        return Text("No samples", style=MUTED)
    lo, hi = min(values), max(values)
    return Text("".join("▁▂▃▄▅▆▇█"[min(7, int(7*(v-lo)/max(hi-lo,1e-9)))] for v in values), style=RED)

def rows(items):
    t = Table.grid(expand=True, padding=(0,1))
    t.add_column(style=MUTED, ratio=1)
    t.add_column(justify="right", style="white")
    for k,v in items:
        t.add_row(Text(str(k)), v if isinstance(v,Text) else Text(str(v)))
    return t

class Dashboard:
    """Use as a context manager. Call publish(**metrics) from trainer callbacks."""
    def __init__(self, interval=1.0, console=None):
        self.console = console or Console()
        self.interval = max(0.25,float(interval))
        self.lock = threading.Lock()
        self.stop_event = threading.Event()
        self.data = {"stage":"Initializing"}
        self.history = deque(maxlen=48)
        self.started = time.monotonic()
        self.thread = None

    def publish(self, **metrics):
        with self.lock:
            self.data.update(metrics)

    def snapshot(self):
        with self.lock:
            return dict(self.data)

    def render(self, d):
        elapsed = d.get("elapsed_s",time.monotonic()-self.started)
        target = d.get("target_steps")
        steps = d.get("session_steps")
        duration = d.get("duration_s")
        progress = d.get("progress_pct")
        if progress is None:
            if target and steps is not None:
                progress = 100*steps/target
            elif duration:
                progress = 100*elapsed/duration
        if progress is not None:
            progress = max(0,min(100,progress))
        wins, losses, draws = (d.get(k) for k in ("wins","losses","draws"))
        complete = d.get("completed_matches")
        if all(isinstance(v,int) and v>=0 for v in (wins,losses,draws)):
            total = wins+losses+draws
            if complete is None:
                complete = total
            rate = 100*wins/total if total else None
            integrity = "OK" if complete == total else "COUNTER MISMATCH"
        else:
            rate,integrity = None,"N/A"
        speed = d.get("steps_per_second")
        if isinstance(speed,(int,float)) and math.isfinite(speed):
            self.history.append(speed)
        eta = d.get("eta_s")
        if eta is None:
            if target and steps is not None and speed and speed>0:
                eta = max(0,target-steps)/speed
            elif duration:
                eta = max(0,duration-elapsed)
        header = Text("N T H M C   /   NEURAL COMBAT ENGINE", style=f"bold {RED}")
        state = Text(f"{d.get('stage','Initializing')} | {d.get('model','N/A')} | {d.get('opponent','N/A')} | {d.get('backend','N/A')}",style=MUTED)
        progress_panel = Panel(Group(rows([("Progress",percent(progress)),("Elapsed",clock(elapsed)),("Remaining",clock(eta))]),bar(progress,min(45,max(8,self.console.width-12)))),title="SESSION",border_style=RED)
        throughput = Panel(Group(Text(number(speed)+" steps/s",style="bold white"),spark(self.history),rows([("Session steps",number(steps)),("Lifetime steps",number(d.get("lifetime_steps"))),("Average steps/s",number(d.get("average_steps_per_second")))])),title="THROUGHPUT",border_style="#404752")
        combat = Panel(rows([("Active matches",number(d.get("active_matches"))),("Completed matches",number(complete)),("Victories",Text(number(wins),style=GREEN)),("Defeats",Text(number(losses),style=RED)),("Draws",number(draws)),("Win rate",percent(rate)),("Recent win rate",percent(d.get("recent_win_rate_pct"))),("Matches/s",number(d.get("matches_per_second"))),("Avg survival",clock(d.get("avg_match_seconds"))),("Dmg dealt/match",number(d.get("avg_damage_dealt"))),("Dmg taken/match",number(d.get("avg_damage_taken"))),("Hit accuracy",percent(d.get("hit_accuracy"))),("Attacks/match",number(d.get("attacks_per_match"))),("Hits/match",number(d.get("hits_per_match"))),("Counter integrity",integrity)]),title="COMBAT",border_style="#404752")
        learning = Panel(rows([(label,str(d.get(key,"N/A"))) for label,key in [("Policy loss","policy_loss"),("Critic loss","critic_loss"),("Entropy","entropy"),("Gradient norm","gradient_norm"),("PPO updates","ppo_updates")]]),title="LEARNING",border_style="#404752")
        system = Panel(rows([(label,percent(d.get(key))) for label,key in [("CPU","cpu_pct"),("Iris Xe","gpu_pct"),("RAM","ram_pct")]]),title="SYSTEM",border_style="#404752")
        checkpoint = Panel(rows([("Last successful save",str(d.get("last_checkpoint","N/A"))),("Next autosave",clock(d.get("next_save_s"))),("Retained versions",number(d.get("checkpoint_retained") if d.get("checkpoint_retained") is not None else d.get("checkpoint_count"))+" / "+number(d.get("checkpoint_keep") or 5)),("Recoverable steps",number(d.get("recoverable_steps")))]),title="CHECKPOINT",border_style=GREEN)
        def pair(a,b):
            if self.console.width<90:
                return Group(a,b)
            t=Table.grid(expand=True)
            t.add_column(ratio=1);t.add_column(ratio=1)
            t.add_row(a,b)
            return t
        return Group(header,state,progress_panel,pair(throughput,combat),pair(learning,system),checkpoint,Text("Ctrl+C: trainer-controlled shutdown",style=MUTED))

    def _plain(self):
        while not self.stop_event.is_set():
            d=self.snapshot()
            print("NTHMC |",d.get("stage"),"| steps/s",number(d.get("steps_per_second")),"| steps",number(d.get("session_steps")),"| W/L/D",*(number(d.get(k)) for k in ("wins","losses","draws")),"| checkpoint",d.get("last_checkpoint","N/A"),flush=True)
            self.stop_event.wait(self.interval)

    def _run(self):
        if not self.console.is_terminal:
            self._plain()
            return
        try:
            with Live(self.render(self.snapshot()),console=self.console,auto_refresh=False,transient=False,redirect_stdout=False,redirect_stderr=False) as live:
                while not self.stop_event.is_set():
                    live.update(self.render(self.snapshot()),refresh=True)
                    self.stop_event.wait(self.interval)
                live.update(self.render(self.snapshot()),refresh=True)
        except Exception as exc:
            print("Dashboard fallback:",exc,file=sys.stderr,flush=True)
            self._plain()

    def __enter__(self):
        self.console.print(Text("NTHMC / Initializing trainer...",style=f"bold {RED}"))
        self.thread=threading.Thread(target=self._run,name="nthmc-dashboard",daemon=True)
        self.thread.start()
        return self

    def __exit__(self,*exc):
        self.stop_event.set()
        if self.thread:
            self.thread.join(timeout=3)
        return False
