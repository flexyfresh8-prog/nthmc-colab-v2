"""NthPvP command line tools."""
from __future__ import annotations
import argparse, json, time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from . import Simulator
from .training import TrainConfig, PPOTrainer, evaluate


def idle(args):
    sim = Simulator(args.arenas, args.workers)
    actions = [(0, 0, False, False, False, 0.0, 0.0)] * (args.arenas * 2)
    started = time.perf_counter()
    for _ in range(args.ticks): sim.step(actions)
    elapsed = time.perf_counter() - started
    print(json.dumps({"ticks": args.ticks, "arenas": args.arenas, "workers": args.workers, "arena_ticks_s": args.ticks * args.arenas / max(elapsed, 1e-9), "state_bytes": sim.benchmark(1)[2]}, indent=2))


def dashboard(args):
    metrics = Path(args.metrics)
    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            if self.path == "/metrics":
                body = metrics.read_bytes() if metrics.exists() else b"{}"
                self.send_response(200); self.send_header("Content-Type", "application/json"); self.end_headers(); self.wfile.write(body); return
            body = b"<!doctype html><meta charset=utf-8><title>NthPvP</title><pre id=x>loading</pre><script>setInterval(async()=>x.textContent=JSON.stringify(await (await fetch('/metrics')).json(),null,2),1000)</script>"
            self.send_response(200); self.send_header("Content-Type", "text/html"); self.end_headers(); self.wfile.write(body)
        def log_message(self, *_): pass
    print(f"dashboard listening on http://127.0.0.1:{args.port}")
    ThreadingHTTPServer(("127.0.0.1", args.port), Handler).serve_forever()


def main():
    parser = argparse.ArgumentParser(description="NthPvP CPU training and evaluation tools")
    sub = parser.add_subparsers(dest="command")
    p = sub.add_parser("train"); p.add_argument("--arenas", type=int, default=128); p.add_argument("--workers", type=int, default=4); p.add_argument("--updates", type=int, default=10); p.add_argument("--rollout-steps", type=int, default=128); p.add_argument("--opponent", default="reference_chaser"); p.add_argument("--out-dir", default="checkpoints"); p.add_argument("--seed", type=int, default=7)
    p = sub.add_parser("evaluate"); p.add_argument("checkpoint"); p.add_argument("--arenas", type=int, default=128); p.add_argument("--workers", type=int, default=4); p.add_argument("--matches", type=int, default=128); p.add_argument("--opponent", default="theo_map14_hard_base")
    p = sub.add_parser("benchmark"); p.add_argument("--arenas", type=int, default=100); p.add_argument("--workers", type=int, default=4); p.add_argument("--ticks", type=int, default=1000)
    p = sub.add_parser("dashboard"); p.add_argument("--metrics", default="checkpoints/metrics.json"); p.add_argument("--port", type=int, default=8765)
    args = parser.parse_args()
    if args.command == "train":
        cfg = TrainConfig(arenas=args.arenas, workers=args.workers, updates=args.updates, rollout_steps=args.rollout_steps, opponent=args.opponent, out_dir=args.out_dir, seed=args.seed)
        print(json.dumps(PPOTrainer(cfg).train(), indent=2))
    elif args.command == "evaluate": print(json.dumps(evaluate(args.checkpoint, args.arenas, args.workers, args.matches, args.opponent), indent=2))
    elif args.command == "benchmark": idle(args)
    elif args.command == "dashboard": dashboard(args)
    else: parser.print_help()

if __name__ == "__main__": main()
