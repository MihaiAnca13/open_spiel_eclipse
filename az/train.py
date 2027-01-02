"""AlphaZero loop. Generation 0 imitates the scripted player and learns results
from its games; after that self-play (C++, CPU) writes samples and the network trains on
a window of recent ones (GPU). Every --eval-every generations it plays the best network
so far: a clear win makes it the new best, which self-play uses; three failures in a row
stop the run.

    cmake --build az/build -j --target selfplay
    python az/train.py --run az/runs/NAME          # starts, or resumes the folder

Run folder: net.bin (the best network, for C++), new.bin (the one being trained), model.pt (trainer state),
samples/genNNNN.bin, log.jsonl (one line per generation).
"""

import argparse
import json
import math
import os
import shutil
import struct
import subprocess
import time
from pathlib import Path

import numpy as np
import torch

from model import Model, append, collate, export, load_samples, losses, take

ROOT = Path(__file__).resolve().parent
EVAL_SEED = 1_900_000_000  # the same deals every time, so evals compare


def selfplay(a, *args):
    # stderr passes through, so engine errors land in the run's log.
    out = subprocess.run([a.selfplay, *map(str, args), "--threads", str(a.threads)],
                         check=True, stdout=subprocess.PIPE, text=True)
    return json.loads(out.stdout.strip().splitlines()[-1])


def autocast(device):
    return torch.autocast(device, torch.bfloat16, enabled=device == "cuda")


def train(model, opt, window, a, steps, device, rng):
    model.train()
    for _ in range(steps):
        batch = collate(window, rng.integers(0, len(window["count"]), a.batch), device)
        with autocast(device):
            policy, value, vp = losses(model, batch)
        opt.zero_grad(set_to_none=True)
        (policy + value + a.vp_weight * vp).backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()


@torch.no_grad()
def validate(model, s, batch, device):
    model.eval()
    n, total = len(s["count"]), np.zeros(4)
    for lo in range(0, n, batch):
        b = collate(s, np.arange(lo, min(n, lo + batch)), device)
        with autocast(device):
            policy, value, _ = losses(model, b)
        entropy = -torch.xlogy(b["policy"], b["policy"]).sum(1).mean()
        constant = b["player_mask"].sum(1).float().log().mean()
        total += np.array([policy.item(), (policy - entropy).item(), value.item(), constant.item()]) * len(b["mask"])
    return dict(zip(("val_policy", "val_policy_kl", "val_value", "val_value_constant"), (total / n).round(4)))


def save(path, gen, model, opt, failed):
    torch.save({"gen": gen, "failed": failed, "config": model.config, "model": model.state_dict(),
                "opt": opt.state_dict()}, f"{path}.tmp")
    os.replace(f"{path}.tmp", path)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--generations", type=int, default=1000, help="how many to run now")
    ap.add_argument("--games", type=int, default=256, help="self-play games per generation")
    ap.add_argument("--players", type=int, nargs="+", default=[4], help="player counts to train on and to match at")
    ap.add_argument("--threads", type=int, default=os.cpu_count())
    ap.add_argument("--full", type=int, help="simulations of a recorded move (selfplay's default if unset)")
    ap.add_argument("--fast", type=int, help="simulations of the other moves")
    ap.add_argument("--window", type=int, default=1_200_000, help="samples kept for training")
    ap.add_argument("--batch", type=int, default=512)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--vp-weight", type=float, default=0.0, help="weight of the victory-point head")
    ap.add_argument("--d", type=int, default=64, help="network shape; a resumed run keeps its own")
    ap.add_argument("--heads", type=int, default=4)
    ap.add_argument("--graph-layers", type=int, default=1)
    ap.add_argument("--attn-layers", type=int, default=1)
    ap.add_argument("--eval-every", type=int, default=10, help="generations between matches (0: never; every network is then accepted)")
    ap.add_argument("--eval-games", type=int, default=50, help="deals per match, each played once per seat")
    ap.add_argument("--sims", type=int, default=400, help="simulations per move in matches")
    ap.add_argument("--ref", nargs="*", default=["script"], help="match opponents: net files, 'script' or 'none'")
    ap.add_argument("--teach-games", type=int, default=15000, help="scripted games for generation 0")
    ap.add_argument("--teach-epochs", type=int, default=1,
                    help="more than 1 memorises the results: --window must hold all teach games")
    ap.add_argument("--rollout-mix", type=float, default=0.0, help="share of leaf values from scripted playouts")
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--selfplay", default=str(ROOT / "build" / "selfplay"))
    a = ap.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    torch.manual_seed(a.seed)
    run = Path(a.run)
    (run / "samples").mkdir(parents=True, exist_ok=True)
    net, new, state = run / "net.bin", run / "new.bin", run / "model.pt"
    model = opt = window = None
    first = failed = 0  # failed: promotions missed in a row
    sizes = []  # (sample file, samples used) still in the window, oldest first

    def build(config):
        m = Model(**config).to(device)
        return m, torch.optim.AdamW(m.parameters(), lr=a.lr, weight_decay=1e-4)

    if state.exists():
        ck = torch.load(state, map_location=device)
        first, failed = ck["gen"], ck.get("failed", 0) % 3  # resuming after a stop allows three more
        model, opt = build(ck["config"])
        model.load_state_dict(ck["model"])
        opt.load_state_dict(ck["opt"])
        for group in opt.param_groups:  # --lr wins over the saved rate
            group["lr"] = a.lr
        recent, total = [], 0
        for f in reversed([run / "samples" / f"gen{g:04d}.bin" for g in range(first)]):
            if total >= a.window or not f.exists():
                break
            recent.insert(0, f)
            with open(f, "rb") as head:
                total += struct.unpack("<8xi", head.read(12))[0] * 19 // 20
        for f in recent:
            s = load_samples(f)
            kept = len(s["count"]) - len(s["count"]) // 20
            window = append(window, take(s, 0, kept), a.window)
            sizes.append((f, kept))

    rng = np.random.default_rng([a.seed, first])
    for gen in range(first, first + a.generations):
        t0 = time.time()
        path = run / "samples" / f"gen{gen:04d}.bin"
        stats = selfplay(a, "--games", a.games if model else a.teach_games, "--out", path,
                         "--players", ",".join(map(str, a.players)), "--seed", a.seed + gen * 1_000_000, "--rollout-mix", a.rollout_mix,
                         *(["--net", net] if model else ["--teach"]),
                         *(["--full", a.full] if a.full else []), *(["--fast", a.fast] if a.fast else []))
        t1 = time.time()
        s = load_samples(path)
        n = len(s["count"])
        assert n, f"{path}: no samples (did every game hit the move cap?)"
        # The last 5% of the file are whole games the net never trains on (bar one split game).
        fresh, held = take(s, 0, n - n // 20), take(s, n - n // 20, n)
        window = append(window, fresh, a.window)
        widths, move_width, kinds = s["layout"]
        if model is None:
            model, opt = build(dict(token_widths=widths, move_width=move_width, move_kinds=kinds, d=a.d,
                                    heads=a.heads, n_graph=a.graph_layers, n_attn=a.attn_layers))
        c = model.config
        assert (list(widths), move_width, kinds) == (c["token_widths"], c["move_width"], c["move_kinds"]), \
            "the sample layout changed: start a new run"
        steps = max(1, round(len(fresh["count"]) / a.batch * (a.teach_epochs if gen == 0 else 1)))
        train(model, opt, window, a, steps, device, rng)
        line = {"gen": gen + 1, "selfplay": stats, "samples": n, "window": len(window["count"]), "steps": steps}
        if n >= 20:
            line |= validate(model, held, a.batch, device)
        export(model, new)
        line |= {"t_selfplay": round(t1 - t0, 1), "t_train": round(time.time() - t1, 1)}

        if gen == 0 or not a.eval_every:
            shutil.copy(new, net)
        elif (gen + 1) % a.eval_every == 0:
            line["match"] = {str(ref): {n: selfplay(a, "--match", new, ref, "--games", a.eval_games, "--sims", a.sims,
                                                    "--players", n, "--seed", EVAL_SEED) for n in a.players}
                             for ref in [net, *a.ref]}
            best = line["match"][str(net)].items()
            # share * players is 1 at equal strength; the counts weigh the same
            lead, error = sum(m["share"] * n - 1 for n, m in best), math.hypot(*(m["se"] * n for n, m in best))
            line["promoted"] = lead > error
            failed = 0 if line["promoted"] else failed + 1
            if line["promoted"]:
                shutil.copy(new, net)
        save(state, gen + 1, model, opt, failed)
        sizes.append((path, len(fresh["count"])))
        while sum(size for _, size in sizes[1:]) >= a.window:  # out of the window for good
            sizes.pop(0)[0].unlink()
        with open(run / "log.jsonl", "a") as f:
            f.write(json.dumps(line) + "\n")
        print(json.dumps(line), flush=True)
        if failed >= 3:
            raise SystemExit("three failed promotions in a row: find out why before training on")


if __name__ == "__main__":
    main()
