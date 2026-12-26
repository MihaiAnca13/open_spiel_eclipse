"""Can the network's body answer a player's questions? Data from questions.cc.

    python az/questions.py check  PREFIX                     # equal encodings => equal answers
    python az/questions.py train  PREFIX 2 2 [--d 64] [--epochs 30] [--out DIR]
    python az/questions.py table  DIR
"""

import argparse
import hashlib
import json
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

import model as M

BOOL, CLASS, NUM, ODDS = range(4)
TOKEN, PAIR, MOVE = range(3)
# Not decided by what the viewer can see, so equal encodings may differ.
HIDDEN = ("37_", "47_", "50_")
BATCH = 256


def load(prefix):
    s = M.load_samples(prefix + ".eclz")
    meta = json.loads(Path(prefix + ".json").read_text())
    ans = np.fromfile(prefix + ".ans", [("s", "<u4"), ("q", "<u2"), ("a", "<u2"), ("b", "<u2"), ("p", "<u2"), ("v", "<f4")])
    ans = ans[np.argsort(ans["s"], kind="stable")]
    return s, meta, ans, np.fromfile(prefix + ".games", "<u4")


def check(prefix):
    s, meta, ans, _ = load(prefix)
    off, n = M._offsets(s), len(s["count"])
    at = np.searchsorted(ans["s"], np.arange(n + 1))
    state, full = defaultdict(list), defaultdict(list)
    for i in range(n):
        h = hashlib.blake2b(s["count"][i].tobytes(), digest_size=16)
        for k in [*(f"tok{t}" for t in range(M.TYPES)), "pairs"]:
            h.update(s[k][off[k][i]:off[k][i + 1]].tobytes())
        state[h.digest()].append(i)
        for k in ("moves", "feat"):
            h.update(s[k][off[k][i]:off[k][i + 1]].tobytes())
        full[h.digest()].append(i)
    bad, compared = defaultdict(int), 0
    for groups, attaches in ((state, (TOKEN, PAIR)), (full, (MOVE,))):
        for rows in groups.values():
            seen = {}
            for i in rows if len(rows) > 1 else ():
                for r in ans[at[i]:at[i + 1]]:
                    q = meta[r["q"]]
                    if q["attach"] not in attaches or q["name"].startswith(HIDDEN):
                        continue
                    key = (int(r["q"]), int(r["a"]), int(r["b"]))
                    if key in seen:
                        compared += 1
                        bad[q["name"]] += seen[key] != float(r["v"])
                    seen.setdefault(key, float(r["v"]))
    dup = lambda g: sum(len(r) for r in g.values() if len(r) > 1)
    print(f"samples {n}; in a duplicate group: state {dup(state)}, state+moves {dup(full)}; "
          f"answers compared {compared}; violations {sum(bad.values())}")
    for name, k in sorted(bad.items()):
        if k:
            print(f"  {name}: {k}")


def batches(s, meta, ans, rows):
    """Pre-collated CPU batches, each with flat answer indices per attach type."""
    at = np.searchsorted(ans["s"], np.arange(len(s["count"]) + 1))
    attach = np.array([q["attach"] for q in meta])
    out = []
    for lo in range(0, len(rows), BATCH):
        part = rows[lo:lo + BATCH]
        b = M.collate(s, part, "cpu")
        del b["policy"], b["value"], b["vp"]
        T, moves = b["mask"].shape[1], b["moves"].shape[1]
        mine = np.concatenate([ans[at[i]:at[i + 1]] for i in part])
        row = np.repeat(np.arange(len(part)), at[part + 1] - at[part])
        kinds = []
        for kind in (TOKEN, PAIR, MOVE):
            pick = attach[mine["q"]] == kind
            a, r = mine[pick], row[pick]
            order = np.argsort(a["q"], kind="stable")
            a, r = a[order], r[order]
            width = moves if kind == MOVE else T
            assert not len(a) or a["a"].max() < width
            spans = [(int(q), int(i), int(i + c)) for q, i, c in zip(*np.unique(a["q"], return_index=True, return_counts=True))]
            kinds.append((torch.from_numpy(r * width + a["a"]), torch.from_numpy(r * T + a["b"]),
                          torch.from_numpy(a["v"].copy()), spans))
        out.append((b, kinds))
    return out


def body(net, b):
    """Model.forward up to the token outputs and the move embeddings."""
    B, T = b["mask"].shape
    d = net.config["d"]
    h = net.feat.weight.new_zeros(B * T, d)
    for linear, (rows, at) in zip(net.types, b["tokens"]):
        h = h.index_copy(0, at, linear(rows.float()).to(h.dtype))
    h = h.view(B, T, d)
    batch, source, to, relation = b["pairs"].unbind(1)
    source, to = batch * T + source, batch * T + to
    for layer in net.graph:
        h = layer(h, to * M.RELATIONS + relation, source)
    padding = torch.zeros_like(b["mask"], dtype=h.dtype).masked_fill(~b["mask"], float("-inf"))[:, None, None]
    for layer in net.attn:
        h = layer(h, to * T + b["pairs"][:, 1], relation, padding)
    h = net.norm(h)
    used = torch.cat([h, h.new_zeros(B, 1, d)], 1).flatten(0, 1)
    row = torch.arange(B, device=h.device)[:, None] * (T + 1)
    moves = b["moves"]
    index = torch.where(moves[..., 1:] < T, moves[..., 1:], T)
    x = used.index_select(0, (row[..., None] + index).flatten()).view(B, -1, 3 * d)
    x = net.kind(moves[..., 0]) + net.feat(b["move_feat"].float()) + net.tok(x) + net.glob(h[:, 0])[:, None]
    return h.flatten(0, 1), F.relu(net.hid(F.relu(x))).flatten(0, 1)


class Probe(nn.Module):
    def __init__(self, layout, d, n_graph, n_attn, meta, classes):
        super().__init__()
        self.net = M.Model(*layout, d=d, heads=4, n_graph=n_graph, n_attn=n_attn)
        self.col, width = {}, [0, 0, 0]
        for q, m in enumerate(meta):
            k = m["attach"]
            self.col[q] = (width[k], width[k] + classes[q])
            width[k] = self.col[q][1]
        self.heads = nn.ModuleList(
            nn.Sequential(nn.Linear(i, 256), nn.ReLU(), nn.Linear(256, max(w, 1))) for i, w in zip((d, 3 * d, d), width))

    def forward(self, b, kinds):
        """Yields (question, outputs [n, classes], targets [n])."""
        tokens, moves = body(self.net, b)
        for kind, (a, other, v, spans) in enumerate(kinds):
            if not spans:
                continue
            x = (moves if kind == MOVE else tokens).index_select(0, a)
            if kind == PAIR:
                y = tokens.index_select(0, other)
                x = torch.cat([x, y, x * y], 1)
            out = self.heads[kind](x).float()
            for q, i, j in spans:
                lo, hi = self.col[q]
                yield q, out[i:j, lo:hi], v[i:j]


def to(x, device):
    if torch.is_tensor(x):
        return x.to(device, non_blocking=True)
    if isinstance(x, dict):
        return {k: to(v, device) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return type(x)(to(v, device) for v in x)
    return x


def train(a):
    torch.manual_seed(0)
    torch.set_num_threads(3)
    device = "cuda"
    s, meta, ans, games = load(a.prefix)
    held = games % 10 == 0
    train_rows, test_rows = np.flatnonzero(~held), np.flatnonzero(held)
    np.random.default_rng(0).shuffle(train_rows)
    in_train = ~held[ans["s"]]
    stats, classes = {}, {}
    for q, m in enumerate(meta):
        v = ans["v"][in_train & (ans["q"] == q)]
        if not len(v):
            v = np.zeros(1, "f4")
        classes[q] = int(ans["v"][ans["q"] == q].max()) + 1 if m["type"] == CLASS else 1
        stats[q] = dict(mean=float(v.mean()), std=float(max(v.std(), 1.0)), median=float(np.median(v)),
                        top=int(np.bincount(v.astype(int)).argmax()) if m["type"] in (BOOL, CLASS) else 0)
    start = time.time()
    data = batches(s, meta, ans, train_rows)
    test = batches(s, meta, ans, test_rows)
    layout = s["layout"]
    del s
    probe = Probe(layout, a.d, a.graph, a.attn, meta, classes).to(device)
    opt = torch.optim.AdamW(probe.parameters(), lr=a.lr, weight_decay=0.01, fused=True)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, a.lr, total_steps=a.epochs * len(data), pct_start=0.05)
    print(f"loaded in {time.time() - start:.0f}s", flush=True)
    start, rng, epoch = time.time(), np.random.default_rng(1), 0
    for epoch in range(a.epochs):
        total = torch.zeros((), device=device)
        for i in rng.permutation(len(data)):
            b, kinds = to(data[i], device)
            with torch.autocast(device, torch.bfloat16):
                losses = []
                for q, out, v in probe(b, kinds):
                    kind = meta[q]["type"]
                    if kind == CLASS:
                        losses.append(F.cross_entropy(out, v.long()))
                    elif kind == NUM:
                        st = stats[q]
                        losses.append(F.smooth_l1_loss(out[:, 0], (v - st["mean"]) / st["std"], beta=0.5 / st["std"]))
                    else:
                        losses.append(F.binary_cross_entropy_with_logits(out[:, 0], v))
                loss = torch.stack(losses).sum()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(probe.parameters(), 5.0)
            opt.step()
            sched.step()
            total += loss.detach()
        if epoch % 5 == 0:
            print(f"epoch {epoch} loss {total.item() / len(data):.2f} t {time.time() - start:.0f}s", flush=True)
        if a.seconds and time.time() - start > a.seconds:
            raise SystemExit("out of time: lower --epochs so the schedule completes")
    seconds = time.time() - start

    pred, true = defaultdict(list), defaultdict(list)
    probe.eval()
    with torch.no_grad():
        for batch in test:
            b, kinds = to(batch, device)
            for q, out, v in probe(b, kinds):
                kind = meta[q]["type"]
                p = (out.argmax(1) if kind == CLASS else out[:, 0] * stats[q]["std"] + stats[q]["mean"] if kind == NUM
                     else out[:, 0].sigmoid())
                pred[q].append(p.float().cpu().numpy())
                true[q].append(v.cpu().numpy())
    result = {}
    for q, m in enumerate(meta):
        if q not in pred:
            continue
        p, v, st, kind = np.concatenate(pred[q]), np.concatenate(true[q]), stats[q], m["type"]
        r = dict(type=kind, n=len(v))
        if kind in (BOOL, CLASS):
            hit = (p > 0.5) == (v > 0.5) if kind == BOOL else p == v
            r.update(acc=float(hit.mean()), base=float((v == st["top"]).mean()),
                     bal=float(np.mean([hit[v == c].mean() for c in np.unique(v)])),
                     rare=int(len(v) - np.bincount(v.astype(int)).max()))
        elif kind == NUM:
            r.update(acc=float((np.abs(p - v) < 0.5).mean()), base=float((np.abs(st["median"] - v) < 0.5).mean()),
                     mae=float(np.abs(p - v).mean()))
        else:
            bins = np.minimum((p * 10).astype(int), 9)
            r.update(brier=float(((p - v) ** 2).mean()), base=float(((st["mean"] - v) ** 2).mean()),
                     ece=float(sum(abs(p[bins == i].sum() - v[bins == i].sum()) for i in range(10)) / len(v)))
        result[m["name"]] = r
    Path(a.out).mkdir(parents=True, exist_ok=True)
    name = f"g{a.graph}a{a.attn}_d{a.d}"
    Path(a.out, name + ".json").write_text(json.dumps(dict(seconds=seconds, epochs=a.epochs, questions=result), indent=1))
    print(name, f"{seconds:.0f}s", summary(result))


def summary(result):
    exact = [r for r in result.values() if r["type"] != ODDS]
    mean = lambda k, kinds: float(np.mean([r[k] for r in exact if r["type"] in kinds]))
    return (f"facts mean acc {mean('acc', (BOOL, CLASS, NUM)):.4f}  yes/no+class {mean('acc', (BOOL, CLASS)):.4f} "
            f"(balanced {mean('bal', (BOOL, CLASS)):.4f})  numbers within half {mean('acc', (NUM,)):.4f}  "
            f">=99%: {sum(r['acc'] >= .99 for r in exact)}/{len(exact)}")


def table(a):
    runs = {p.stem: json.loads(p.read_text())["questions"] for p in sorted(Path(a.prefix).glob("g*.json"))}
    for name, r in runs.items():
        print(name, summary(r))
    names = list(runs)
    print(f"{'question':28s} {'n':>6s} {'base':>6s} " + " ".join(f"{n:>9s}" for n in names) + "   bal/mae/ece of " + a.best)
    for q in sorted(runs[a.best]):
        r = runs[a.best][q]
        value = "brier" if r["type"] == ODDS else "acc"
        extra = r["ece"] if r["type"] == ODDS else r["mae"] if r["type"] == NUM else r["bal"]
        print(f"{q:28s} {r['n']:6d} {r['base']:6.3f} " + " ".join(f"{runs[n][q][value]:9.3f}" for n in names)
              + f" {extra:8.3f}" + (f"  rare={r['rare']}" if r.get("rare", 99) < 50 else ""))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["check", "train", "table"])
    ap.add_argument("prefix")
    ap.add_argument("graph", type=int, nargs="?")
    ap.add_argument("attn", type=int, nargs="?")
    ap.add_argument("--d", type=int, default=64)
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--lr", type=float, default=4e-3)
    ap.add_argument("--seconds", type=float, default=0)
    ap.add_argument("--out", default="questions_out")
    ap.add_argument("--best", default="g2a2_d64")
    a = ap.parse_args()
    {"check": lambda: check(a.prefix), "train": lambda: train(a), "table": lambda: table(a)}[a.mode]()
