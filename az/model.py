"""Policy/value network (C++ twin: net.cc), its weights file and the sample file.

    python az/model.py [path/to/net_test]     # self-check: C++ parity and learning
"""

import os
import struct
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

TYPES, RELATIONS, PLAYERS, GLOBAL, PLAYER = 6, 11, 6, 0, 1  # as in encoding.h


# index_select / index_copy, not x[i]: the backward of advanced indexing is many times slower on the GPU.
class GraphLayer(nn.Module):
    def __init__(self, d):
        super().__init__()
        self.norm = nn.RMSNorm(d, eps=1e-6)
        self.rel = nn.Parameter(torch.randn(RELATIONS, d, d) / d**0.5)  # [relation][in][out]
        self.inner, self.out = nn.Linear(2 * d, d), nn.Linear(d, d)

    def forward(self, h, to, source):
        """h: [B, T, d]; to/source: flat indices, (token, relation) and token."""
        x = self.norm(h).flatten(0, 1)
        total = x.new_zeros(len(x) * RELATIONS, x.shape[1]).index_add_(0, to, x.index_select(0, source))
        count = x.new_zeros(len(x) * RELATIONS).index_add_(0, to, x.new_ones(len(to)))
        mean = (total / count.clamp(min=1)[:, None]).view(len(x), RELATIONS, -1)
        agg = mean.flatten(1) @ self.rel.flatten(0, 1)  # sum over relations of mean @ A_r
        return h + self.out(F.relu(self.inner(torch.cat([x, agg], 1)))).view_as(h)


class AttnLayer(nn.Module):
    def __init__(self, d, heads):
        super().__init__()
        self.heads = heads
        self.norm1, self.norm2 = nn.RMSNorm(d, eps=1e-6), nn.RMSNorm(d, eps=1e-6)
        self.qkv, self.proj = nn.Linear(d, 3 * d), nn.Linear(d, d)
        self.bias = nn.Parameter(torch.zeros(heads, RELATIONS))
        self.up, self.down = nn.Linear(d, 2 * d), nn.Linear(2 * d, d)

    def forward(self, h, at, relation, padding):
        """at: flat [B, T, T] index (query=receiver, key=sender) of each pair."""
        B, T, d = h.shape
        q, k, v = self.qkv(self.norm1(h)).view(B, T, 3, self.heads, -1).permute(2, 0, 3, 1, 4)
        table = self.bias.t().index_select(0, relation)
        bias = table.new_zeros(B * T * T, self.heads).index_add_(0, at, table)
        mask = bias.view(B, T, T, self.heads).permute(0, 3, 1, 2) + padding
        o = F.scaled_dot_product_attention(q, k, v, attn_mask=mask.to(q.dtype))
        h = h + self.proj(o.transpose(1, 2).reshape(B, T, d))
        return h + self.down(F.relu(self.up(self.norm2(h))))


class Model(nn.Module):
    def __init__(self, token_widths, move_width, move_kinds, d=64, heads=4, n_graph=2, n_attn=2):
        super().__init__()
        assert d % 16 == 0 and d % (8 * heads) == 0, "net.cc needs d % 16 == 0 and d/heads % 8 == 0"
        self.config = dict(token_widths=list(map(int, token_widths)), move_width=int(move_width),
                           move_kinds=int(move_kinds), d=d, heads=heads, n_graph=n_graph, n_attn=n_attn)
        self.types = nn.ModuleList(nn.Linear(w, d) for w in self.config["token_widths"])
        self.graph = nn.ModuleList(GraphLayer(d) for _ in range(n_graph))
        self.attn = nn.ModuleList(AttnLayer(d, heads) for _ in range(n_attn))
        self.norm = nn.RMSNorm(d, eps=1e-6)
        self.value, self.vp = nn.Linear(d, 1), nn.Linear(d, 1)
        self.kind = nn.Embedding(move_kinds, d)
        self.feat = nn.Linear(move_width, d)
        self.tok, self.glob = nn.Linear(3 * d, d, bias=False), nn.Linear(d, d, bias=False)
        self.hid, self.score = nn.Linear(d, d), nn.Linear(d, 1)

    def forward(self, b):
        """A `collate` batch -> move logits [B, M] (-inf past the end), value logits and VP [B, PLAYERS] (-inf and unused past the last player)."""
        B, T = b["mask"].shape
        d = self.config["d"]
        h = self.feat.weight.new_zeros(B * T, d)
        for linear, (rows, at) in zip(self.types, b["tokens"]):
            h = h.index_copy(0, at, linear(rows.float()).to(h.dtype))
        h = h.view(B, T, d)
        batch, source, to, relation = b["pairs"].unbind(1)
        source, to = batch * T + source, batch * T + to
        for layer in self.graph:
            h = layer(h, to * RELATIONS + relation, source)
        padding = torch.zeros_like(b["mask"], dtype=h.dtype).masked_fill(~b["mask"], float("-inf"))[:, None, None]
        for layer in self.attn:
            h = layer(h, to * T + b["pairs"][:, 1], relation, padding)
        h = self.norm(h)

        row = torch.arange(B, device=h.device)[:, None] * (T + 1)  # +1: slot T is an absent token
        used = torch.cat([h, h.new_zeros(B, 1, d)], 1).flatten(0, 1)
        players = used.index_select(0, (row + b["player_at"]).flatten()).view(B, PLAYERS, d)
        value = self.value(players)[..., 0].masked_fill(~b["player_mask"], float("-inf"))
        moves = b["moves"]
        index = torch.where(moves[..., 1:] < T, moves[..., 1:], T)
        x = used.index_select(0, (row[..., None] + index).flatten()).view(B, -1, 3 * d)
        x = self.kind(moves[..., 0]) + self.feat(b["move_feat"].float()) + self.tok(x) + self.glob(h[:, 0])[:, None]
        score = self.score(F.relu(self.hid(F.relu(x))))[..., 0]
        return score.masked_fill(~b["move_mask"], float("-inf")), value, self.vp(players)[..., 0]


def export(model, path):
    """Weights file for net.cc: int32 header, then float32 tensors in Net::Load order."""
    c = model.config
    head = [0x4E4C4345, 1, c["d"], c["heads"], c["n_graph"], c["n_attn"], PLAYERS,
            *c["token_widths"], c["move_width"], c["move_kinds"], RELATIONS]

    def linear(m):
        return [m.weight.t()] if m.bias is None else [m.weight.t(), m.bias]

    tensors = [t for m in model.types for t in linear(m)]
    for g in model.graph:
        tensors += [g.norm.weight, g.rel, *linear(g.inner), *linear(g.out)]
    for a in model.attn:
        tensors += [a.norm1.weight, *linear(a.qkv), *linear(a.proj), a.bias,
                    a.norm2.weight, *linear(a.up), *linear(a.down)]
    tensors += [model.norm.weight, *linear(model.value), model.kind.weight]
    for m in (model.feat, model.tok, model.glob, model.hid, model.score):
        tensors += linear(m)
    tmp = f"{path}.tmp"
    with open(tmp, "wb") as f:
        f.write(struct.pack(f"<{len(head)}i", *head))
        for t in tensors:
            f.write(t.detach().float().cpu().contiguous().numpy().astype("<f4").tobytes())
    os.replace(tmp, path)


# ---- Samples: a dict of flat numpy arrays, `count`/`npairs`/`nmoves` say who owns which rows. ----

PER_SAMPLE = ("count", "npairs", "nmoves", "value", "vp")
ROWS = ("pairs", *(f"tok{t}" for t in range(TYPES)), "moves", "feat", "policy")


def _lengths(s, name):
    if name.startswith("tok"):
        return s["count"][:, int(name[3:])]
    return s["npairs" if name == "pairs" else "nmoves"]


def _offsets(s):
    if "off" not in s:
        s["off"] = {k: np.concatenate([[0], np.cumsum(_lengths(s, k), dtype=np.int64)]) for k in ROWS}
    return s["off"]


def take(s, lo, hi):
    """Samples lo..hi as views."""
    off = _offsets(s)
    return {**{k: s[k][lo:hi] for k in PER_SAMPLE}, **{k: s[k][off[k][lo]:off[k][hi]] for k in ROWS},
            "layout": s["layout"]}


def append(window, new, limit):
    """`window` (None at first) plus `new`, oldest samples dropped beyond `limit`."""
    n = len(new["count"])
    new = take(new, max(0, n - limit), n)
    window = window or take(new, 0, 0)
    assert window["layout"] == new["layout"], "sample files with different widths"
    drop = max(0, len(window["count"]) + len(new["count"]) - limit)
    off = _offsets(window)
    # One array at a time: the window is gigabytes, never hold two of it.
    for k in PER_SAMPLE:
        window[k] = np.concatenate([window[k][drop:], new[k]])
    for k in ROWS:
        window[k] = np.concatenate([window[k][off[k][drop]:], new[k]])
    del window["off"]
    return window


def load_samples(path):
    """Read an ECLZ file. `layout` is (token widths, move width, move kinds)."""
    buf = Path(path).read_bytes()
    assert buf[:4] == b"ECLZ", f"{path}: not a sample file"
    version, n, *widths, move_width, kinds = struct.unpack_from(f"<{4 + TYPES}i", buf, 4)
    assert version == 1, f"{path}: version {version}"
    at = 4 + 4 * (4 + TYPES)

    def read(dtype, *shape):
        nonlocal at
        a = np.frombuffer(buf, dtype, int(np.prod(shape)), at).reshape(shape)
        at += a.nbytes
        return a

    s = {"layout": (tuple(widths), move_width, kinds)}
    s["count"] = read("u1", n, TYPES)
    s["npairs"], s["nmoves"] = read("<u2", n), read("<u2", n)
    for t in range(TYPES):
        s[f"tok{t}"] = read("<f2", s["count"][:, t].sum(dtype=np.int64), widths[t])
    moves = s["nmoves"].sum(dtype=np.int64)
    s["pairs"] = read("u1", s["npairs"].sum(dtype=np.int64), 3)
    s["moves"] = read("u1", moves, 4)
    s["feat"] = read("<f2", moves, move_width)
    s["policy"] = read("<f4", moves)
    s["value"], s["vp"] = read("<f4", n, PLAYERS), read("<f4", n, PLAYERS)
    assert at == len(buf), f"{path}: {len(buf) - at} trailing bytes"
    return s


def write_samples(path, s):
    widths, move_width, kinds = s["layout"]
    with open(path, "wb") as f:
        f.write(b"ECLZ" + struct.pack(f"<{4 + TYPES}i", 1, len(s["count"]), *widths, move_width, kinds))
        order = ["count", "npairs", "nmoves", *(f"tok{t}" for t in range(TYPES)),
                 "pairs", "moves", "feat", "policy", "value", "vp"]
        for k in order:
            f.write(s[k].tobytes())


def fake_samples(n, layout, rng):
    """Random encodings whose targets follow feature 0: of the move (policy), of the player (value)."""
    widths, move_width, kinds = layout
    count = np.stack([np.ones(n), rng.integers(2, PLAYERS + 1, n), rng.integers(3, 30, n), rng.integers(0, 15, n),
                      rng.integers(1, 9, n), rng.integers(0, 9, n)], 1).astype("u1")
    tokens = count.sum(1, dtype=np.int64)
    s = {"layout": layout, "count": count, "npairs": rng.integers(0, 120, n).astype("<u2"),
         "nmoves": rng.integers(1, 40, n).astype("<u2")}
    for t in range(TYPES):
        s[f"tok{t}"] = rng.normal(size=(count[:, t].sum(), widths[t])).astype("<f2")
    of_pair, of_move = np.repeat(tokens, s["npairs"]), np.repeat(tokens, s["nmoves"])
    M = len(of_move)
    s["pairs"] = np.stack([rng.integers(0, of_pair), rng.integers(0, of_pair),
                           rng.integers(0, RELATIONS, len(of_pair))], 1).astype("u1")
    used = np.where(rng.random((M, 3)) < 0.7, rng.integers(0, of_move[:, None], (M, 3)), 255)
    s["moves"] = np.concatenate([rng.integers(0, kinds, (M, 1)), used], 1).astype("u1")
    s["feat"] = rng.normal(size=(M, move_width)).astype("<f2")
    owner = np.repeat(np.arange(n), s["nmoves"])
    weight = np.exp(3 * s["feat"][:, 0].astype("f4"))
    s["policy"] = (weight / np.bincount(owner, weight)[owner]).astype("<f4")
    sits = np.arange(PLAYERS) < count[:, PLAYER, None]
    win = np.zeros((n, PLAYERS), "f4")
    win[sits] = np.exp(2 * s["tok1"][:, 0].astype("f4"))
    s["value"] = (win / win.sum(1, keepdims=True)).astype("<f4")
    s["vp"] = rng.random((n, PLAYERS)).astype("<f4")
    return s


def _ragged(start, length):
    """Indices of the rows start[i]..start[i]+length[i], with each one's i and position in it."""
    owner = np.repeat(np.arange(len(length)), length)
    position = np.arange(len(owner)) - np.repeat(np.cumsum(length) - length, length)
    return start[owner] + position, owner, position


def collate(s, rows, device):
    """Samples `rows` as padded tensors: the model's input plus the targets."""
    off, B = _offsets(s), len(rows)
    count = s["count"][rows].astype(np.int64)
    before = np.cumsum(count, 1) - count  # first token of each type within its sample
    T = int(count.sum(1).max())

    def put(a, dtype=None):
        t = torch.from_numpy(a if dtype is None else a.astype(dtype))
        return t.to(device, non_blocking=True)

    tokens = []
    for t in range(TYPES):
        flat, owner, position = _ragged(off[f"tok{t}"][rows], count[:, t])
        tokens.append((put(s[f"tok{t}"][flat]), put(owner * T + before[owner, t] + position)))
    flat, owner, _ = _ragged(off["pairs"][rows], s["npairs"][rows].astype(np.int64))
    pairs = np.concatenate([owner[:, None], s["pairs"][flat]], 1)

    nmoves = s["nmoves"][rows].astype(np.int64)
    M = int(nmoves.max())
    flat, owner, position = _ragged(off["moves"][rows], nmoves)
    moves = np.zeros((B, M, 4), np.int64)
    moves[owner, position] = s["moves"][flat]
    feat = np.zeros((B, M, s["layout"][1]), s["feat"].dtype)
    feat[owner, position] = s["feat"][flat]
    policy = np.zeros((B, M), np.float32)
    policy[owner, position] = s["policy"][flat]

    player = np.arange(PLAYERS)
    return {"tokens": tokens, "pairs": put(pairs, np.int64),
            "mask": put(np.arange(T) < count.sum(1)[:, None]),
            "player_at": put(np.where(player < count[:, PLAYER, None], count[:, GLOBAL, None] + player, 0)),
            "player_mask": put(player < count[:, PLAYER, None]),
            "moves": put(moves), "move_feat": put(feat), "move_mask": put(np.arange(M) < nmoves[:, None]),
            "policy": put(policy), "value": put(s["value"][rows]), "vp": put(s["vp"][rows])}


def losses(model, b):
    """Policy and value cross-entropy, VP squared error."""
    policy, value, vp = model(b)
    logp = F.log_softmax(policy.float(), 1).masked_fill(~b["move_mask"], 0)
    logv = F.log_softmax(value.float(), 1).masked_fill(~b["player_mask"], 0)
    return (-(b["policy"] * logp).sum(1).mean(), -(b["value"] * logv).sum(1).mean(),
            ((vp.float() - b["vp"]) ** 2)[b["player_mask"]].mean())


def check(net_test):
    torch.set_num_threads(8)
    torch.manual_seed(0)
    rng = np.random.default_rng(0)
    tmp = Path(tempfile.mkdtemp(prefix="eclipse_net_check_"))
    out = subprocess.run([net_test, "--layout"], check=True, capture_output=True, text=True).stdout
    *widths, move_width, kinds = map(int, out.split())
    layout = (tuple(widths), move_width, kinds)
    cases = fake_samples(12, layout, rng)
    cases["npairs"] = cases["npairs"].copy()
    cases["pairs"] = cases["pairs"][cases["npairs"][0]:]  # one sample without any pair
    cases["npairs"][0] = 0
    worst = 0.0
    for d, n_graph, n_attn in [(d, g, a) for d in (64, 96) for g, a in ((1, 1), (2, 2), (0, 2), (2, 0))]:
        model = Model(*layout, d=d, heads=4, n_graph=n_graph, n_attn=n_attn)
        with torch.no_grad():
            for p in model.parameters():
                p += 0.05 * torch.randn_like(p)  # no zero biases or unit gains left
        export(model, tmp / "net.bin")
        write_samples(tmp / "cases.bin", cases)
        s = load_samples(tmp / "cases.bin")  # float16 features, as C++ reads them
        policy, value = [], []
        with torch.no_grad():
            for i in range(len(s["count"])):
                b = collate(s, np.array([i]), "cpu")
                p, v, _ = model(b)
                policy.append(p[0].softmax(0).numpy())
                value.append(v[0].softmax(0).numpy())
        write_samples(tmp / "cases.bin", {**s, "policy": np.concatenate(policy), "value": np.stack(value)})
        r = subprocess.run([net_test, tmp / "net.bin", tmp / "cases.bin"], capture_output=True, text=True)
        assert r.returncode == 0, (d, n_graph, n_attn, r.stdout, r.stderr)
        worst = max(worst, float(r.stdout))
    print(f"parity ok, max error {worst:.2g}")

    bad = bytearray((tmp / "net.bin").read_bytes())
    bad[28] += 1  # first token width
    (tmp / "bad.bin").write_bytes(bad)
    r = subprocess.run([net_test, tmp / "bad.bin", tmp / "cases.bin"], capture_output=True, text=True)
    assert r.returncode == 2 and "differ" in r.stderr, "Load accepted the wrong layout"

    device = "cuda" if torch.cuda.is_available() else "cpu"
    s = fake_samples(512, layout, rng)
    model = Model(*layout, d=32).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=3e-3)
    seen = []
    for _ in range(60):
        lp, lv, _ = losses(model, collate(s, rng.integers(0, 512, 128), device))
        opt.zero_grad(set_to_none=True)
        (lp + lv).backward()
        opt.step()
        seen.append((lp.item(), lv.item()))
    first, last = np.mean(seen[:5], 0), np.mean(seen[-5:], 0)
    assert (last < 0.85 * first).all(), (first, last)
    print("learning ok: policy/value loss", first.round(2), "->", last.round(2))


if __name__ == "__main__":
    check(sys.argv[1] if len(sys.argv) > 1 else str(Path(__file__).parent / "build" / "net_test"))
