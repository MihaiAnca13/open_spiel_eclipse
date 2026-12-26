// CPU inference for the network in model.py; the maths must stay identical there.
// Every matrix is row-major [in][out], so y = x @ W + b.
#include <immintrin.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <vector>

#include "az/encoding.h"

namespace eclipse_az {
namespace {

constexpr int kMagic = 0x4e4c4345;  // "ECLN"
constexpr int kVersion = 1;

// R rows x 8V columns of y = x @ w + init (init == nullptr: zeros).
template <int R, int V>
inline void Kernel(const float* x, int xs, const float* w, int ws, float* y, int ys,
                   int in, const float* init, int is) {
  __m256 a[R][V];
#pragma GCC unroll 6
  for (int r = 0; r < R; ++r)
#pragma GCC unroll 2
    for (int v = 0; v < V; ++v)
      a[r][v] = init ? _mm256_loadu_ps(init + r * is + 8 * v) : _mm256_setzero_ps();
  for (int i = 0; i < in; ++i) {
    __m256 wv[V];
#pragma GCC unroll 2
    for (int v = 0; v < V; ++v) wv[v] = _mm256_loadu_ps(w + i * ws + 8 * v);
#pragma GCC unroll 6
    for (int r = 0; r < R; ++r) {
      const __m256 b = _mm256_broadcast_ss(x + r * xs + i);
#pragma GCC unroll 2
      for (int v = 0; v < V; ++v) a[r][v] = _mm256_fmadd_ps(b, wv[v], a[r][v]);
    }
  }
#pragma GCC unroll 6
  for (int r = 0; r < R; ++r)
#pragma GCC unroll 2
    for (int v = 0; v < V; ++v) _mm256_storeu_ps(y + r * ys + 8 * v, a[r][v]);
}

template <int V>
void Column(const float* x, int xs, const float* w, int ws, float* y, int ys,
            int n, int in, const float* init, int is) {
  int r = 0;
  auto run = [&](auto rows) {
    Kernel<decltype(rows)::value, V>(x + r * xs, xs, w, ws, y + r * ys, ys, in,
                                     init ? init + r * is : nullptr, is);
    r += decltype(rows)::value;
  };
  while (n - r >= 6) run(std::integral_constant<int, 6>());
  switch (n - r) {
    case 5: run(std::integral_constant<int, 5>()); break;
    case 4: run(std::integral_constant<int, 4>()); break;
    case 3: run(std::integral_constant<int, 3>()); break;
    case 2: run(std::integral_constant<int, 2>()); break;
    case 1: run(std::integral_constant<int, 1>()); break;
  }
}

// n rows, `out` a multiple of 8; strides xs, ws, ys, is.
void MatMul(const float* x, int xs, const float* w, int ws, float* y, int ys,
            int n, int in, int out, const float* init, int is) {
  int o = 0;
  for (; out - o >= 16; o += 16)
    Column<2>(x, xs, w + o, ws, y + o, ys, n, in, init ? init + o : nullptr, is);
  if (o < out) Column<1>(x, xs, w + o, ws, y + o, ys, n, in, init ? init + o : nullptr, is);
}

struct Linear {
  const float *w, *b;
  int in, out;
  // Contiguous rows: y = x @ w + b, or y += x @ w + b.
  void Set(const float* x, int n, float* y) const { MatMul(x, in, w, out, y, out, n, in, out, b, 0); }
  void Add(const float* x, int n, float* y) const {
    MatMul(x, in, w, out, y, out, n, in, out, y, out);
    if (b)
      for (int r = 0; r < n; ++r)
        for (int o = 0; o < out; o += 8)
          _mm256_storeu_ps(y + r * out + o, _mm256_add_ps(_mm256_loadu_ps(y + r * out + o), _mm256_loadu_ps(b + o)));
  }
};

float Sum(__m256 v) {
  __m128 s = _mm_add_ps(_mm256_castps256_ps128(v), _mm256_extractf128_ps(v, 1));
  s = _mm_add_ps(s, _mm_movehl_ps(s, s));
  return _mm_cvtss_f32(_mm_add_ss(s, _mm_movehdup_ps(s)));
}

float Dot(const float* a, const float* b, int n) {  // n a multiple of 8
  __m256 s = _mm256_setzero_ps();
  for (int i = 0; i < n; i += 8) s = _mm256_fmadd_ps(_mm256_loadu_ps(a + i), _mm256_loadu_ps(b + i), s);
  return Sum(s);
}

void RmsNorm(const float* x, const float* gain, int n, int d, float* y) {
  for (int r = 0; r < n; ++r, x += d, y += d) {
    const __m256 s = _mm256_set1_ps(1.0f / std::sqrt(Dot(x, x, d) / d + 1e-6f));
    for (int i = 0; i < d; i += 8)
      _mm256_storeu_ps(y + i, _mm256_mul_ps(_mm256_mul_ps(_mm256_loadu_ps(x + i), s), _mm256_loadu_ps(gain + i)));
  }
}

void Relu(float* x, int n) {  // n a multiple of 8
  for (int i = 0; i < n; i += 8)
    _mm256_storeu_ps(x + i, _mm256_max_ps(_mm256_loadu_ps(x + i), _mm256_setzero_ps()));
}

__m256 Exp(__m256 x) {
  x = _mm256_max_ps(x, _mm256_set1_ps(-87.0f));
  const __m256 k = _mm256_round_ps(_mm256_mul_ps(x, _mm256_set1_ps(1.44269504f)),
                                   _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
  x = _mm256_fnmadd_ps(k, _mm256_set1_ps(0.693359375f), x);
  x = _mm256_fnmadd_ps(k, _mm256_set1_ps(-2.12194440e-4f), x);
  __m256 p = _mm256_set1_ps(1.0f / 720);
  for (float c : {1.0f / 120, 1.0f / 24, 1.0f / 6, 0.5f, 1.0f, 1.0f})
    p = _mm256_fmadd_ps(p, x, _mm256_set1_ps(c));
  const __m256i e = _mm256_slli_epi32(_mm256_add_epi32(_mm256_cvtps_epi32(k), _mm256_set1_epi32(127)), 23);
  return _mm256_mul_ps(p, _mm256_castsi256_ps(e));
}

// Softmax of x[0..n); x must have room up to the next multiple of 8, which is zeroed.
void Softmax(float* x, int n) {
  const float top = *std::max_element(x, x + n);
  const int padded = (n + 7) & ~7;
  std::fill(x + n, x + padded, top);
  const __m256 t = _mm256_set1_ps(top);
  for (int i = 0; i < padded; i += 8) _mm256_storeu_ps(x + i, Exp(_mm256_sub_ps(_mm256_loadu_ps(x + i), t)));
  std::fill(x + n, x + padded, 0.0f);
  __m256 s = _mm256_setzero_ps();
  for (int i = 0; i < padded; i += 8) s = _mm256_add_ps(s, _mm256_loadu_ps(x + i));
  const __m256 inv = _mm256_set1_ps(1.0f / Sum(s));
  for (int i = 0; i < padded; i += 8) _mm256_storeu_ps(x + i, _mm256_mul_ps(_mm256_loadu_ps(x + i), inv));
}

struct GraphLayer {
  const float *norm, *rel;  // rel: kRelations matrices [d][d]
  Linear in, out;
};
struct AttnLayer {
  const float *norm1, *norm2, *bias;  // bias: [heads][kRelations]
  Linear qkv, proj, up, down;
};

struct alignas(32) Block { float f[8]; };  // unaligned AVX loads that split cache lines are slow
using Buffer = std::vector<Block>;

float* Room(Buffer& v, size_t n) {
  if (v.size() < (n + 7) / 8) v.resize((n + 7) / 8);
  return reinterpret_cast<float*>(v.data());
}

struct Scratch {
  Buffer h, n, a, b, c, d, kt, s, p, moves, gather;
  std::vector<int> slot, to, count;
};

}  // namespace

struct Net::Impl {
  int d, heads;
  std::vector<Buffer> weights;  // one per tensor
  Linear type[kTokenTypes], value, feat, tok, glob, hid, score;
  std::vector<GraphLayer> graph;
  std::vector<AttnLayer> attn;
  const float *norm, *kind;
};

Net* Net::Load(const char* path) {
  auto fail = [path](const char* why) -> Net* {
    std::fprintf(stderr, "Net::Load %s: %s\n", path, why);
    return nullptr;
  };
  FILE* f = std::fopen(path, "rb");
  if (!f) return fail("cannot open");
  // magic, version, d, heads, n_graph, n_attn, players, token widths, move width, move kinds, relations
  int head[7 + kTokenTypes + 3];
  std::vector<float> weights;
  const bool got_head = std::fread(head, sizeof(head), 1, f) == 1;
  float chunk[4096];
  for (size_t k; (k = std::fread(chunk, sizeof(float), 4096, f)) > 0;) weights.insert(weights.end(), chunk, chunk + k);
  std::fclose(f);
  if (!got_head || head[0] != kMagic || head[1] != kVersion) return fail("not a version 1 weights file");
  const int d = head[2], heads = head[3], n_graph = head[4], n_attn = head[5];
  bool layout = head[6] == kPlayers && head[7 + kTokenTypes] == kMoveWidth &&
                head[8 + kTokenTypes] == kMoveKinds && head[9 + kTokenTypes] == kRelations;
  for (int t = 0; t < kTokenTypes; ++t) layout = layout && head[7 + t] == kTokenWidth[t];
  if (!layout) return fail("token/move widths, move kinds or relation count differ from this binary");
  if (heads <= 0 || d <= 0 || d % 16 || d % (8 * heads) || n_graph < 0 || n_graph > 64 || n_attn < 0 || n_attn > 64)
    return fail("unsupported d/heads/layers");

  auto* m = new Impl;
  m->d = d;
  m->heads = heads;
  size_t at = 0;
  auto take = [&](size_t n) {  // overruns are caught by the size check below
    Buffer tensor;
    float* p = Room(tensor, n);
    if (at + n <= weights.size()) std::copy_n(weights.data() + at, n, p);
    at += n;
    m->weights.push_back(std::move(tensor));  // moving keeps p valid
    return static_cast<const float*>(p);
  };
  auto linear = [&](int in, int out, bool bias = true) {
    const float* w = take(size_t(in) * out);
    return Linear{w, bias ? take(out) : nullptr, in, out};
  };
  for (int t = 0; t < kTokenTypes; ++t) m->type[t] = linear(kTokenWidth[t], d);
  m->graph.resize(n_graph);
  for (auto& g : m->graph) {
    g.norm = take(d);
    g.rel = take(size_t(kRelations) * d * d);
    g.in = linear(2 * d, d);
    g.out = linear(d, d);
  }
  m->attn.resize(n_attn);
  for (auto& a : m->attn) {
    a.norm1 = take(d);
    a.qkv = linear(d, 3 * d);
    a.proj = linear(d, d);
    a.bias = take(heads * kRelations);
    a.norm2 = take(d);
    a.up = linear(d, 2 * d);
    a.down = linear(2 * d, d);
  }
  m->norm = take(d);
  // One output column: stored as a plain vector plus bias.
  m->value = linear(d, 1);
  m->kind = take(size_t(kMoveKinds) * d);
  m->feat = linear(kMoveWidth, d);
  m->tok = linear(3 * d, d, false);
  m->glob = linear(d, d, false);
  m->hid = linear(d, d);
  m->score = linear(d, 1);
  if (at != weights.size()) {
    delete m;
    return fail("file size does not match its header");
  }
  Net* net = new Net;
  net->impl = m;
  return net;
}

void Net::Eval(const Encoding& e, std::vector<float>* priors, float value[kPlayers]) const {
  const Impl& m = *impl;
  const int d = m.d, heads = m.heads, dh = d / heads, n = e.tokens(), moves = e.moves.size();
  thread_local Scratch z;
  float* h = Room(z.h, size_t(n) * d);
  float* x = Room(z.n, size_t(n) * d);
  for (int t = 0, row = 0; t < kTokenTypes; row += e.count[t++])
    m.type[t].Set(e.token[t].data(), e.count[t], h + size_t(row) * d);

  if (!m.graph.empty()) {
    // One slot per (receiving token, relation) that has messages, grouped by relation.
    z.slot.assign(size_t(n) * kRelations, -1);
    for (const Pair& p : e.pairs) z.slot[p.relation * n + p.to] = 0;
    int slots = 0, start[kRelations + 1];
    z.to.clear();
    for (int r = 0; r < kRelations; ++r) {
      start[r] = slots;
      for (int i = 0; i < n; ++i)
        if (z.slot[r * n + i] == 0) {
          z.slot[r * n + i] = slots++;
          z.to.push_back(i);
        }
    }
    start[kRelations] = slots;
    z.count.assign(slots, 0);
    for (const Pair& p : e.pairs) ++z.count[z.slot[p.relation * n + p.to]];

    float* mean = Room(z.a, size_t(slots) * d);
    float* msg = Room(z.b, size_t(slots) * d);
    float* both = Room(z.c, size_t(n) * 2 * d);
    float* mid = Room(z.d, size_t(n) * d);
    float* agg = Room(z.p, size_t(n) * d);
    for (const GraphLayer& g : m.graph) {
      RmsNorm(h, g.norm, n, d, x);
      std::fill(mean, mean + size_t(slots) * d, 0.0f);
      for (const Pair& p : e.pairs) {
        float* to = mean + size_t(z.slot[p.relation * n + p.to]) * d;
        const float* from = x + size_t(p.from) * d;
        for (int i = 0; i < d; i += 8)
          _mm256_storeu_ps(to + i, _mm256_add_ps(_mm256_loadu_ps(to + i), _mm256_loadu_ps(from + i)));
      }
      for (int s = 0; s < slots; ++s) {
        const __m256 inv = _mm256_set1_ps(1.0f / z.count[s]);
        for (int i = 0; i < d; i += 8)
          _mm256_storeu_ps(mean + size_t(s) * d + i, _mm256_mul_ps(_mm256_loadu_ps(mean + size_t(s) * d + i), inv));
      }
      for (int r = 0; r < kRelations; ++r)
        MatMul(mean + size_t(start[r]) * d, d, g.rel + size_t(r) * d * d, d, msg + size_t(start[r]) * d, d,
               start[r + 1] - start[r], d, d, nullptr, 0);
      std::fill(agg, agg + size_t(n) * d, 0.0f);
      for (int s = 0; s < slots; ++s) {
        float* to = agg + size_t(z.to[s]) * d;
        for (int i = 0; i < d; i += 8)
          _mm256_storeu_ps(to + i, _mm256_add_ps(_mm256_loadu_ps(to + i), _mm256_loadu_ps(msg + size_t(s) * d + i)));
      }
      for (int i = 0; i < n; ++i) {
        std::memcpy(both + size_t(i) * 2 * d, x + size_t(i) * d, d * sizeof(float));
        std::memcpy(both + size_t(i) * 2 * d + d, agg + size_t(i) * d, d * sizeof(float));
      }
      g.in.Set(both, n, mid);
      Relu(mid, n * d);
      g.out.Add(mid, n, h);
    }
  }

  const int n16 = (n + 15) & ~15;
  for (const AttnLayer& a : m.attn) {
    float* qkv = Room(z.a, size_t(n) * 3 * d);
    float* o = Room(z.b, size_t(n) * d);
    float* kt = Room(z.kt, size_t(dh) * n16);
    float* s = Room(z.s, size_t(n) * n16);
    RmsNorm(h, a.norm1, n, d, x);
    a.qkv.Set(x, n, qkv);
    const float scale = 1.0f / std::sqrt(float(dh));
    for (int head = 0; head < heads; ++head) {
      const float* q = qkv + head * dh;
      const float* k = q + d;
      const float* v = k + d;
      for (int c = 0; c < dh; ++c) {
        for (int j = 0; j < n; ++j) kt[c * n16 + j] = k[j * 3 * d + c] * scale;
        std::fill(kt + c * n16 + n, kt + (c + 1) * n16, 0.0f);
      }
      MatMul(q, 3 * d, kt, n16, s, n16, n, dh, n16, nullptr, 0);
      const float* bias = a.bias + head * kRelations;
      for (const Pair& p : e.pairs) s[p.to * n16 + p.from] += bias[p.relation];
      for (int i = 0; i < n; ++i) Softmax(s + size_t(i) * n16, n);
      MatMul(s, n16, v, 3 * d, o + head * dh, d, n, n, dh, nullptr, 0);
    }
    a.proj.Add(o, n, h);
    float* mid = Room(z.c, size_t(n) * 2 * d);
    RmsNorm(h, a.norm2, n, d, x);
    a.up.Set(x, n, mid);
    Relu(mid, n * 2 * d);
    a.down.Add(mid, n, h);
  }
  RmsNorm(h, m.norm, n, d, x);

  const int players = std::min(e.count[kPlayer], kPlayers);
  float v[8];
  for (int p = 0; p < players; ++p) v[p] = Dot(x + size_t(e.count[kGlobal] + p) * d, m.value.w, d) + m.value.b[0];
  Softmax(v, players);
  for (int p = 0; p < kPlayers; ++p) value[p] = p < players ? v[p] : 0.0f;

  priors->resize(moves);
  if (moves == 0) return;
  float* base = Room(z.d, d);
  float* in = Room(z.a, size_t(moves) * d);
  float* gather = Room(z.gather, size_t(moves) * 3 * d);
  float* feat = Room(z.b, size_t(moves) * d);
  float* mid = Room(z.moves, size_t(moves) * d);
  MatMul(x, d, m.glob.w, d, base, d, 1, d, d, m.feat.b, 0);  // token 0 is the global one
  for (int i = 0; i < moves; ++i) {
    const Move& mv = e.moves[i];
    const float* kind = m.kind + size_t(mv.kind) * d;
    for (int c = 0; c < d; c += 8)
      _mm256_storeu_ps(in + size_t(i) * d + c, _mm256_add_ps(_mm256_loadu_ps(base + c), _mm256_loadu_ps(kind + c)));
    for (int k = 0; k < 3; ++k) {
      float* to = gather + (size_t(i) * 3 + k) * d;
      if (mv.token[k] < n) std::memcpy(to, x + size_t(mv.token[k]) * d, d * sizeof(float));
      else std::memset(to, 0, d * sizeof(float));
    }
  }
  MatMul(e.move.data(), kMoveWidth, m.feat.w, d, feat, d, moves, kMoveWidth, d, in, d);
  m.tok.Add(gather, moves, feat);
  Relu(feat, moves * d);
  m.hid.Set(feat, moves, mid);
  Relu(mid, moves * d);
  float* logits = Room(z.s, moves + 8);
  for (int i = 0; i < moves; ++i) logits[i] = Dot(mid + size_t(i) * d, m.score.w, d) + m.score.b[0];
  Softmax(logits, moves);
  std::copy(logits, logits + moves, priors->begin());
}

}  // namespace eclipse_az
