// Checks and times Net against cases written by model.py (run `python az/model.py`).
//   net_test --layout                       widths this binary was built with
//   net_test NET CASES                      compare with the priors/values in a sample file
//   net_test --bench NET [TOKENS PAIRS MOVES]
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <thread>
#include <vector>

#include "az/encoding.h"

using namespace eclipse_az;

namespace {

void Require(bool ok, const char* what) {
  if (!ok) {
    std::fprintf(stderr, "net_test: %s\n", what);
    std::exit(1);
  }
}

template <class T>
std::vector<T> Read(FILE* f, size_t n) {
  std::vector<T> v(n);
  Require(std::fread(v.data(), sizeof(T), n, f) == n, "short sample file");
  return v;
}

std::vector<float> Floats(FILE* f, size_t n) {
  auto half = Read<_Float16>(f, n);
  return std::vector<float>(half.begin(), half.end());
}

struct Case {
  Encoding e;
  std::vector<float> policy;
  float value[kPlayers];
};

std::vector<Case> ReadCases(const char* path) {
  FILE* f = std::fopen(path, "rb");
  Require(f, "cannot open cases");
  Read<char>(f, 4);
  const int n = Read<int>(f, 2)[1];
  Read<int>(f, kTokenTypes + 2);
  auto count = Read<uint8_t>(f, size_t(n) * kTokenTypes);
  auto pairs = Read<uint16_t>(f, n), moves = Read<uint16_t>(f, n);
  std::vector<Case> cases(n);
  for (int i = 0; i < n; ++i)
    for (int t = 0; t < kTokenTypes; ++t) cases[i].e.count[t] = count[i * kTokenTypes + t];
  for (int t = 0; t < kTokenTypes; ++t)
    for (auto& c : cases) c.e.token[t] = Floats(f, size_t(c.e.count[t]) * kTokenWidth[t]);
  for (int i = 0; i < n; ++i) cases[i].e.pairs = Read<Pair>(f, pairs[i]);
  for (int i = 0; i < n; ++i) cases[i].e.moves = Read<Move>(f, moves[i]);
  for (int i = 0; i < n; ++i) cases[i].e.move = Floats(f, size_t(moves[i]) * kMoveWidth);
  for (int i = 0; i < n; ++i) cases[i].policy = Read<float>(f, moves[i]);
  for (auto& c : cases) std::copy_n(Read<float>(f, kPlayers).begin(), kPlayers, c.value);
  std::fclose(f);
  return cases;
}

void Compare(const Net& net, const char* path) {
  const auto cases = ReadCases(path);
  auto run = [&](float* worst) {
    std::vector<float> priors;
    float value[kPlayers];
    for (const Case& c : cases) {
      net.Eval(c.e, &priors, value);
      Require(priors.size() == c.policy.size(), "wrong number of priors");
      // Written so that a NaN counts as a failure.
      auto see = [&](float a, float b) { float x = std::fabs(a - b); if (!(x <= *worst)) *worst = x; };
      for (size_t i = 0; i < priors.size(); ++i) see(priors[i], c.policy[i]);
      for (int p = 0; p < kPlayers; ++p) see(value[p], c.value[p]);
    }
  };
  float worst[4] = {};
  std::vector<std::thread> threads;
  for (float& w : worst) threads.emplace_back(run, &w);
  for (auto& t : threads) t.join();
  for (float w : worst) Require(w == worst[0], "threads disagree");
  std::printf("%g\n", worst[0]);
  Require(worst[0] <= 1e-4f, "C++ and PyTorch differ");
}

void Bench(const Net& net, int tokens, int pairs, int moves) {
  std::mt19937 rng(1);
  std::uniform_real_distribution<float> real(-1, 1);
  auto pick = [&](int n) { return int(rng() % n); };
  Encoding e;
  const int fixed[kTokenTypes] = {1, 4, 0, 30, 16, 9};
  for (int t = 0; t < kTokenTypes; ++t) e.count[t] = fixed[t];
  e.count[kHex] = tokens - 60;
  for (int t = 0; t < kTokenTypes; ++t) {
    e.token[t].resize(size_t(e.count[t]) * kTokenWidth[t]);
    for (float& v : e.token[t]) v = real(rng);
  }
  for (int i = 0; i < pairs; ++i)
    e.pairs.push_back({uint8_t(pick(tokens)), uint8_t(pick(tokens)), uint8_t(pick(kRelations))});
  for (int i = 0; i < moves; ++i)
    e.moves.push_back({uint8_t(pick(kMoveKinds)), {uint8_t(pick(tokens)), uint8_t(pick(tokens)), 255}});
  e.move.resize(size_t(moves) * kMoveWidth);
  for (float& v : e.move) v = real(rng);

  std::vector<float> priors;
  float value[kPlayers];
  double best = 1e9;  // fastest batch: the machine is shared
  for (int batch = 0; batch < 30; ++batch) {
    const auto t0 = std::chrono::steady_clock::now();
    for (int i = 0; i < 100; ++i) net.Eval(e, &priors, value);
    best = std::min(best, std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count() / 100);
  }
  std::printf("%.3f ms/eval (%d tokens, %d pairs, %d moves)\n", best, tokens, pairs, moves);
}

}  // namespace

int main(int argc, char** argv) {
  if (argc == 2 && !std::strcmp(argv[1], "--layout")) {
    for (int w : kTokenWidth) std::printf("%d ", w);
    std::printf("%d %d\n", kMoveWidth, kMoveKinds);
    return 0;
  }
  const bool bench = argc > 2 && !std::strcmp(argv[1], "--bench");
  Require(bench || argc == 3, "usage: --layout | NET CASES | --bench NET [TOKENS PAIRS MOVES]");
  const Net* net = Net::Load(argv[bench ? 2 : 1]);
  if (!net) return 2;
  if (!bench) Compare(*net, argv[2]);
  else Bench(*net, argc > 3 ? atoi(argv[3]) : 100, argc > 4 ? atoi(argv[4]) : 400, argc > 5 ? atoi(argv[5]) : 60);
}
