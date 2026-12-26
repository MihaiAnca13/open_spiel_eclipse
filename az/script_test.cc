// ScriptedMove and PruneMoves on whole games: strength, speed and pruning effect.
#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <map>
#include <numeric>
#include <random>
#include <string>
#include <thread>

#include "az/encoding.h"
#include "open_spiel/spiel.h"

using Clock = std::chrono::steady_clock;
using eclipse_az::Action;
using eclipse_az::EclipseState;
using eclipse_az::kPlayers;

constexpr int kSelfGames = 400, kVsGames = 400, kMaxThreads = 8;

#define CHECK(c) \
  if (!(c)) std::printf("FAILED line %d: %s\n", __LINE__, #c), std::exit(1)

struct Stats {
  double vp[kPlayers] = {}, script_vp = 0, wins = 0, moves = 0, dice = 0, script_us = 0, prune_us = 0;
  long games = 0, finished = 0, eliminated = 0, script_calls = 0, prune_calls = 0;
  std::vector<int> before, after;
};

double Micros(Clock::time_point a, Clock::time_point b) {
  return std::chrono::duration<double, std::micro>(b - a).count();
}

// `solo` is the only scripted seat; -1 seats four scripted players.
void Play(int seed, int solo, Stats* st) {
  auto game = open_spiel::LoadGame("eclipse", {{"rng_seed", open_spiel::GameParameter(seed)},
                                               {"randomize_races", open_spiel::GameParameter(true)}});
  auto state = game->NewInitialState();
  auto* es = static_cast<EclipseState*>(state.get());
  std::mt19937_64 rng(seed);
  uint64_t script_rng = seed;
  std::vector<Action> pruned;
  std::vector<float> priors;
  std::vector<std::string> tail(60);
  while (!state->IsTerminal() && state->MoveNumber() < game->MaxGameLength()) {
    if (state->IsChanceNode()) {
      st->dice += es->pending_random_event() == EclipseState::PendingRandomEvent::combat_roll;
      const auto outcomes = state->ChanceOutcomes();
      state->ApplyAction(open_spiel::SampleAction(outcomes, std::uniform_real_distribution<>()(rng)).first);
      continue;
    }
    const std::vector<Action> legal = state->LegalActions();
    pruned = legal;
    const auto t0 = Clock::now();
    eclipse_az::PruneMoves(*es, &pruned);
    const auto t1 = Clock::now();
    CHECK(!pruned.empty() && std::includes(legal.begin(), legal.end(), pruned.begin(), pruned.end()));
    st->prune_us += Micros(t0, t1), ++st->prune_calls;
    st->before.push_back(legal.size()), st->after.push_back(pruned.size());
    eclipse_az::ScriptedPriors(*es, pruned, &priors);
    CHECK(priors.size() == pruned.size() && *std::min_element(priors.begin(), priors.end()) > 0);
    CHECK(std::abs(std::accumulate(priors.begin(), priors.end(), 0.0) - 1) < 1e-3);
    Action pick = legal[rng() % legal.size()];
    if (solo < 0 || state->CurrentPlayer() == solo) {
      const auto t2 = Clock::now();
      pick = eclipse_az::ScriptedMove(*es, pruned, &script_rng);
      st->script_us += Micros(t2, Clock::now()), ++st->script_calls;
      CHECK(std::binary_search(pruned.begin(), pruned.end(), pick));
    }
    state->ApplyAction(pick);
    tail[state->MoveNumber() % tail.size()] = state->MoveNumber() > 900 ? es->ActionToString(0, pick) : "";
  }
  if (!state->IsTerminal()) {
    std::map<std::string, int> seen;
    for (const auto& a : tail) ++seen[a];
    std::printf("unfinished seed %d solo %d:", seed, solo);
    for (const auto& [a, n] : seen) std::printf(" [%s x%d]", a.c_str(), n);
    std::printf("\n");
  }
  ++st->games;
  st->moves += state->MoveNumber();
  if (!state->IsTerminal()) return;
  ++st->finished;
  const std::vector<double> returns = state->Returns();
  const double top = *std::max_element(returns.begin(), returns.end());
  for (int p = 0; p < kPlayers; ++p) {
    st->vp[p] += returns[p];
    if (solo < 0 || p == solo) st->eliminated += es->RawState().players[p].eliminated;
  }
  if (solo >= 0) {
    st->script_vp += returns[solo];
    if (returns[solo] == top) st->wins += 1.0 / std::count(returns.begin(), returns.end(), top);
  }
}

Stats Run(int games, bool solo) {
  const int threads = std::min<int>(kMaxThreads, std::max(1u, std::thread::hardware_concurrency()));
  std::vector<Stats> part(threads);
  std::vector<std::thread> pool;
  std::atomic<int> next{0};
  for (int t = 0; t < threads; ++t)
    pool.emplace_back([&, t] {
      for (int g; (g = next++) < games;) Play(g + 1, solo ? g % kPlayers : -1, &part[t]);
    });
  for (auto& th : pool) th.join();
  Stats sum;
  for (const Stats& s : part) {
    for (int p = 0; p < kPlayers; ++p) sum.vp[p] += s.vp[p];
    sum.script_vp += s.script_vp, sum.wins += s.wins, sum.moves += s.moves, sum.dice += s.dice;
    sum.script_us += s.script_us, sum.prune_us += s.prune_us;
    sum.games += s.games, sum.finished += s.finished, sum.eliminated += s.eliminated;
    sum.script_calls += s.script_calls, sum.prune_calls += s.prune_calls;
    sum.before.insert(sum.before.end(), s.before.begin(), s.before.end());
    sum.after.insert(sum.after.end(), s.after.begin(), s.after.end());
  }
  return sum;
}

void Report(const char* name, Stats& s, int seats) {
  std::printf("%s: %ld games\n  avg VP per seat", name, s.games);
  for (double v : s.vp) std::printf(" %.1f", v / s.finished);
  std::printf("\n  eliminated %.1f%%  finished %.1f%%  moves %.0f  combat dice %.1f per game\n",
              100.0 * s.eliminated / (s.finished * seats), 100.0 * s.finished / s.games, s.moves / s.games,
              s.dice / s.games);
  std::printf("  ScriptedMove %.2f us  PruneMoves %.2f us\n", s.script_us / s.script_calls,
              s.prune_us / s.prune_calls);
  for (auto* v : {&s.before, &s.after}) {
    std::sort(v->begin(), v->end());
    double total = 0;
    for (int n : *v) total += n;
    std::printf("  options %s pruning: mean %.2f median %d p90 %d max %d\n", v == &s.before ? "before" : "after ",
                total / v->size(), (*v)[v->size() / 2], (*v)[v->size() * 9 / 10], v->back());
  }
}

int main() {
  Stats self = Run(kSelfGames, false);
  Report("four scripted", self, kPlayers);
  Stats vs = Run(kVsGames, true);
  Report("one scripted vs three random", vs, 1);
  std::printf("  scripted win share %.3f, scripted VP %.1f\n", vs.wins / vs.games, vs.script_vp / vs.finished);
  CHECK(self.finished == self.games && vs.finished == vs.games);
  CHECK(vs.wins / vs.games > 0.9);
  CHECK(self.eliminated < 0.05 * self.games * kPlayers);
  std::printf("OK\n");
}
