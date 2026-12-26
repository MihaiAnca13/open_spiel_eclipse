// Engine speed on random 4-player games: apply / legal / clone in microseconds.
#include <chrono>
#include <cstdio>
#include <random>
#include "open_spiel/games/eclipse/eclipse.h"
#include "open_spiel/spiel.h"
using Clock = std::chrono::steady_clock;
int main(int argc, char** argv) {
  const int games = argc > 1 ? atoi(argv[1]) : 300;
  double legal = 0, apply = 0, clone = 0;
  long n = 0, chance = 0, unfinished = 0;
  std::mt19937_64 rng(1);
  auto us = [](Clock::time_point a, Clock::time_point b) { return std::chrono::duration<double, std::micro>(b - a).count(); };
  for (int g = 0; g < games; ++g) {
    auto game = open_spiel::LoadGame("eclipse", {{"rng_seed", open_spiel::GameParameter(g + 1)}, {"randomize_races", open_spiel::GameParameter(true)}});
    auto s = game->NewInitialState();
    while (!s->IsTerminal()) {
      auto t0 = Clock::now();
      auto a = s->LegalActions();
      auto t1 = Clock::now();
      auto c = s->Clone();
      auto t2 = Clock::now();
      chance += s->IsChanceNode();
      auto pick = a[rng() % a.size()];
      auto t3 = Clock::now();
      s->ApplyAction(pick);
      auto t4 = Clock::now();
      legal += us(t0, t1); clone += us(t1, t2); apply += us(t3, t4); ++n;
    }
    unfinished += s->MoveNumber() >= game->MaxGameLength();
  }
  printf("games %d steps/game %.0f chance/game %.1f unfinished %ld | us: legal %.2f clone %.2f apply %.2f | state %zu bytes\n",
         games, double(n) / games, double(chance) / games, unfinished, legal / n, clone / n, apply / n, sizeof(::State));
}
