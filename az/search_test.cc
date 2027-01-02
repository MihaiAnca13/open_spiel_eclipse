// Search invariants on random mid-game positions, with scripted playouts and no net.
#include <atomic>
#include <cstdio>
#include <thread>

#include "az/search.h"
#include "open_spiel/spiel.h"
#include "open_spiel/spiel_utils.h"

using namespace eclipse_az;

std::atomic<int> searches{0}, follow_ups{0};

void TestGame(int g) {
  int decisions = 0;
  auto game = open_spiel::LoadGame("eclipse", {{"rng_seed", open_spiel::GameParameter(g + 1)}, {"players", open_spiel::GameParameter(2 + g % 5)}, {"randomize_races", open_spiel::GameParameter(true)}, {"randomize_modules", open_spiel::GameParameter(true)}});
  EclipseState s(game);
  Rng rng(g);
  Search search(nullptr, g);
  std::vector<Action> legal;
  Params p;
  Advance(&s, &rng, &legal);
  while (!legal.empty()) {
    if (rng.below(4) == 0) {
      // A re-deal hides, never invents: same options, same public outcome, same own tiles.
      EclipseState other(s);
      const int me = s.CurrentPlayer();
      Redeal(&other, me, &rng);
      SPIEL_CHECK_EQ(OutcomeKey(other, legal), OutcomeKey(s, legal));
      SPIEL_CHECK_TRUE(other.LegalActions() == s.LegalActions());
      for (size_t i = 0; i < s.RawState().players[me].reputation_track.size(); ++i) {
        SPIEL_CHECK_EQ(other.RawState().players[me].reputation_track[i].rep_value, s.RawState().players[me].reputation_track[i].rep_value);
      }
      SPIEL_CHECK_EQ(__builtin_popcount(other.RawState().sector_bag_outer), __builtin_popcount(s.RawState().sector_bag_outer));
    }
    int pick;
    if (decisions < 100 && s.MoveNumber() % 3 == 0) {
      Shares v;
      const auto visits = search.Decide(s, legal, 24, p, g % 2 == 0, &v);
      uint32_t total = 0;
      for (uint32_t n : visits) total += n;
      SPIEL_CHECK_GE(total, 24);
      float sum = 0;
      for (float x : v) sum += x;
      SPIEL_CHECK_FLOAT_NEAR(sum, 1.0, 1e-3);
      for (int i = s.NumPlayers(); i < kPlayers; ++i) SPIEL_CHECK_EQ(v[i], 0);
      pick = std::max_element(visits.begin(), visits.end()) - visits.begin();
      ++decisions;
      ++searches;
      s.ApplyAction(legal[pick]);
      Advance(&s, &rng, &legal);
      search.Played(pick, s, legal);
      // Continue the turn while the tree is kept, then drop it.
      if (!legal.empty()) {
        const auto again = search.Decide(s, legal, 24, p, false, &v);
        SPIEL_CHECK_EQ(again.size(), legal.size());
        ++follow_ups;
      }
      search.Forget();
    }
    if (legal.empty()) break;
    s.ApplyAction(ScriptedMove(s, legal, &rng.s));
    Advance(&s, &rng, &legal);
  }
}

int main() {
  std::vector<std::thread> games;
  for (int g = 0; g < 15; ++g) games.emplace_back(TestGame, g);
  for (auto& t : games) t.join();
  printf("search_test ok: %d searches, %d follow-ups\n", searches.load(), follow_ups.load());
}
