// The old PPO project's Greedy and Heuristic players (_greedy_pick and _GreedyPickV2
// in open_spiel/python/examples/ppo_eclipse.py), rule for rule, as match opponents.
#include <algorithm>
#include <tuple>
#include <vector>

#include "az/encoding.h"
#include "open_spiel/games/eclipse/action_ids.h"
#include "open_spiel/games/eclipse/observation.h"

namespace eclipse_az {
namespace {

namespace obs = open_spiel::eclipse::obs;
using namespace open_spiel::eclipse;

struct Cell { float score, vp, enemy; };

Cell Look(const std::vector<float>& o, int cell) {
  const float* c = &o[obs::kGalaxyStart + obs::kCellChannels * cell];
  Cell r{0, c[obs::kCellPoints], 0};
  bool planet = false;
  for (int i = 0; i < obs::kPlayerShipTypes; ++i) r.enemy += c[obs::kCellEnemyShips + i];
  for (int i = 0; i < obs::kPlanetTypeCount; ++i) planet |= c[obs::kCellPlanetPrinted + i] != 0;
  r.score = r.vp * 2 + planet - r.enemy * 1.5f;
  return r;
}

}  // namespace

Action BaselineMove(const EclipseState& s, const std::vector<Action>& legal, bool heuristic, uint64_t* rng) {
  const auto has = [&](Action a) { return std::find(legal.begin(), legal.end(), a) != legal.end(); };
  const auto random = [&](const std::vector<Action>& from) {
    *rng = *rng * 6364136223846793005ull + 1442695040888963407ull;
    return from[(*rng >> 33) % from.size()];
  };
  if (has(action_explore)) return action_explore;
  if (has(explore_place) && has(explore_discard)) return explore_place;
  for (Action a = explore_rotation_start; a < explore_claim_yes; ++a) if (has(a)) return a;
  if (has(explore_claim_yes) && has(explore_claim_no)) return explore_claim_yes;
  if (has(explore_discovery_reward) && has(explore_discovery_vp)) return explore_discovery_vp;
  for (Action a = explore_select_tile_start; a < explore_stop; ++a) if (has(a)) return a;

  std::vector<Action> zones, colonies, interceptors;
  for (Action a : legal) {
    if (a >= explore_zone_start && a < explore_zone_start + GALAXY_CELL_COUNT) zones.push_back(a);
    if (a >= action_colony_ship_start && a < action_influence_start) colonies.push_back(a);
    if (a >= action_build_choice_start && a < action_build_choice_start + GALAXY_CELL_COUNT) interceptors.push_back(a);
  }
  std::vector<float> o;
  if (!zones.empty() || (heuristic && !(colonies.empty() && interceptors.empty()))) {
    o.resize(s.GetGame()->ObservationTensorSize());
    s.ObservationTensor(s.CurrentPlayer(), absl::MakeSpan(o));
  }
  if (!zones.empty()) {
    return *std::max_element(zones.begin(), zones.end(), [&](Action a, Action b) {
      const Cell x = Look(o, a - explore_zone_start), y = Look(o, b - explore_zone_start);
      if (!heuristic) return std::tuple(-x.enemy, -a) < std::tuple(-y.enemy, -b);
      return std::tuple(x.score, -x.vp, a) < std::tuple(y.score, -y.vp, b);
    });
  }
  if (heuristic) {
    const auto best = [&](const std::vector<Action>& from, Action start, int codes) {
      return *std::max_element(from.begin(), from.end(), [&](Action a, Action b) {
        const int ca = (a - start) / codes, cb = (b - start) / codes;
        if (ca == cb) return a > b;  // the first entry of a cell
        const Cell x = Look(o, ca), y = Look(o, cb);
        return std::tuple(x.score, -x.vp, a) < std::tuple(y.score, -y.vp, b);
      });
    };
    if (!interceptors.empty()) return best(interceptors, action_build_choice_start, 1);
    if (!colonies.empty()) return best(colonies, action_colony_ship_start, COLONY_SHIP_CODES_PER_CELL);
  }
  // The original looked for Move at 9142, which is an upgrade id; it really is 8502.
  for (Action a : {action_build, action_upgrade, action_research, action_influence_start, action_move}) {
    if (has(a)) return a;
  }
  if (!colonies.empty()) return random(colonies);
  if (has(action_pass)) return action_pass;
  return random(legal);
}

}  // namespace eclipse_az
