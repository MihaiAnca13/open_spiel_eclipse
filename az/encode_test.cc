// encode_test [seconds]: random and scripted games of 2 to 6 players with all modules against the encoder's guarantees.
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <map>
#include <random>
#include <set>
#include <string>
#include <tuple>

#include "az/encode.h"
#include "open_spiel/games/eclipse/action_ids.h"
#include "open_spiel/games/eclipse/systems/actions/diplomacy.h"
#include "open_spiel/games/eclipse/systems/actions/explore.h"
#include "open_spiel/spiel.h"

using namespace eclipse_az;
using namespace open_spiel::eclipse;
using Clock = std::chrono::steady_clock;

namespace {

std::mt19937_64 rng(7);
int seats_in_game = 0;

std::string MoveKey(const Encoding& e, size_t i) {
  std::string k(reinterpret_cast<const char*>(&e.moves[i]), sizeof(Move));
  k.append(reinterpret_cast<const char*>(e.move.data() + i * kMoveWidth), kMoveWidth * sizeof(float));
  return k;
}

void CheckShape(const Encoding& e, size_t legal) {
  const int n = e.tokens();
  SPIEL_CHECK_LE(n, kMaxTokens);
  for (int t = 0; t < kTokenTypes; ++t) {
    SPIEL_CHECK_EQ(e.token[t].size(), static_cast<size_t>(e.count[t]) * kTokenWidth[t]);
    for (float x : e.token[t]) SPIEL_CHECK_TRUE(std::isfinite(x) && std::fabs(x) <= 4);
  }
  SPIEL_CHECK_EQ(e.moves.size(), legal);
  SPIEL_CHECK_EQ(e.move.size(), legal * kMoveWidth);
  for (float x : e.move) SPIEL_CHECK_TRUE(std::isfinite(x) && std::fabs(x) <= 4);
  for (const Move& m : e.moves) {
    SPIEL_CHECK_LT(m.kind, kMoveKinds);
    for (uint8_t t : m.token) SPIEL_CHECK_TRUE(t == 255 || t < n);
  }
  for (const Pair& p : e.pairs) SPIEL_CHECK_TRUE(p.from < n && p.to < n && p.relation < kRelations);
}

// The encoder re-implements two engine rules without allocating; hold it to them.
void CheckAgainstEngine(const ::State& s, int viewer, const Encoding& e) {
  for (int rel = 0; rel < seats_in_game; ++rel) {
    const int p = (viewer + rel) % seats_in_game;
    std::set<std::pair<int, int>> want, got;
    for (const HexCoord& z : legal_explore_zones(s, p)) want.insert({z.q, z.r});
    for (int h = 0; h < e.count[kHex]; ++h) {
      const float* f = e.token[kHex].data() + h * kHexW;
      if (f[kHExplore + rel] > 0) got.insert({std::lround(f[kHQ] * 4), std::lround(f[kHR] * 4)});
    }
    if (!s.players[p].eliminated) SPIEL_CHECK_TRUE(want == got);
    ::State with = s;
    with.players[p].researched_techs_nano |= static_cast<uint64_t>(TechBit::WORMHOLE_GENERATOR);
    want.clear();
    got.clear();
    for (const HexCoord& z : legal_explore_zones(with, p)) want.insert({z.q, z.r});
    for (int h = 0; h < e.count[kHex]; ++h) {
      const float* f = e.token[kHex].data() + h * kHexW;
      if (f[kHExploreGen + rel] > 0) got.insert({std::lround(f[kHQ] * 4), std::lround(f[kHR] * 4)});
    }
    if (!s.players[p].eliminated) SPIEL_CHECK_TRUE(want == got);
    SPIEL_CHECK_EQ(e.token[kPlayer][rel * kPlayerW + kPDiplomacy + kDipPossible] > 0,
                   can_propose_diplomacy(s, viewer, p));
  }
}

int hidden_changes = 0;
void Scramble(::State& s, int viewer) {
  const auto tile = [] { return static_cast<ReputationTiles>(rng() % 4); };
  for (int p = 0; p < seats_in_game; ++p) {
    if (p == viewer) continue;
    for (auto& slot : s.players[p].reputation_track) {
      if (!slot.holds_ambassador && slot.rep_value != ReputationTiles::NONE) {
        slot.rep_value = tile();
        ++hidden_changes;
      }
    }
    if (s.players[p].eliminated) {
      const int bonus = (s.players[p].bonus_tiles & kBonusRepTile) != 0;  // a third of them again
      s.eliminated_score_breakdowns[p].reputation_vp += 3;
      s.eliminated_score_breakdowns[p].discovery_vp += bonus;
      s.eliminated_score_breakdowns[p].total_vp += 3 + bonus;
    }
  }
  for (auto& t : s.reputation_tiles) t = tile();
  std::shuffle(s.discovery_bag.begin(), s.discovery_bag.end(), rng);
  std::shuffle(s.tech_bag.begin(), s.tech_bag.end(), rng);
  for (int q = -GALAXY_RADIUS; q <= GALAXY_RADIUS; ++q) {
    for (int r = -GALAXY_RADIUS; r <= GALAXY_RADIUS; ++r) {
      Sector& sec = s.galaxy.at(q, r);
      if (sec.sector_id) sec.discovery_tile = static_cast<DiscoveryBit>(1ull << (1 + rng() % 30));
    }
  }
  // Swap which middle and outer tiles are still in the bag.
  const auto swap_hidden = [&](auto& bag, uint32_t discard, SectorType ring) {
    const int bits = 8 * sizeof(bag);
    for (int from = 0; from < bits; ++from) {
      if (!(bag >> from & 1)) continue;
      for (int to = 0; to < bits; ++to) {
        const uint16_t id = ring_bit_to_sector_id(ring, to);
        if (id == 0 || (bag | discard) >> to & 1 || s.galaxy.FindSectorById(id)) continue;
        const ExploreState& es = s.explore_state;
        if (id == es.selected_sector_id || id == es.drawn_sector_ids[0] || id == es.drawn_sector_ids[1]) continue;
        bag ^= (1u << from) | (1u << to);
        ++hidden_changes;
        return;
      }
    }
  };
  swap_hidden(s.sector_bag_middle, s.sector_discard_middle, SectorType::MIDDLE);
  swap_hidden(s.sector_bag_outer, s.sector_discard_outer, SectorType::OUTER);
  CombatState& cs = s.combat_state;
  if (cs.tile_select_player != viewer) {
    for (int i = 0; i < cs.drawn_tiles_size; ++i) cs.drawn_tiles[i] = tile();
  }
}

bool Same(const Encoding& a, const Encoding& b) {
  for (int t = 0; t < kTokenTypes; ++t) {
    if (a.token[t] != b.token[t]) {
      for (size_t i = 0; i < a.token[t].size() && i < b.token[t].size(); ++i) {
        if (a.token[t][i] != b.token[t][i]) {
          printf("differs: token type %d row %zu offset %zu\n", t, i / kTokenWidth[t], i % kTokenWidth[t]);
          break;
        }
      }
      return false;
    }
  }
  if (a.move != b.move || a.pairs.size() != b.pairs.size() || a.moves.size() != b.moves.size()) return false;
  return !std::memcmp(a.pairs.data(), b.pairs.data(), a.pairs.size() * sizeof(Pair)) &&
         !std::memcmp(a.moves.data(), b.moves.data(), a.moves.size() * sizeof(Move));
}

// Viewer k sees what viewer 0 sees, with seats rotated by k.
void CheckRotation(const Encoding& a, const Encoding& b, int k) {
  int offset[kTokenTypes], n = 0;
  for (int t = 0; t < kTokenTypes; ++t) {
    SPIEL_CHECK_EQ(a.count[t], b.count[t]);
    offset[t] = n;
    n += a.count[t];
  }
  const auto row_in_a = [&](int t, int i) {
    if (t == kPlayer) return (i + k) % seats_in_game;
    if (t == kBlueprint && i < 4 * seats_in_game) return ((i / 4 + k) % seats_in_game) * 4 + i % 4;
    return i;
  };
  const auto token_in_a = [&](int token) {
    if (token == 255) return 255;
    int t = kTokenTypes - 1;
    while (offset[t] > token || !a.count[t]) --t;
    return offset[t] + row_in_a(t, token - offset[t]);
  };
  const std::vector<int> seats[kTokenTypes] = {  // offsets of per-seat blocks
      {kGActor, kGExPlayer, kGActiveOwner, kGDipProposer, kGDipPartner, kGUpkeepPlayer,
       kGCbAttacker, kGCbDefender, kGCbPending, kGCbRepPlayer, kGCbInfluencePlayer,
       kGCbDiscoveryPlayer, kGMinorPending},
      {kPAmbassadorFrom},
      {kHOwner, kHPinned, kHExplore, kHReachable, kHTravel, kHHome, kHPulsarUser, kHPulsarUsed, kHExploreGen},
      {kSOwner},
      {kBOwner},
      {kTPrice, kTBuyable, kTOwned}};
  for (int t = 0; t < kTokenTypes; ++t) {
    const int w = kTokenWidth[t];
    for (int i = 0; i < b.count[t]; ++i) {
      std::vector<float> x(a.token[t].begin() + row_in_a(t, i) * w, a.token[t].begin() + (row_in_a(t, i) + 1) * w);
      std::vector<float> y(b.token[t].begin() + i * w, b.token[t].begin() + (i + 1) * w);
      for (int base : seats[t]) {
        const std::vector<float> old(y.begin() + base, y.begin() + base + seats_in_game);
        for (int r = 0; r < seats_in_game; ++r) y[base + (r + k) % seats_in_game] = old[r];
      }
      std::vector<std::pair<int, int>> mine;  // viewer-only or viewer-relative by design
      if (t == kGlobal) {
        const std::vector<float> old(y.begin() + kGDeclined, y.begin() + kGDeclined + kPlayers * kPlayers);
        for (int a = 0; a < seats_in_game; ++a) {
          for (int b = 0; b < seats_in_game; ++b) {
            y[kGDeclined + (a + k) % seats_in_game * kPlayers + (b + k) % seats_in_game] = old[a * kPlayers + b];
          }
        }
        mine = {{kGCbRepDrawn, 4}, {kGRevealed, 31}};
      }
      if (t == kPlayer) mine = {{kPViewer, 1}, {kPRepValues, 4}, {kPVp, 1}, {kPVp + 4, 1}, {kPVp + 9, 1}, {kPDiplomacy, 9}};
      if (t == kHex) mine = {{kHRepDraw, 1}, {kHPopulate, 1}};
      if (t == kBlueprint) mine = {{kBHitViewer, 1}};
      for (auto [base, len] : mine) {
        for (int j = base; j < base + len; ++j) x[j] = y[j] = 0;
      }
      for (int j = 0; j < w; ++j) {
        if (x[j] != y[j]) {
          printf("rotation k=%d: token type %d row %d offset %d: %f vs %f\n", k, t, i, j, x[j], y[j]);
          std::abort();
        }
      }
    }
  }
  std::multiset<std::tuple<int, int, int>> pa, pb;
  for (const Pair& p : a.pairs) pa.insert({p.from, p.to, p.relation});
  for (const Pair& p : b.pairs) pb.insert({token_in_a(p.from), token_in_a(p.to), p.relation});
  SPIEL_CHECK_TRUE(pa == pb);
  for (size_t i = 0; i < a.moves.size(); ++i) {
    SPIEL_CHECK_EQ(a.moves[i].kind, b.moves[i].kind);
    for (int j = 0; j < 3; ++j) SPIEL_CHECK_EQ(a.moves[i].token[j], token_in_a(b.moves[i].token[j]));
  }
}

// The state after an action, ignoring what makes pieces interchangeable.
nlohmann::json Outcome(const open_spiel::State& state, Action action) {
  auto next = state.Clone();
  next->ApplyAction(action);
  const auto& es = static_cast<const EclipseState&>(*next);
  ::State s = es.RawState();
  std::vector<std::tuple<int, int, int, int, int, int, int>> units;
  const bool moving = s.move_state.phase != ::MoveState::Phase::inactive;
  std::map<std::pair<int, int>, uint32_t> first;  // (sector, owner): earliest ship
  for (size_t i = 0; i < s.unit_registry.size(); ++i) {
    const Unit& u = s.unit_registry[i];
    units.push_back({u.player_id, static_cast<int>(u.type), u.sector_id, u.damage,
                     moving && s.move_state.active_unit_idx == i, moving && s.move_state.warp_unit_idx == i,
                     s.black_hole_unit == i});
    if (!s.galaxy.FindSectorById(u.sector_id)) continue;  // entry order of the destroyed is moot
    const auto [at, fresh] = first.emplace(std::make_pair(u.sector_id, u.player_id), u.arrival_order);
    if (!fresh) at->second = std::min(at->second, u.arrival_order);
  }
  std::vector<std::tuple<int, uint32_t, int>> entries;
  for (const auto& [key, order] : first) entries.push_back({key.first, order, key.second});
  std::sort(entries.begin(), entries.end());
  std::vector<std::pair<int, int>> entry_order;
  std::sort(units.begin(), units.end());
  s.unit_registry.clear();
  s.move_state.active_unit_idx = s.move_state.warp_unit_idx = 0;  // stale outside a Move
  if (s.black_hole_unit != 255) s.black_hole_unit = 0;
  for (const auto& [sector, order, owner] : entries) entry_order.push_back({sector, owner});
  s.next_arrival_order = 0;
  for (auto& p : s.players) {
    for (auto& bp : p.blueprints) std::sort(bp.slots, bp.slots + bp.capacity);
    // Reputation slots of one kind with equal contents are interchangeable.
    std::sort(p.reputation_track.begin(), p.reputation_track.end(), [](const auto& a, const auto& b) {
      return nlohmann::json(a).dump() < nlohmann::json(b).dump();
    });
  }
  for (int q = -GALAXY_RADIUS; q <= GALAXY_RADIUS; ++q) {
    for (int r = -GALAXY_RADIUS; r <= GALAXY_RADIUS; ++r) {
      Sector& sec = s.galaxy.at(q, r);
      const SectorDefinition* def = get_sector_definition(sec.sector_id);
      if (!def) continue;
      int cubes[8] = {};
      for (size_t k = 0; k < def->slots.size(); ++k) cubes[static_cast<int>(def->slots[k].type)] += sec.occupied_slots_mask >> k & 1;
      sec.occupied_slots_mask &= 1 << def->slots.size();  // the Orbital stays
      for (size_t k = 0; k < def->slots.size(); ++k) {
        if (cubes[static_cast<int>(def->slots[k].type)]-- > 0) sec.occupied_slots_mask |= 1 << k;
      }
    }
  }
  nlohmann::json out = s;
  out["pending_event"] = static_cast<int>(es.pending_random_event());
  out["units"] = units;
  out["entry_order"] = entry_order;
  return out;
}

long interchangeable = 0;
std::map<int, long> real_collisions;
void CheckDistinct(const open_spiel::State& state, int viewer, const std::vector<Action>& legal, const Encoding& e) {
  std::map<std::string, Action> seen;
  std::set<int> done;  // one successor comparison per kind per position
  for (size_t i = 0; i < legal.size(); ++i) {
    auto [it, fresh] = seen.emplace(MoveKey(e, i), legal[i]);
    if (fresh) continue;
    if (done.insert(e.moves[i].kind).second && Outcome(state, legal[i]) != Outcome(state, it->second)) {
      if (!real_collisions[e.moves[i].kind]++) {
        printf("collision kind %d: %s | %s\n%s\n", e.moves[i].kind,
               state.ActionToString(viewer, it->second).c_str(),
               state.ActionToString(viewer, legal[i]).c_str(),
               nlohmann::json::diff(Outcome(state, it->second), Outcome(state, legal[i])).dump().c_str());
      }
    } else {
      ++interchangeable;
    }
  }
}

// Decisions that play rarely reaches, set up on top of a main-Action position.
std::set<int> staged_kinds;
long split_targets = 0;
void CheckStaged(const open_spiel::State& state, int viewer) {
  const auto& es = static_cast<const EclipseState&>(state);
  for (int stage = 0; stage < 5; ++stage) {
    ::State s = es.RawState();
    if (stage == 0) {
      s.players[viewer].pending_artifact_key_chunks = 1;
    } else if (stage == 1) {
      s.current_phase = RoundPhase::COMBAT;
      s.combat_state.phase = CombatState::Phase::repair;
    } else if (stage == 2) {
      s.diplomacy_state.phase = DiplomacyState::Phase::choose_rearrange;
      s.diplomacy_state.player_id = viewer;
      s.diplomacy_state.partner_id = (viewer + 1) % seats_in_game;
      s.diplomacy_state.rearrange_side = 0;
      for (auto& slot : s.players[viewer].reputation_track) {
        if (slot.kind == ReputationSlotKind::AMBASSADOR_OR_REP && !slot.holds_ambassador) {
          slot.rep_value = ReputationTiles::ONE;
          break;
        }
      }
    } else if (stage == 4) {  // a split Antimatter die
      uint16_t sector = 0;
      for (const Unit& u : s.unit_registry) {
        if (u.player_id != viewer && s.galaxy.FindSectorById(u.sector_id)) sector = u.sector_id;
      }
      s.current_phase = RoundPhase::COMBAT;
      s.players[viewer].researched_techs_military |= static_cast<uint64_t>(TechBit::ANTIMATTER_SPLITTER);
      CombatState& cs = s.combat_state;
      cs.phase = CombatState::Phase::engagement_firing;
      cs.active_sector_id = sector;
      cs.pending_target_group_player = viewer;
      cs.pending_die_count = 1;
      cs.pending_die_index = 0;
      cs.pending_die_colors[0] = static_cast<uint8_t>(DieColor::RED);
      cs.pending_die_values[0] = 6;
      cs.pending_split_damage = 3;
    } else {
      size_t unit = 0;
      while (unit < s.unit_registry.size() && s.unit_registry[unit].player_id != viewer) ++unit;
      if (unit == s.unit_registry.size()) continue;
      int portals = 0;
      for (int q = -GALAXY_RADIUS; q <= GALAXY_RADIUS; ++q) {
        for (int r = -GALAXY_RADIUS; r <= GALAXY_RADIUS; ++r) {
          Sector& sec = s.galaxy.at(q, r);
          if (sec.sector_id && (sec.sector_id == s.unit_registry[unit].sector_id || portals++ < 2)) {
            sec.player_warp_portal_vp = 1;
          }
        }
      }
      s.move_state.phase = ::MoveState::Phase::choose_warp_destination;
      s.move_state.player_id = viewer;
      s.move_state.activations_remaining = 1;
      s.move_state.warp_unit_idx = unit;
    }
    auto clone = state.Clone();
    auto& c = static_cast<EclipseState&>(*clone);
    c.RestoreFromSnapshot(SetupConfig{}, s, es.pending_random_event());
    if (c.CurrentPlayer() != viewer) continue;
    const auto legal = c.LegalActions();
    Encoding e;
    Encode(c, viewer, legal, &e);
    CheckShape(e, legal.size());
    CheckDistinct(c, viewer, legal, e);
    for (size_t i = 0; i < e.moves.size(); ++i) {
      staged_kinds.insert(e.moves[i].kind);
      if (stage == 4 && e.moves[i].kind == kMvDieTarget) {
        SPIEL_CHECK_EQ(e.move[i * kMoveWidth + kMDieDamage], 0.25f);
        ++split_targets;
      }
    }
  }
}

// The Supernova odds against every outcome of the engine's own roll.
int supernovas = 0;
void CheckSupernova(const open_spiel::State& state) {
  Encoding e;
  Encode(static_cast<const EclipseState&>(state), 0, {}, &e);
  float odds = -1;
  for (int h = 0; h < e.count[kHex]; ++h) {
    const float* f = e.token[kHex].data() + h * kHexW;
    if (f[kHRollPending] > 0) odds = f[kHExplodeOdds];
  }
  const auto exploded = [](const open_spiel::State& x) {
    int n = 0;
    const ::State& s = static_cast<const EclipseState&>(x).RawState();
    for (int q = -GALAXY_RADIUS; q <= GALAXY_RADIUS; ++q) {
      for (int r = -GALAXY_RADIUS; r <= GALAXY_RADIUS; ++r) n += s.galaxy.at(q, r).sector_id == 390;
    }
    return n;
  };
  int hits = 0;
  for (Action outcome : state.LegalActions()) {
    auto next = state.Clone();
    next->ApplyAction(outcome);
    hits += exploded(*next) > exploded(state);
  }
  SPIEL_CHECK_EQ(std::lround(odds * 36), hits);
  ++supernovas;
}

}  // namespace

int main(int argc, char** argv) {
  const double seconds = argc > 1 ? atof(argv[1]) : 30;
  double us = 0;
  long positions = 0, moves = 0, checked = 0;
  size_t most_moves = 0;
  std::set<int> kinds;
  std::vector<int> tokens, hexes;
  Encoding e, other;
  uint64_t script_rng = 11;
  const auto start = Clock::now();
  int g = 0;
  for (; std::chrono::duration<double>(Clock::now() - start).count() < seconds; ++g) {
    seats_in_game = 2 + g % 5;
    auto game = open_spiel::LoadGame("eclipse", {{"rng_seed", open_spiel::GameParameter(g + 1)},
                                                 {"players", open_spiel::GameParameter(seats_in_game)},
                                                 {"randomize_races", open_spiel::GameParameter(true)},
                                                 {"randomize_modules", open_spiel::GameParameter(true)}});
    auto state = game->NewInitialState();
    while (!state->IsTerminal()) {
      auto legal = state->LegalActions();
      const auto& es = static_cast<const EclipseState&>(*state);
      if (!state->IsChanceNode()) {
        const int viewer = state->CurrentPlayer();
        const auto t0 = Clock::now();
        Encode(es, viewer, legal, &e);
        us += std::chrono::duration<double, std::micro>(Clock::now() - t0).count();
        ++positions;
        moves += legal.size();
        most_moves = std::max(most_moves, legal.size());
        tokens.push_back(e.tokens());
        hexes.push_back(e.count[kHex]);
        CheckShape(e, legal.size());
        for (const Move& m : e.moves) kinds.insert(m.kind);

        CheckDistinct(*state, viewer, legal, e);
        // The encoder mirrors the Shrine Board; hold its prices to the engine's.
        for (size_t i = 0; i < legal.size(); ++i) {
          if (e.moves[i].kind != kMvShrine) continue;
          auto next = state->Clone();
          next->ApplyAction(legal[i]);
          const Resources a = es.RawState().players[viewer].resources;
          const Resources b = static_cast<EclipseState&>(*next).RawState().players[viewer].resources;
          const float* f = e.move.data() + i * kMoveWidth + kMCost;
          const int paid[3] = {a.gold - b.gold, a.science - b.science, a.materials - b.materials};
          int track = 0;
          while (f[track] == 0) ++track;
          if (paid[track] >= 0) SPIEL_CHECK_EQ(std::lround(f[track] * 8), paid[track]);
          break;
        }
        if (positions % 7 == 0) {
          ++checked;
          CheckAgainstEngine(es.RawState(), viewer, e);
          if (std::count(legal.begin(), legal.end(), action_pass) && std::count(legal.begin(), legal.end(), action_move)) {
            CheckStaged(*state, viewer);
          }
          ::State hidden = es.RawState();
          Scramble(hidden, viewer);
          auto clone = state->Clone();
          auto& c = static_cast<EclipseState&>(*clone);
          c.RestoreFromSnapshot(SetupConfig{}, hidden, es.pending_random_event());
          Encode(c, viewer, legal, &other);
          SPIEL_CHECK_TRUE(Same(e, other));
          Encode(es, 0, legal, &e);
          for (int k = 1; k < seats_in_game; ++k) {
            Encode(es, k, legal, &other);
            CheckRotation(e, other, k);
          }
        }
      }
      // Uniform play mostly goes bankrupt early; every other game passes reluctantly
      // and takes rare options (diplomacy, moves) eagerly to get further.
      if (es.pending_random_event() == EclipseState::PendingRandomEvent::supernova_roll) CheckSupernova(*state);
      // Every third game follows the scripted player, which gets further into them.
      Action pick = legal[rng() % legal.size()];
      if (g % 3 == 2 && !state->IsChanceNode()) {
        pick = ScriptedMove(static_cast<const EclipseState&>(*state), legal, &script_rng);
      } else if (g % 2 && !state->IsChanceNode()) {
        for (int tries = 0; tries < 3 && pick == action_pass; ++tries) pick = legal[rng() % legal.size()];
        for (Action a : legal) {
          const bool rare = a >= action_diplomacy_propose_start && a < action_diplomacy_propose_end;
          if ((rare || a == action_reaction_move) && rng() % 2) pick = a;
        }
      }
      state->ApplyAction(pick);
    }
  }
  std::sort(tokens.begin(), tokens.end());
  std::sort(hexes.begin(), hexes.end());
  printf("hex tokens median %d max %d\n", hexes[hexes.size() / 2], hexes.back());
  printf("staged-only move kinds:");
  for (int k : staged_kinds) {
    if (!kinds.count(k)) printf(" %d", k);
  }
  kinds.insert(staged_kinds.begin(), staged_kinds.end());
  printf("\nsplit-die targets checked %ld\nsupernova rolls checked %d\nnever seen move kinds:", split_targets, supernovas);
  for (int k = 0; k < kMoveKinds; ++k) {
    if (!kinds.count(k)) printf(" %d", k);
  }
  printf("\nreal collisions:");
  for (auto [kind, n] : real_collisions) printf(" kind %d x%ld", kind, n);
  SPIEL_CHECK_TRUE(real_collisions.empty());  // different consequences, different descriptions
  printf("\nOK games %d positions %ld checked %ld hidden-changes %d interchangeable %ld | "
         "encode %.2f us, moves %.1f (max %zu) | tokens min %d median %d p99 %d max %d\n",
         g, positions, checked, hidden_changes, interchangeable, us / positions,
         double(moves) / positions, most_moves, tokens.front(), tokens[tokens.size() / 2],
         tokens[tokens.size() * 99 / 100], tokens.back());
}
