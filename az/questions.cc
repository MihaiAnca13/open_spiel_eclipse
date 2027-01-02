// One-off study: scripted games -> encodings plus engine-derived answers to the
// questions a player asks, for questions.py.
//   questions --games N --out PREFIX [--seed S] [--threads T]
// Writes PREFIX.eclz (model.py's sample format), PREFIX.ans, PREFIX.games, PREFIX.json.
#include <immintrin.h>

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <map>
#include <mutex>
#include <set>
#include <sstream>
#include <string>
#include <thread>

#include "az/encode.h"
#include "az/search.h"
#include "open_spiel/games/eclipse/action_ids.h"
#include "open_spiel/games/eclipse/species.h"
#include "open_spiel/games/eclipse/systems/actions/bonus.h"
#include "open_spiel/games/eclipse/systems/actions/build.h"
#include "open_spiel/games/eclipse/systems/actions/diplomacy.h"
#include "open_spiel/games/eclipse/systems/actions/explore.h"
#include "open_spiel/games/eclipse/systems/actions/influence.h"
#include "open_spiel/games/eclipse/systems/actions/move.h"
#include "open_spiel/games/eclipse/systems/actions/research.h"
#include "open_spiel/games/eclipse/systems/actions/upgrade.h"
#include "open_spiel/games/eclipse/systems/scoring.h"
#include "open_spiel/games/eclipse/systems/upkeep.h"
#include "open_spiel/games/eclipse/warped_universe/adjacency.h"
#include "open_spiel/spiel.h"

// Engine functions that have no header.
namespace open_spiel::eclipse {
bool StartNextPairInActiveSector(::State& state);
int HullForPlayer(const ::State& state, uint8_t player_id, ShipType type);
void WeaponDicePerColor(const ::State& state, uint8_t attacker_id, ShipType type, bool missiles,
                        uint8_t (&dice_per_color)[5]);
bool DieHitsShield(const ::State& state, uint8_t attacker_id, ShipType attacker_type, uint8_t roll,
                   DieColor color, int shield);
int ShieldForPlayer(const ::State& state, uint8_t player_id, ShipType type);
int ReputationValueFor(ShipType t);
bool has_ambassador_from(const ::Player& player, uint8_t from_id);
bool sector_has_co_located_players(const ::State& state, uint8_t a, uint8_t b);
void ComputeLegalRetreatDestinations(const ::State& state, uint8_t retreating_player,
                                     std::array<uint16_t, 6>& out, uint8_t& out_size);
}  // namespace open_spiel::eclipse

using namespace eclipse_az;
using namespace open_spiel::eclipse;

namespace {

// ---- question registry and answer rows --------------------------------------
enum Type { kBool, kClass, kNum, kOdds };
enum Attach { kTok, kPairAt, kMove };
std::vector<int> counts;  // --players
thread_local int seats = 4;  // in this game

struct Question { std::string name; int type, attach; };
std::mutex registry_mutex;
std::vector<Question> registry;
std::map<std::string, int> registry_id;

struct Row { uint32_t sample; uint16_t q, a, b, pad; float v; };
static_assert(sizeof(Row) == 16);

struct Sheet {  // answers of one position
  std::vector<Row> rows;
  void Add(const std::string& name, Type type, Attach attach, int a, int b, float v) {
    if (a < 0 || b < 0) return;
    thread_local std::map<std::string, int> cache;
    auto it = cache.find(name);
    if (it == cache.end()) {
      std::lock_guard<std::mutex> lock(registry_mutex);
      auto [g, fresh] = registry_id.emplace(name, registry.size());
      if (fresh) registry.push_back({name, type, attach});
      it = cache.emplace(name, g->second).first;
    }
    rows.push_back({0, static_cast<uint16_t>(it->second), static_cast<uint16_t>(a), static_cast<uint16_t>(b), 0, v});
  }
  void Tok(const std::string& n, Type t, int a, float v) { Add(n, t, kTok, a, 0, v); }
  void Two(const std::string& n, Type t, int a, int b, float v) { Add(n, t, kPairAt, a, b, v); }
  void Mv(const std::string& n, Type t, int a, float v) { Add(n, t, kMove, a, 0, v); }
};

// ---- token lookup: which row is which object (identity only, never answers) ---
struct Tokens {
  int player0, hex0, ship0, bp0, tech0, nship;
  int hex_of_cell[GALAXY_CELL_COUNT];
  int tech_of[64];
  struct Group { int token, owner, type, damage, cell; };
  std::vector<Group> groups;

  Tokens(const Encoding& e, const ::State& s, int viewer) {
    player0 = e.count[kGlobal];
    hex0 = player0 + e.count[kPlayer];
    ship0 = hex0 + e.count[kHex];
    bp0 = ship0 + e.count[kShips];
    tech0 = bp0 + e.count[kBlueprint];
    std::fill(std::begin(hex_of_cell), std::end(hex_of_cell), -1);
    std::fill(std::begin(tech_of), std::end(tech_of), -1);
    std::vector<int> cell_of(e.count[kHex]);
    for (int i = 0; i < e.count[kHex]; ++i) {
      const float* f = e.token[kHex].data() + i * kHexW;
      const int q = std::lround(f[kHQ] * 4), r = std::lround(f[kHR] * 4);
      cell_of[i] = hex_to_index(q, r);
      // Nebula Subsectors b and c are drawn at their parent but live in grid corners.
      for (int part = 1; part <= 2; ++part)
        if (f[kHNebulaPart + part] > .5f) {
          const int side = s.galaxy.at(q, r).sector_id == 295 ? 1 : -1;
          cell_of[i] = hex_to_index(7 * side, (part == 1 ? 7 : 6) * side);
        }
      hex_of_cell[cell_of[i]] = hex0 + i;
    }
    std::vector<int> at(e.count[kShips], -1);
    for (const Pair& p : e.pairs)
      if (p.relation == kShipsAt) at[p.from - ship0] = cell_of[p.to - hex0];
    for (int i = 0; i < e.count[kShips]; ++i) {
      const float* f = e.token[kShips].data() + i * kShipsW;
      int rel = 0, type = 0;
      for (int k = 0; k < kRelW; ++k) if (f[kSOwner + k] > .5f) rel = k;
      for (int k = 0; k < kShipTypeW; ++k) if (f[kSType + k] > .5f) type = k;
      const int owner = rel == kPlayers ? NPC_PLAYER_ID : (viewer + rel) % seats;
      groups.push_back({ship0 + i, owner, type, static_cast<int>(std::lround(f[kSDamage] * 8)), at[i]});
    }
    for (int i = 0; i < e.count[kTech]; ++i) {
      const float* f = e.token[kTech].data() + i * kTechW;
      for (int k = 0; k < kTechIdW; ++k) if (f[kTId + k] > .5f) tech_of[k] = tech0 + i;
    }
  }
  int Player(int viewer, int id) const { return player0 + (id - viewer + seats) % seats; }
  int Blueprint(int viewer, int id, int type) const { return bp0 + (id - viewer + seats) % seats * 4 + type; }
  int Group(int owner, int type, int cell) const {
    for (const auto& g : groups)
      if (g.owner == owner && g.type == type && g.cell == cell) return g.token;
    return -1;
  }
};

// ---- helpers over the engine ------------------------------------------------
const Sector& At(const ::State& s, int cell) {
  const HexCoord c = index_to_hex(cell);
  return s.galaxy.at(c.q, c.r);
}
int CellOf(const ::State& s, uint16_t sector) {
  const HexCoord c = s.galaxy.FindSectorCoord(sector);
  return c.q == -128 ? -1 : hex_to_index(c.q, c.r);
}
int Rel(int viewer, int id) { return id == NPC_PLAYER_ID ? kPlayers : (id - viewer + seats) % seats; }

void AddTech(::State& s, int pid, const TechDefinition& d, int track) {
  ::Player& p = s.players[pid];
  uint64_t* mask[3] = {&p.researched_techs_military, &p.researched_techs_grid, &p.researched_techs_nano};
  *mask[track] |= static_cast<uint64_t>(d.bit);
}

// Fewest movement steps from `unit`'s sector to every sector, by the engine's
// own legal steps with the ship moved there (so pins and warps apply).
std::map<uint16_t, int> Reach(const ::State& real, int unit) {
  const int pid = real.unit_registry[unit].player_id;
  ::State s = real;
  s.move_state = MoveState{};
  s.move_state.phase = MoveState::Phase::choose_move;
  s.move_state.player_id = pid;
  s.move_state.activations_remaining = 10;
  std::map<uint16_t, int> dist{{s.unit_registry[unit].sector_id, 0}};
  std::vector<uint16_t> queue{s.unit_registry[unit].sector_id};
  for (size_t i = 0; i < queue.size(); ++i) {
    const uint16_t from = queue[i];
    s.unit_registry[unit].sector_id = from;
    const int cell = CellOf(s, from);
    if (cell < 0) continue;
    std::vector<uint16_t> to;
    for (const MoveStepOption& o : legal_move_steps(s, pid)) {
      if (o.unit_idx != unit) continue;
      if (o.direction == MOVE_WARP_DIRECTION) {
        s.move_state.phase = MoveState::Phase::choose_warp_destination;
        s.move_state.warp_unit_idx = unit;
        for (uint8_t c : legal_warp_destination_cells(s, pid)) to.push_back(At(s, c).sector_id);
        s.move_state.phase = MoveState::Phase::choose_move;
        s.move_state.warp_unit_idx = 255;
      } else {
        const auto [n, opposite] = GetAdjacency(s, index_to_hex(cell), o.direction);
        to.push_back(s.galaxy.at(n.q, n.r).sector_id);
      }
    }
    for (uint16_t t : to)
      if (dist.emplace(t, dist[from] + 1).second) queue.push_back(t);
  }
  return dist;
}

// ---- the questions ----------------------------------------------------------
void Ask(const EclipseState& state, const std::vector<Action>& legal, const Encoding& e, Rng* rng, Sheet* out) {
  const ::State& s = state.RawState();
  const int me = state.CurrentPlayer();
  const ::Player& my = s.players[me];
  const Tokens T(e, s, me);
  Sheet& q = *out;
  const int mine = T.Player(me, me);
  const auto legal_has = [&](Action a) { return std::find(legal.begin(), legal.end(), a) != legal.end(); };
  const auto scores = compute_all_player_scores(s);

  std::vector<int> placed;  // cells with a sector that have a token
  for (int c = 0; c < GALAXY_CELL_COUNT; ++c)
    if (At(s, c).sector_id && T.hex_of_cell[c] >= 0) placed.push_back(c);

  // 1 explore zones and from where, 8 wormhole generator
  std::set<int> zones;
  for (const HexCoord& h : legal_explore_zones(s, me)) zones.insert(hex_to_index(h.q, h.r));
  for (int c = 0; c < GALAXY_CELL_COUNT; ++c) {
    if (At(s, c).sector_id || T.hex_of_cell[c] < 0) continue;
    q.Tok("01_can_explore_hex", kBool, T.hex_of_cell[c], zones.count(c));
    const HexCoord here = index_to_hex(c);
    for (int d = 0; d < 6; ++d) {
      const auto [n, opposite] = GetAdjacency(s, here, d);
      if (!in_galaxy_bounds(n.q, n.r)) continue;
      const Sector& from = s.galaxy.at(n.q, n.r);
      const int fc = hex_to_index(n.q, n.r);
      if (!from.sector_id || T.hex_of_cell[fc] < 0) continue;
      const uint8_t edges = rotate_edge_mask(get_sector_definition(from.sector_id)->wormholes_mask, from.rotation);
      const bool ok = zones.count(c) && is_explore_anchor(s, me, from) &&
                      (my.has_wormhole_generator() || has_edge(edges, opposite));
      q.Two("01_explore_from", kBool, T.hex_of_cell[fc], T.hex_of_cell[c], ok);
    }
    // 3 tiles still drawable for this hex's ring
    const int dist = hex_distance(0, 0, here.q, here.r);
    const SectorType ring = s.options.hyperlanes ? static_cast<SectorType>(s.layout_kinds[c])
                            : dist <= 1 ? SectorType::INNER : dist == 2 ? SectorType::MIDDLE : SectorType::OUTER;
    uint32_t left = ring_bag_value(s, ring);
    if (ring == SectorType::MIDDLE ? s.sector_bag_middle : ring == SectorType::OUTER && s.sector_bag_outer) {
      left = 0;  // not yet seen: the bag itself is hidden
      const uint32_t discard = ring == SectorType::MIDDLE ? s.sector_discard_middle : s.sector_discard_outer;
      int exploded = 0, gone = 0;
      for (int cell : placed) exploded += At(s, cell).sector_id == 390;
      for (uint16_t id : {397, 398}) gone += CellOf(s, id) < 0;
      for (int b = 0; b < 32; ++b) {
        const uint16_t id = ring_bit_to_sector_id(ring, b);
        if (!id || (discard >> b & 1) || CellOf(s, id) >= 0) continue;
        const SectorFeature feature = get_sector_definition(id)->feature;
        if (feature != SectorFeature::NONE && !s.options.galactic_events) continue;
        if (feature == SectorFeature::SUPERNOVA && exploded == gone) continue;
        const auto& es = s.explore_state;
        if (es.phase != ExplorePhase::inactive &&
            (es.selected_sector_id == id || es.drawn_sector_ids[0] == id || es.drawn_sector_ids[1] == id))
          continue;
        left |= 1u << b;
      }
    }
    int count = 0, artifacts = 0, ancients = 0;
    for (int b = 0; b < 32; ++b) {
      if (!(left >> b & 1)) continue;
      const SectorDefinition* def = get_sector_definition(ring_bit_to_sector_id(ring, b));
      ++count;
      artifacts += def->has_artifact;
      ancients += def->starting_ancients > 0;
    }
    q.Tok("03_tiles_left_for_hex", kNum, T.hex_of_cell[c], count);
    q.Tok("03_artifact_tiles_left", kNum, T.hex_of_cell[c], artifacts);
    q.Tok("03_ancient_tiles_left", kNum, T.hex_of_cell[c], ancients);
  }
  {
    ::State c = s;
    c.players[me].researched_techs_nano |= static_cast<uint64_t>(TechBit::WORMHOLE_GENERATOR);
    int added = 0;
    for (const HexCoord& h : legal_explore_zones(c, me)) added += !zones.count(hex_to_index(h.q, h.r));
    if (!my.has_wormhole_generator()) q.Tok("08_zones_wormgen_adds", kNum, mine, added);
  }

  // 5 discoveries, 9 influence, 12 abandoning, 13 populate, 28 build (hex level)
  std::map<int, std::set<int>> populate;
  {
    ::State c = s;  // colony ships do not limit which planets qualify
    for (const ColonyPlacement& p : legal_colony_ship_placements(s, me)) populate[p.cell].insert(p.slot);
  }
  const InfluenceShipMap ships = BuildInfluenceShipMap(s, me);
  for (int c : placed) {
    const Sector& sec = At(s, c);
    const int h = T.hex_of_cell[c];
    if (sec.discovery_tile_present) {
      bool guarded = false;
      for (const Unit& u : s.unit_registry) guarded |= u.sector_id == sec.sector_id && u.player_id == NPC_PLAYER_ID;
      q.Tok("05_discovery_guarded", kBool, h, guarded);
    }
    if (sec.owner_id == 255) q.Tok("09_can_influence", kBool, h, can_influence_to_sector(s, me, c, &ships));
    if (sec.owner_id != me) continue;
    ::State after = s;
    std::vector<PendingReturn> back;
    abandon_sector(after, me, c, &back);
    const auto score = compute_all_player_scores(after)[me];
    int money = 0;
    for (const PendingReturn& r : back) money += r.type == PlanetType::MONEY || r.type == PlanetType::ADV_MONEY;
    q.Tok("12_abandon_vp_lost", kNum, h, scores[me].total_vp - score.total_vp);
    q.Tok("12_abandon_upkeep_saved", kNum, h, PlayerUpkeepCost(my) - PlayerUpkeepCost(after.players[me]));
    q.Tok("12_abandon_cubes_back", kNum, h, back.size());
    q.Tok("12_abandon_money_cubes", kNum, h, money);
    q.Tok("13_populatable_planets", kNum, h, populate[c].size());
    for (int type = 0; type < 4; ++type)
      q.Two("28_can_build_ship", kBool, T.Blueprint(me, me, type), h, can_build(s, me, static_cast<BuildType>(type), c));
    q.Tok("28_can_build_orbital", kBool, h, can_build(s, me, BuildType::ORBITAL, c));
  }

  // 6 activations to the centre, 29 pinned, 30 (below), 36 hits
  for (size_t i = 0; i < s.unit_registry.size(); ++i) {
    const Unit& u = s.unit_registry[i];
    const int cell = CellOf(s, u.sector_id);
    if (cell < 0) continue;
    const int token = T.Group(u.player_id, static_cast<int>(u.type), cell);
    q.Tok("36_hits_to_destroy", kNum, token, HullForPlayer(s, u.player_id, u.type) + 1 - u.damage);
    if (u.player_id == NPC_PLAYER_ID) continue;
    q.Tok(u.player_id == me ? "29_my_ship_pinned" : "29_rival_ship_pinned", kBool, token,
          !can_leave_sector(s, u.player_id, u.sector_id));
    const int drive = (static_cast<int>(u.type) < 4 ? s.players[u.player_id].blueprints[static_cast<int>(u.type)].total_stats.movement : 0);
    if (u.player_id == me && static_cast<int>(u.type) < 3) {
      const auto dist = Reach(s, i);
      const auto it = dist.find(1);
      const int act = it == dist.end() || (it->second && !drive) ? 5 : std::min(4, (it->second + drive - 1) / std::max(drive, 1));
      q.Tok("06_activations_to_centre", kClass, token, act);
    }
  }

  // 7 rivals that can reach my sectors with one Move (or Reaction) now
  for (int r = 0; r < seats; ++r) {
    const ::Player& p = s.players[r];
    if (r == me || p.eliminated) continue;
    int activations = SPECIES_TABLE[static_cast<size_t>(p.species_id)].activations.move +
                      p.has_tech(TechBit::IMPROVED_LOGISTICS);
    if (p.has_passed) activations = 1;
    if (!p.available_influence_discs()) activations = 0;
    std::set<uint16_t> reach;
    for (size_t i = 0; i < s.unit_registry.size(); ++i) {
      const Unit& u = s.unit_registry[i];
      if (u.player_id != r || static_cast<int>(u.type) >= 3 || CellOf(s, u.sector_id) < 0) continue;
      const int steps = activations * p.blueprints[static_cast<int>(u.type)].total_stats.movement;
      for (const auto& [sector, dist] : Reach(s, i))
        if (dist && dist <= steps) reach.insert(sector);
    }
    for (int c : placed)
      if (At(s, c).owner_id == me)
        q.Two("07_rival_can_reach", kBool, T.hex_of_cell[c], T.Player(me, r), reach.count(At(s, c).sector_id));
  }

  // 10 11 15 16 18 27 (my board)
  {
    ::State c = s;
    ::Player& p = c.players[me];
    p.disks_on_actions += 1;
    q.Tok("10_upkeep_one_more_action", kNum, mine, PlayerUpkeepCost(p));
    p = my;
    int more = 0;
    while (more < my.available_influence_discs()) {
      ++p.disks_on_actions;
      if (!IsPlayerSolvent(p)) break;
      ++more;
    }
    q.Tok("11_actions_affordable", kNum, mine, more);
    const char* track[3] = {"money", "science", "materials"};
    for (int t = 0; t < 3; ++t) {
      p = my;
      uint8_t* prod[3] = {&p.resources.gold_prod, &p.resources.science_prod, &p.resources.materials_prod};
      const int before[3] = {PlayerIncome(my), PlayerScienceProduction(my), PlayerMaterialsProduction(my)};
      if (*prod[t]) --*prod[t];
      const int now[3] = {PlayerIncome(p), PlayerScienceProduction(p), PlayerMaterialsProduction(p)};
      q.Tok(std::string("15_next_cube_adds_") + track[t], kNum, mine, now[t] - before[t]);
    }
    q.Tok("16_after_upkeep_money", kNum, mine, my.resources.gold + PlayerIncome(my) - PlayerUpkeepCost(my));
    q.Tok("16_after_upkeep_science", kNum, mine, my.resources.science + PlayerScienceProduction(my));
    q.Tok("16_after_upkeep_materials", kNum, mine, my.resources.materials + PlayerMaterialsProduction(my));
    int weapons = 0, drives = 0;
    for (ShipPartId id : my.parts_inventory) {
      const ShipPart& part = SHIP_PART_TABLE[static_cast<int>(id) - 1];
      weapons += part.die_color != DieColor::NONE && part.die_amount > 0;
      drives += part.added_movement > 0;
    }
    q.Tok("27_saved_parts", kNum, mine, my.parts_inventory.size());
    q.Tok("27_saved_weapon", kBool, mine, weapons > 0);
    q.Tok("27_saved_drive", kBool, mine, drives > 0);
  }

  // 17 20 21 22 23 24 25 (techs)
  for (int i = 0; i < static_cast<int>(TECH_TOTAL); ++i) {
    const TechDefinition& def = TECH_TABLE[i];
    const int token = T.tech_of[i];
    if (token < 0 || !s.get_tech_tray_count(def.bit)) continue;
    const bool rare = def.category == TechCategory::RARE;
    q.Tok("22_last_copy", kBool, token, s.get_tech_tray_count(def.bit) == 1);
    q.Tok("22_copies_unseen", kNum, token, std::count(s.tech_bag.begin(), s.tech_bag.end(), def.bit));
    const auto price = [&](const ::Player& p) {
      int best = 999;
      for (int t = 0; t < 3; ++t)
        if ((rare || static_cast<int>(def.category) == t) &&
            get_track_tile_count(p, static_cast<TechCategory>(t)) < kTechTrackSlots)
          best = std::min<int>(best, calculate_research_cost(p, def, static_cast<TechCategory>(t)));
      return best;
    };
    for (int r = 0; r < seats; ++r) {
      const ::Player& p = s.players[r];
      if (r == me || p.eliminated) continue;
      q.Two("21_rival_can_afford", kBool, token, T.Player(me, r), !p.has_tech(def.bit) && p.resources.science >= price(p));
    }
    if (my.has_tech(def.bit)) continue;
    const int cost = price(my);
    if (cost < 999) {
      q.Tok("20_tech_price", kNum, token, cost);
      ::State c = s;
      for (TradeConversion conv : {TradeConversion::GOLD_TO_SCIENCE, TradeConversion::MATERIALS_TO_SCIENCE})
        while (c.players[me].resources.science < cost && can_trade(c.players[me], conv)) execute_trade(c, me, conv);
      q.Tok("17_afford_tech_with_trade", kBool, token, c.players[me].resources.science >= cost);
    }
    if (rare) {
      const char* track[3] = {"mil", "grid", "nano"};
      for (int t = 0; t < 3; ++t) {
        if (get_track_tile_count(my, static_cast<TechCategory>(t)) >= kTechTrackSlots) continue;
        ::State c = s;
        AddTech(c, me, def, t);
        q.Tok(std::string("23_rare_price_") + track[t], kNum, token,
              calculate_research_cost(my, def, static_cast<TechCategory>(t)));
        q.Tok(std::string("23_rare_vp_") + track[t], kNum, token,
              compute_all_player_scores(c)[me].total_vp - scores[me].total_vp);
      }
    }
    ::State c = s;
    AddTech(c, me, def, rare ? 0 : static_cast<int>(def.category));
    if (def.bit == TechBit::ADVANCED_ECONOMY || def.bit == TechBit::ADVANCED_LABS ||
        def.bit == TechBit::ADVANCED_MINING || def.bit == TechBit::METASYNTHESIS) {
      std::map<int, int> before, after;
      ::State b = s;
      b.players[me].colony_ships_available = c.players[me].colony_ships_available = 9;
      std::set<std::pair<int, int>> old_slots, new_slots;
      for (const ColonyPlacement& p : legal_colony_ship_placements(b, me)) old_slots.insert({p.cell, p.slot});
      for (const ColonyPlacement& p : legal_colony_ship_placements(c, me))
        if (!old_slots.count({p.cell, p.slot})) new_slots.insert({p.cell, p.slot});
      q.Tok("24_planets_tech_opens", kNum, token, new_slots.size());
      for (int cell : placed) {
        if (At(s, cell).owner_id != me) continue;
        bool opens = false;
        for (const auto& slot : new_slots) opens |= slot.first == cell;
        q.Two("24_tech_opens_in_hex", kBool, token, T.hex_of_cell[cell], opens);
      }
    }
    for (const ShipPart& part : SHIP_PART_TABLE) {
      if (part.is_discovery || part.required_tech.tech != def.bit) continue;
      for (int type = 0; type < 4; ++type) {
        bool fits = false;
        for (int slot = 0; slot < c.players[me].blueprints[type].capacity; ++slot)
          fits |= can_upgrade(c, me, static_cast<ShipType>(type), slot, part.id);
        q.Two("25_tech_part_fits", kBool, token, T.Blueprint(me, me, type), fits);
      }
    }
  }
  for (int type = 0; type < 4; ++type) {
    ::State c = s;
    const int cost = calculate_build_cost(my, static_cast<BuildType>(type));
    for (TradeConversion conv : {TradeConversion::GOLD_TO_MATERIALS, TradeConversion::SCIENCE_TO_MATERIALS})
      while (c.players[me].resources.materials < cost && can_trade(c.players[me], conv)) execute_trade(c, me, conv);
    q.Tok("17_afford_ship_with_trade", kBool, T.Blueprint(me, me, type), c.players[me].resources.materials >= cost);
  }

  // 31 reactions left after passing
  if (legal_has(action_pass) && legal.size() > 1 && s.current_phase == RoundPhase::ACTION && !my.has_passed) {
    EclipseState c(state);
    c.MutableRawState().players[me].has_passed = true;
    const auto after = c.LegalActions();
    const auto has = [&](Action a) { return std::find(after.begin(), after.end(), a) != after.end(); };
    q.Tok("31_react_upgrade", kBool, mine, has(action_reaction_upgrade));
    q.Tok("31_react_build", kBool, mine, has(action_reaction_build));
    q.Tok("31_react_move", kBool, mine, has(action_reaction_move));
  }

  // 32 33 34 40 42: the battles that would be fought on this board
  std::vector<int> fights;  // cells
  {
    ::State c = s;
    c.current_phase = RoundPhase::COMBAT;
    c.combat_state.Reset();
    c.combat_state.phase = CombatState::Phase::determine_battles;
    CombatState& cs = c.combat_state;
    identify_combat_sectors(c, cs.battle_queue, cs.battle_queue_size);
    std::map<int, int> order;
    for (int i = 0; i < cs.battle_queue_size; ++i) order[CellOf(s, cs.battle_queue[i].sector_id)] = i + 1;
    for (int cell : placed) q.Tok("32_battle_order", kClass, T.hex_of_cell[cell], order.count(cell) ? order[cell] : 0);
    for (int i = 0; i < cs.battle_queue_size; ++i) {
      const int cell = CellOf(s, cs.battle_queue[i].sector_id);
      if (cell < 0 || T.hex_of_cell[cell] < 0) continue;
      const int h = T.hex_of_cell[cell];
      fights.push_back(cell);
      cs.current_battle_idx = i;
      cs.active_sector_id = cs.battle_queue[i].sector_id;
      if (!StartNextPairInActiveSector(c)) continue;
      const int att = cs.current_attacker_id, def = cs.current_defender_id;
      q.Tok("33_defender", kClass, h, Rel(me, def));
      q.Tok("33_first_attacker", kClass, h, Rel(me, att));
      int first = -1;
      bool armed = false;
      int rep = 1;
      for (int k = 0; k < cs.initiative_size; ++k) {
        const InitiativeGroup& g = cs.initiative_timeline[k];
        uint8_t dice[5];
        WeaponDicePerColor(c, g.player_id, g.type, true, dice);
        const bool missiles = dice[0] + dice[1] + dice[2] + dice[3] + dice[4] > 0;
        if (missiles && first < 0) first = g.player_id;
        armed |= missiles;
        WeaponDicePerColor(c, g.player_id, g.type, false, dice);
        armed |= dice[0] + dice[1] + dice[2] + dice[3] + dice[4] > 0;
        if (g.player_id != me) rep += ReputationValueFor(g.type) * g.alive_count;
      }
      if (first < 0 && cs.initiative_size) first = cs.initiative_timeline[0].player_id;
      if (first >= 0) q.Tok("34_shoots_first", kClass, h, Rel(me, first));
      if (att == me || def == me) q.Tok("40_tiles_if_i_wipe_them", kNum, h, std::min(rep, 5));
    }
  }

  // 35 roll needed
  {
    std::set<std::pair<int, int>> enemy;
    for (const Unit& u : s.unit_registry)
      if (u.player_id != me && CellOf(s, u.sector_id) >= 0) enemy.insert({u.player_id, static_cast<int>(u.type)});
    // NPC blueprint tokens follow the players', in type order among those present.
    std::map<int, int> npc;
    for (const auto& [o, t] : enemy)
      if (o == NPC_PLAYER_ID) npc.emplace(t, 0);
    for (const auto& g : T.groups)
      if (g.owner == NPC_PLAYER_ID) npc.emplace(g.type, 0);
    int k = 0;
    for (auto& [t, token] : npc) token = T.bp0 + 4 * seats + k++;
    for (const auto& [o, t] : enemy) {
      const int shield = ShieldForPlayer(s, o, static_cast<ShipType>(t));
      for (int type = 0; type < 4; ++type) {
        int need = 6;
        for (int roll = 6; roll >= 2; --roll)
          if (DieHitsShield(s, me, static_cast<ShipType>(type), roll, DieColor::YELLOW, shield)) need = roll;
        q.Two("35_roll_to_hit", kClass, T.Blueprint(me, me, type), o == NPC_PLAYER_ID ? npc[t] : T.Blueprint(me, o, t), need - 2);
      }
    }
  }

  // 39 retreat destinations
  for (const auto& g : T.groups) {
    if (g.owner != me || g.type >= 4 || g.cell < 0) continue;
    ::State c = s;
    c.combat_state.active_sector_id = At(s, g.cell).sector_id;
    std::array<uint16_t, 6> to;
    uint8_t n = 0;
    ComputeLegalRetreatDestinations(c, me, to, n);
    const HexCoord here = index_to_hex(g.cell);
    for (int d = 0; d < 6; ++d) {
      const auto [nb, opposite] = GetAdjacency(s, here, d);
      if (!in_galaxy_bounds(nb.q, nb.r)) continue;
      const int cell = hex_to_index(nb.q, nb.r);
      if (!At(s, cell).sector_id || T.hex_of_cell[cell] < 0) continue;
      q.Two("39_can_retreat_to", kBool, g.token, T.hex_of_cell[cell],
            std::find(to.begin(), to.begin() + n, At(s, cell).sector_id) != to.begin() + n);
    }
  }

  // 43 relations, 46 scores, 47 hidden reputation, 48 tie
  const int stored = my.resources.gold + my.resources.science + my.resources.materials;
  for (int r = 0; r < seats; ++r) {
    const int token = T.Player(me, r);
    const ::Player& p = s.players[r];
    const PlayerScoreBreakdown& v = scores[r];
    const int hidden = r == me ? 0 : v.reputation_vp;
    q.Tok("46_vp_sector", kNum, token, v.sector_vp);
    q.Tok("46_vp_monolith", kNum, token, v.monolith_vp);
    q.Tok("46_vp_discovery", kNum, token, v.discovery_vp);
    q.Tok("46_vp_tech_track", kNum, token, v.tech_track_vp);
    q.Tok("46_vp_ambassador", kNum, token, v.ambassador_vp);
    q.Tok("46_vp_traitor", kNum, token, v.traitor_vp);
    q.Tok("46_vp_species", kNum, token, v.species_vp);
    q.Tok("46_vp_minor", kNum, token, v.minor_species_vp);
    q.Tok("46_vp_visible_total", kNum, token, v.total_vp - hidden);
    if (r == me) continue;
    q.Tok("47_hidden_reputation", kNum, token, v.reputation_vp);
    q.Two("48_i_win_tie", kBool, mine, token, stored > p.resources.gold + p.resources.science + p.resources.materials);
    int why = 0;
    if (p.eliminated || seats < 4) why = 1;
    else if (my.traitor_held || p.traitor_held) why = 2;
    else if (!has_freeable_ambassador_slot(my) || !has_freeable_ambassador_slot(p)) why = 3;
    else if (!has_placeable_pop_cube(my) || !has_placeable_pop_cube(p)) why = 4;
    else if (has_ambassador_from(my, r) || has_ambassador_from(p, me)) why = 5;
    else if (!has_diplomacy_wormhole_connection(s, me, r)) why = 6;
    else if (sector_has_co_located_players(s, me, r)) why = 7;
    else if (s.diplomacy_declined_this_turn_mask >> (me * MAX_PLAYERS + r) & 1) why = 8;
    q.Tok("43_relations_or_why_not", kClass, token, why);
  }

  // 51 53 map shape: who borders whom, asked where the grid alone would not say
  const auto borders = [&](int from, int to) {
    for (int d = 0; d < 6; ++d) {
      const auto [n, opposite] = GetAdjacency(s, index_to_hex(from), d);
      if (in_galaxy_bounds(n.q, n.r) && hex_to_index(n.q, n.r) == to) return true;
    }
    return false;
  };
  const auto is_nebula = [&](int cell) {
    return get_sector_definition(At(s, cell).sector_id)->feature == SectorFeature::NEBULA;
  };
  for (int a : placed)
    for (int b : placed) {
      if (a == b) continue;
      const HexCoord ca = index_to_hex(a), cb = index_to_hex(b);
      const int apart = hex_distance(ca.q, ca.r, cb.q, cb.r);
      const bool linked = borders(a, b);
      // Unlinked pairs are kept at a rate that roughly balances the yes and no.
      if (s.options.hyperlanes && apart > 1 && !is_nebula(a) && !is_nebula(b) && (linked || rng->uniform() < 0.1f))
        q.Two("51_hyperlane_neighbour", kBool, T.hex_of_cell[a], T.hex_of_cell[b], linked);
      if (is_nebula(a) && (linked || rng->uniform() < 0.2f))
        q.Two("53_nebula_neighbour", kBool, T.hex_of_cell[a], T.hex_of_cell[b], linked);
    }

  // 52 supernova, 56 57 pulsar (rules restated: the engine keeps these private)
  for (int c : placed) {
    const Sector& sec = At(s, c);
    const int h = T.hex_of_cell[c];
    const SectorFeature feature = get_sector_definition(sec.sector_id)->feature;
    if (feature == SectorFeature::SUPERNOVA && !(s.supernova_checked >> (sec.sector_id - 397) & 1)) {
      int tech = 0;
      if (sec.owner_id < kPlayers)
        for (int t = 0; t < 3; ++t)
          tech = std::max<int>(tech, get_track_tile_count(s.players[sec.owner_id], static_cast<TechCategory>(t)));
      int explode = 0;
      for (int roll = 0; roll < 36; ++roll) {
        int total = tech;
        for (int die : {roll / 6 + 1, roll % 6 + 1}) total += die == 1 || die == 6 ? 0 : die;
        explode += total < s.current_round;
      }
      q.Tok("52_supernova_explodes", kOdds, h, explode / 36.0f);
    }
    if (feature == SectorFeature::PULSAR && sec.owner_id < kPlayers) {
      const int k = sec.sector_id - 393;
      const int blocked = s.pulsar_user[k] == sec.owner_id ? s.pulsar_action[k] : 1;
      q.Tok("56_pulsar_blocked_action", kClass, h, blocked);
      q.Tok("57_pulsar_still_usable", kBool, h, !(s.pulsar_used[k] >> sec.owner_id & 1));
    }
  }

  // 54 55 ships in a Black Hole
  if (s.options.galactic_events) {
    for (int r = 0; r < seats; ++r) {
      int swallowed = 0, first = 9;
      for (const Unit& u : s.unit_registry) {
        if (u.player_id != r || (u.sector_id != BLACK_HOLE_SECTOR && u.sector_id != BLACK_HOLE_BORDER_SECTOR)) continue;
        ++swallowed;
        first = std::min(first, std::max(0, u.return_round - s.current_round));
      }
      if (swallowed) q.Tok("54_black_hole_rounds_left", kNum, T.Player(me, r), first);
    }
    for (size_t i = 0; i < s.unit_registry.size(); ++i) {
      const Unit& u = s.unit_registry[i];
      if (u.player_id != me || (u.sector_id != BLACK_HOLE_SECTOR && u.sector_id != BLACK_HOLE_BORDER_SECTOR)) continue;
      EclipseState c(state);
      c.MutableRawState().black_hole_unit = i;  // the engine then offers its destinations
      const auto to = c.LegalActions();
      for (int cell : placed)
        q.Two("55_black_hole_can_return", kBool, T.player0, T.hex_of_cell[cell],
              std::find(to.begin(), to.end(), action_black_hole_start + cell) != to.end());
      break;
    }
    // The same for a ship that would come back now, since real ones are rare.
    for (uint16_t hole : {BLACK_HOLE_SECTOR, BLACK_HOLE_BORDER_SECTOR}) {
      if (s.unit_registry.empty()) break;
      EclipseState c(state);
      c.MutableRawState().unit_registry[0].sector_id = hole;
      c.MutableRawState().black_hole_unit = 0;
      const auto to = c.LegalActions();
      for (int cell : placed)
        q.Tok(hole == BLACK_HOLE_SECTOR ? "55_ring1_hole_leads_here" : "55_border_hole_leads_here", kBool, T.hex_of_cell[cell],
              std::find(to.begin(), to.end(), action_black_hole_start + cell) != to.end());
    }
  }

  // 58 59 how strong the neutral ships are at this game's AI type
  for (const auto& g : T.groups) {
    if (g.owner != NPC_PLAYER_ID) continue;
    int dice = 0;
    for (bool missiles : {false, true}) {
      uint8_t per[5];
      WeaponDicePerColor(s, NPC_PLAYER_ID, static_cast<ShipType>(g.type), missiles, per);
      dice += per[0] + per[1] + per[2] + per[3] + per[4];
    }
    q.Tok("58_npc_weapon_dice", kNum, g.token, dice);
    const NPCDifficulty level = g.type == static_cast<int>(ShipType::GCDS) ? s.gcds_difficulty
                                : g.type == static_cast<int>(ShipType::GUARDIAN) ? s.guardian_difficulty
                                                                                 : s.ancient_difficulty;
    const NPCType kind = g.type == static_cast<int>(ShipType::GCDS) ? NPCType::GCDS
                         : g.type == static_cast<int>(ShipType::GUARDIAN) ? NPCType::GUARDIAN : NPCType::ANCIENT;
    for (const NPC& npc : NPC_TABLE) {
      if (npc.type != kind || npc.difficulty != level) continue;
      for (int type = 0; type < 4; ++type)  // the neutral ship defends, so it wins ties
        q.Two("59_npc_shoots_before_my", kBool, T.Blueprint(me, me, type), g.token,
              npc.initiative >= my.blueprints[type].total_stats.initiative);
    }
  }

  // Move options: 2 rotations, 5 claim, 26 swaps, 30 pins, 44 traitor
  for (size_t i = 0; i < legal.size(); ++i) {
    const Action a = legal[i];
    if (a >= explore_rotation_start && a < explore_rotation_start + 6) {
      EclipseState c(state);
      c.ApplyAction(a);
      const ::State& n = c.RawState();
      const int cell = hex_to_index(s.explore_state.zone_q, s.explore_state.zone_r);
      const Sector& sec = At(n, cell);
      const uint8_t edges = rotate_edge_mask(get_sector_definition(sec.sector_id)->wormholes_mask, sec.rotation);
      int links = 0, own = 0, rival = 0;
      for (int d = 0; d < 6; ++d) {
        const auto [nb, opposite] = GetAdjacency(n, index_to_hex(cell), d);
        if (!in_galaxy_bounds(nb.q, nb.r)) continue;
        const Sector& other = n.galaxy.at(nb.q, nb.r);
        if (!other.sector_id || !has_edge(edges, d) ||
            !has_edge(rotate_edge_mask(get_sector_definition(other.sector_id)->wormholes_mask, other.rotation), opposite))
          continue;
        ++links;
        own += other.owner_id == me;
        rival += other.owner_id != me && other.owner_id != 255;
      }
      q.Mv("02_rotation_links", kNum, i, links);
      q.Mv("02_rotation_links_mine", kBool, i, own > 0);
      q.Mv("02_rotation_links_rival", kBool, i, rival > 0);
    } else if (a == explore_claim_yes) {
      EclipseState c(state);
      c.ApplyAction(a);
      q.Mv("05_claim_gives_discovery", kBool, i, c.RawState().explore_state.phase == ExplorePhase::discovery_reward);
    } else if (a >= action_upgrade_choice_start && a < action_upgrade_end) {
      EclipseState c(state);
      c.ApplyAction(a);
      const int ship = (a - action_upgrade_choice_start) / (UPGRADE_SLOTS_PER_SHIP * UPGRADE_PART_COUNT);
      const ShipStats& st = c.RawState().players[me].blueprints[ship].total_stats;
      q.Mv("26_initiative", kNum, i, st.initiative);
      q.Mv("26_computer", kNum, i, st.computer);
      q.Mv("26_shield", kNum, i, st.shield);
      q.Mv("26_hull", kNum, i, st.hull);
      q.Mv("26_drive", kNum, i, st.movement);
      q.Mv("26_energy", kNum, i, st.energy_net);
      int dice = 0;
      for (int k = 0; k < 5; ++k) dice += st.cannons[k] + st.missiles[k];
      q.Mv("26_dice", kNum, i, dice);
      const auto part = static_cast<ShipPartId>((a - action_upgrade_choice_start) % UPGRADE_PART_COUNT);
      if (s.options.community_parts && (part == ShipPartId::IMPROVED_HULL || part == ShipPartId::PHASE_SHIELD))
        q.Mv("60_community_initiative", kNum, i, st.initiative);
    } else if ((a >= action_move_choice_start && a < action_move_choice_start + MAX_MOVE_UNITS * MOVE_CODES_PER_UNIT &&
                (a - action_move_choice_start) % MOVE_CODES_PER_UNIT != MOVE_WARP_DIRECTION) ||
               (a >= action_move_warp_destination_start && a < action_upkeep_colony_done)) {
      const bool warp = a >= action_move_warp_destination_start;
      const int unit = warp ? s.move_state.warp_unit_idx : (a - action_move_choice_start) / MOVE_CODES_PER_UNIT;
      EclipseState c(state);
      c.ApplyAction(a);
      ::State n = c.RawState();
      const uint16_t dest = n.unit_registry[unit].sector_id;
      int pinned = 0;
      for (const Unit& u : s.unit_registry)
        if (u.sector_id == dest && u.player_id != me && u.player_id != NPC_PLAYER_ID)
          pinned += can_leave_sector(s, u.player_id, dest) && !can_leave_sector(n, u.player_id, dest);
      q.Mv("30_move_pins_ships", kNum, i, pinned);
      q.Mv("30_move_pins_someone", kBool, i, pinned > 0);
      const bool traitor = !my.traitor_held && (break_all_diplomacy_for(n, me) || n.players[me].traitor_held);
      q.Mv("44_move_makes_traitor", kBool, i, traitor);
    }
  }

  // 37 41 odds: play the combat phase out on clones
  const bool top = s.current_phase == RoundPhase::ACTION && legal_has(action_pass) && legal.size() > 1;
  if (fights.empty() || !(top || s.current_phase == RoundPhase::COMBAT)) return;
  std::vector<int> mine_fights;
  for (int cell : fights)
    for (const Unit& u : s.unit_registry)
      if (u.player_id == me && u.sector_id == At(s, cell).sector_id) { mine_fights.push_back(cell); break; }
  if (mine_fights.empty()) return;
  constexpr int kRuns = 32;
  std::vector<int> win(mine_fights.size());
  std::vector<Action> options;
  for (int run = 0; run < kRuns; ++run) {
    EclipseState c(state);
    if (top) {
      for (int p = 0; p < seats; ++p)
        if (p != me) c.MutableRawState().players[p].has_passed = true;
      c.ApplyAction(action_pass);
    }
    Advance(&c, rng, &options);
    for (int step = 0; step < 3000 && !options.empty() && c.RawState().current_phase == RoundPhase::COMBAT; ++step) {
      c.ApplyAction(ScriptedMove(c, options, &rng->s));
      Advance(&c, rng, &options);
    }
    const ::State& n = c.RawState();
    for (size_t k = 0; k < mine_fights.size(); ++k) {
      const Sector& sec = At(n, mine_fights[k]);
      bool me_there = false, other = false;
      for (const Unit& u : n.unit_registry)
        if (u.sector_id == sec.sector_id) (u.player_id == me ? me_there : other) = true;
      win[k] += me_there && !other;
    }
  }
  for (size_t k = 0; k < mine_fights.size(); ++k) {
    const int cell = mine_fights[k];
    q.Tok("37_i_win_battle", kOdds, T.hex_of_cell[cell], win[k] / float(kRuns));
  }
}

// ---- files ------------------------------------------------------------------
template <typename T>
void Append(std::string* b, const T* data, size_t n) { b->append(reinterpret_cast<const char*>(data), n * sizeof(T)); }

struct Columns {  // as selfplay.cc
  int n = 0;
  std::string count, pairs, moves, token[kTokenTypes], pair, move, move_x, policy, value, vp;
  std::vector<Row> answers;
  std::vector<uint32_t> game;

  static void Half(std::string* b, const std::vector<float>& x, size_t n) {
    for (size_t i = 0; i < n; ++i) { uint16_t h = _cvtss_sh(x[i], 0); Append(b, &h, 1); }
  }
  void Add(const Encoding& e, Sheet& sheet, Rng* rng, uint32_t game_id) {
    for (int c : e.count) { uint8_t x = c; Append(&count, &x, 1); }
    uint16_t np = e.pairs.size(), nm = e.moves.size();
    Append(&pairs, &np, 1);
    Append(&moves, &nm, 1);
    for (int t = 0; t < kTokenTypes; ++t) Half(&token[t], e.token[t], size_t(e.count[t]) * kTokenWidth[t]);
    Append(&pair, e.pairs.data(), np);
    Append(&move, e.moves.data(), nm);
    Half(&move_x, e.move, size_t(nm) * kMoveWidth);
    const std::vector<float> zero(nm, 0.f);
    Append(&policy, zero.data(), nm);
    // At most 8 answers per question per position, picked at random.
    std::shuffle(sheet.rows.begin(), sheet.rows.end(), *rng);
    std::map<int, int> used;
    for (Row r : sheet.rows) {
      if (++used[r.q] > 8) continue;
      r.sample = n;
      answers.push_back(r);
    }
    game.push_back(game_id);
    ++n;
  }
};

void Play(uint64_t seed, uint32_t game_id, Columns* out) {
  seats = counts[game_id % counts.size()];
  auto game = open_spiel::LoadGame("eclipse", {{"rng_seed", open_spiel::GameParameter(static_cast<int>(seed & 0x7fffffff))},
                                               {"players", open_spiel::GameParameter(seats)},
                                               {"randomize_races", open_spiel::GameParameter(true)},
                                               {"randomize_modules", open_spiel::GameParameter(true)}});
  EclipseState s(game);
  Rng rng(seed + 77);
  std::vector<Action> legal;
  std::vector<int> movers;
  Encoding e;
  Sheet sheet;
  const uint32_t first_sample = out->n;
  Advance(&s, &rng, &legal);
  for (int step = 0; step < 20000 && !legal.empty(); ++step) {
    const ::State& raw = s.RawState();
    const int me = s.CurrentPlayer();
    float rate = 0.05f;
    if (raw.current_phase == RoundPhase::COMBAT) rate = 0.3f;
    else if (raw.explore_state.phase == ExplorePhase::choose_rotation ||
             raw.explore_state.phase == ExplorePhase::claim_control) rate = 0.25f;
    else if (raw.move_state.phase != MoveState::Phase::inactive ||
             raw.upgrade_state.phase != UpgradeState::Phase::inactive) rate = 0.15f;
    if (rng.uniform() < rate) {
      Encode(s, me, legal, &e);
      sheet.rows.clear();
      Ask(s, legal, e, &rng, &sheet);
      out->Add(e, sheet, &rng, game_id);
      movers.push_back(me);
    }
    const Action a = rng.uniform() < 0.15f ? legal[rng.below(legal.size())] : ScriptedMove(s, legal, &rng.s);
    s.ApplyAction(a);
    Advance(&s, &rng, &legal);
  }
  // 50 who wins: final shares, viewer first
  const Shares won = Outcome(s);
  Sheet last;
  last.Tok("50_i_win_share", kOdds, 0, 0);  // registers the question
  const uint16_t id = last.rows[0].q;
  for (size_t n = 0; n < movers.size(); ++n) {
    const int mover = movers[n];
    for (int i = 0; i < seats; ++i)  // token 0 is global, then players, viewer first
      out->answers.push_back({first_sample + static_cast<uint32_t>(n), id, static_cast<uint16_t>(1 + i), 0, 0,
                              static_cast<float>(won[(mover + i) % seats])});
  }
  for (int mover : movers) {
    float value[kPlayers] = {}, vp[kPlayers] = {};
    for (int i = 0; i < seats; ++i) value[i] = won[(mover + i) % seats];
    Append(&out->value, value, kPlayers);
    Append(&out->vp, vp, kPlayers);
  }
}

}  // namespace

int main(int argc, char** argv) {
  std::string prefix;
  int games = 0, threads = 10;
  uint64_t seed = 1;
  for (int i = 1; i + 1 < argc; i += 2) {
    const std::string k = argv[i], v = argv[i + 1];
    if (k == "--games") games = std::stoi(v);
    else if (k == "--out") prefix = v;
    else if (k == "--seed") seed = std::stoull(v);
    else if (k == "--threads") threads = std::stoi(v);
    else if (k == "--players") {
      std::stringstream list(v);
      for (std::string n; std::getline(list, n, ',');) counts.push_back(std::stoi(n));
    }
  }
  if (counts.empty()) counts = {4};
  if (games <= 0 || prefix.empty()) {
    fprintf(stderr, "questions --games N --out PREFIX [--seed S] [--threads T] [--players 4]\n");
    return 2;
  }
  std::vector<Columns> parts(games);
  std::atomic<int> job{0};
  std::vector<std::thread> pool;
  for (int t = 0; t < threads; ++t)
    pool.emplace_back([&] {
      for (int i; (i = job++) < games;) Play(seed + i, i, &parts[i]);
    });
  for (auto& t : pool) t.join();

  Columns all;
  std::string answers, ids;
  int rows = 0;
  for (Columns& c : parts) {
    for (Row& r : c.answers) r.sample += all.n;
    Append(&answers, c.answers.data(), c.answers.size());
    Append(&ids, c.game.data(), c.game.size());
    rows += c.answers.size();
    all.n += c.n;
    all.count += c.count; all.pairs += c.pairs; all.moves += c.moves;
    for (int t = 0; t < kTokenTypes; ++t) all.token[t] += c.token[t];
    all.pair += c.pair; all.move += c.move; all.move_x += c.move_x;
    all.policy += c.policy; all.value += c.value; all.vp += c.vp;
    c = Columns();
  }
  std::string head = "ECLZ";
  const int32_t version = 1, n = all.n;
  Append(&head, &version, 1);
  Append(&head, &n, 1);
  Append(&head, kTokenWidth, kTokenTypes);
  Append(&head, &kMoveWidth, 1);
  Append(&head, &kMoveKinds, 1);
  std::ofstream f(prefix + ".eclz", std::ios::binary);
  f << head << all.count << all.pairs << all.moves;
  for (const auto& t : all.token) f << t;
  f << all.pair << all.move << all.move_x << all.policy << all.value << all.vp;
  std::ofstream(prefix + ".ans", std::ios::binary) << answers;
  std::ofstream(prefix + ".games", std::ios::binary) << ids;
  std::ofstream meta(prefix + ".json");
  meta << "[";
  for (size_t i = 0; i < registry.size(); ++i)
    meta << (i ? ",\n" : "") << "{\"name\": \"" << registry[i].name << "\", \"type\": " << registry[i].type
         << ", \"attach\": " << registry[i].attach << "}";
  meta << "]\n";
  printf("games %d, samples %d, answers %d, questions %zu\n", games, all.n, rows, registry.size());
  return f && meta ? 0 : 1;
}
