// Every option gets a rule-of-thumb score; a softmax of the scores is the prior, and ScriptedMove samples it.
#include <algorithm>
#include <cmath>

#include "az/encoding.h"
#include "open_spiel/games/eclipse/action_ids.h"
#include "open_spiel/games/eclipse/species.h"
#include "open_spiel/games/eclipse/systems/actions/influence.h"
#include "open_spiel/games/eclipse/systems/actions/research.h"
#include "open_spiel/games/eclipse/systems/actions/upgrade.h"
#include "open_spiel/games/eclipse/systems/upkeep.h"
#include "open_spiel/games/eclipse/warped_universe/adjacency.h"

namespace eclipse_az {
namespace {
using namespace open_spiel::eclipse;

constexpr double kTopHeat = 3;        // softmax temperature at the main decision
constexpr double kHeat = 0.3;         // ... and inside an action
constexpr double kMinExponent = -20;  // keeps every prior above zero
constexpr double kNever = -50;        // below passing (0)
constexpr double kWinMargin = 0.9;    // attack only with this strength ratio
constexpr double kHopeless = 0.25;    // retreat below this ratio
constexpr double kMinUpgrade = 0.2;   // smallest blueprint gain worth an activation
constexpr double kStepCost = 3;       // target value lost per hex of distance
constexpr int kLastRound = 8;
constexpr int kEnoughSectors = 9;
constexpr int kEnoughShips = 8;
constexpr int kUpgradeSpan = UPGRADE_SLOTS_PER_SHIP * UPGRADE_PART_COUNT;

// Worth of each tech, in TECH_TABLE order.
constexpr int kTechValue[] = {
    3, 2, 8, 6, 6, 4, 6, 7,                          // military
    4, 6, 7, 7, 7, 4, 7, 8,                          // grid
    3, 5, 4, 8, 6, 10, 4, 4,                         // nano
    3, 5, 2, 2, 5, 4, 2, 5, 1, 3, 4, 6, 2, 2, 4, 3,  // rare
};

struct Fleet {
  float power = 0, hp = 0;
  void Add(const Fleet& o) { power += o.power, hp += o.hp; }
  float strength() const { return power * hp; }
};

Fleet ShipFleet(const ::State& s, const Unit& u) {
  static constexpr float kDie[] = {1, 2, 3, 4, 0.7f};
  float dice = 0;
  int computer, shield, hull;
  const int type = static_cast<int>(u.type);
  if (type < 4) {
    const ShipStats& st = s.players[u.player_id].blueprints[type].total_stats;
    for (int c = 0; c < 5; ++c) dice += kDie[c] * (st.cannons[c] + 1.5f * st.missiles[c]);
    computer = st.computer, shield = st.shield, hull = st.hull;
  } else {
    const NPCDifficulty d = u.type == ShipType::GCDS       ? s.gcds_difficulty
                            : u.type == ShipType::GUARDIAN ? s.guardian_difficulty
                                                           : s.ancient_difficulty;
    const int base = u.type == ShipType::GCDS ? 0 : u.type == ShipType::GUARDIAN ? 3 : 6;  // NPC_TABLE rows
    const NPC& npc = NPC_TABLE[base + static_cast<int>(d)];
    if (npc.cannon != DieColor::NONE) dice += kDie[static_cast<int>(npc.cannon)] * npc.cannon_amount;
    if (npc.missile != DieColor::NONE) dice += 1.5f * kDie[static_cast<int>(npc.missile)] * npc.missile_amount;
    computer = npc.computer, shield = npc.shield, hull = npc.hull;
  }
  return {dice * (1 + std::min(computer, 4)) / 6, std::max(0, hull + 1 - u.damage) * (1 + 0.3f * shield)};
}

bool Partner(const ::Player& me, int other) {
  for (const ReputationSlot& slot : me.reputation_track)
    if (slot.holds_ambassador && slot.ambassador_from == other) return true;
  return false;
}

// Ships per hex, built only for decisions that look at the map.
struct Board {
  Fleet mine[GALAXY_CELL_COUNT], foe[GALAXY_CELL_COUNT];
  uint8_t cells[GALAXY_CELL_COUNT];
  int size = 0;

  Board(const ::State& s, int pid) {
    for (int c = 0; c < GALAXY_CELL_COUNT; ++c) {
      const HexCoord h = index_to_hex(c);
      if (s.galaxy.at(h.q, h.r).sector_id != 0) cells[size++] = c;
    }
    for (const Unit& u : s.unit_registry) {
      const HexCoord h = s.galaxy.FindSectorCoord(u.sector_id);
      if (h.q == -128) continue;
      (u.player_id == pid ? mine : foe)[hex_to_index(h.q, h.r)].Add(ShipFleet(s, u));
    }
  }
};

// How much ships of `group`, now on `from`, want to be on `cell`.
double Target(const ::State& s, const Board& b, int pid, const Fleet& group, int from, int cell) {
  const HexCoord h = index_to_hex(cell);
  const Sector& x = s.galaxy.at(h.q, h.r);
  const double centre = x.sector_id == 1 ? 15 + 2 * s.current_round : 0;
  const double loot = x.discovery_tile_present ? 8 : 0;
  if (b.foe[cell].strength() > 0) {
    Fleet total = group;
    if (cell != from) total.Add(b.mine[cell]);
    if (total.strength() < kWinMargin * b.foe[cell].strength()) return -30;
    if (x.owner_id != 255 && x.owner_id != pid && Partner(s.players[pid], x.owner_id)) return -5;
    return 20 + 5 * x.points + centre + loot;
  }
  if (x.owner_id == pid) return 0;
  if (x.owner_id != 255) return Partner(s.players[pid], x.owner_id) ? -5 : 8 + 3 * x.points;
  if (cell != from && b.mine[cell].power > 0) return 0;  // already being claimed
  return 2 + x.points + centre + loot;
}

double Potential(const ::State& s, const Board& b, int pid, int from, int at) {
  const HexCoord a = index_to_hex(at);
  double best = 0;
  for (int i = 0; i < b.size; ++i) {
    const HexCoord h = index_to_hex(b.cells[i]);
    const double d = kStepCost * hex_distance(a.q, a.r, h.q, h.r);
    const double v = Target(s, b, pid, b.mine[from], from, b.cells[i]);
    if (b.cells[i] == at && v < 0) return v;
    best = std::max(best, v - d);
  }
  return best;
}

// Neighbouring hex reachable through a wormhole, or -1.
int Step(const ::State& s, int cell, int direction) {
  const HexCoord from = index_to_hex(cell);
  const auto [to, back] = GetAdjacency(s, from, direction);
  if (!in_galaxy_bounds(to.q, to.r)) return -1;
  const Sector& a = s.galaxy.at(from.q, from.r);
  const Sector& b = s.galaxy.at(to.q, to.r);
  if (b.sector_id == 0) return -1;
  const bool mine = has_edge(rotate_edge_mask(get_sector_definition(a.sector_id)->wormholes_mask, a.rotation), direction);
  const bool theirs = has_edge(rotate_edge_mask(get_sector_definition(b.sector_id)->wormholes_mask, b.rotation), back);
  const bool generator = s.players[s.current_player].has_tech(TechBit::WORMHOLE_GENERATOR);
  if (generator ? !(mine || theirs) : !(mine && theirs)) return -1;
  return hex_to_index(to.q, to.r);
}

int UnitCell(const ::State& s, int unit) {
  const HexCoord h = s.galaxy.FindSectorCoord(s.unit_registry[unit].sector_id);
  return h.q == -128 ? -1 : hex_to_index(h.q, h.r);
}

double Value(const Blueprint& bp, int ship) {
  const ShipStats& st = bp.total_stats;
  if (st.energy_net < 0 || (ship != static_cast<int>(ShipType::STARBASE) && st.movement == 0)) return -100;
  static constexpr float kDie[] = {1, 2, 3, 4, 0.7f};
  float dice = 0;
  for (int c = 0; c < 5; ++c) dice += kDie[c] * (st.cannons[c] + st.missiles[c]);
  return (0.3 + dice * (1 + std::min<int>(st.computer, 4)) / 6.0) * (st.hull + 1) * (1 + 0.25 * st.shield) +
         0.1 * st.initiative + 0.2 * std::min<int>(st.movement, 3);
}

struct Script {
  const ::State& s;
  const int pid;
  const ::Player& me;

  // Money left after upkeep with `discs` more discs out. Trading counts half until the last round.
  int Spare(int discs, int science = 0, int materials = 0) const {
    const int penalty = SPECIES_TABLE[static_cast<size_t>(me.species_id)].starting_disk_penalty;
    const int out = std::max(0, me.disks_on_actions + me.disks_on_reactions + me.disks_on_sectors + penalty -
                                    me.extra_influence_discs);
    const int trade = std::max(0, me.resources.science - science + me.resources.materials - materials) / me.trade_rate;
    return me.resources.gold + PlayerIncome(me) - INFLUENCE_UPKEEP_TABLE[std::min(out + discs, total_influence_discs)] +
           trade;
  }
  bool Affordable(int discs) const { return Spare(discs) >= 0; }
  bool MoneyShort() const { return Spare(2) < 4; }

  // Taking a cube off a track raises that production; prefer what is needed.
  double TrackNeed(int track) const {
    const int cubes[] = {me.resources.gold_prod, me.resources.science_prod, me.resources.materials_prod};
    return (track == 0 ? 10 : track == 1 ? 3 : 4) + 0.3 * cubes[track];
  }

  // Empty advanced planets of mine that the tech would let me fill.
  double Unlocked(TechBit bit) const {
    const PlanetType type = bit == TechBit::ADVANCED_ECONOMY  ? PlanetType::ADV_MONEY
                            : bit == TechBit::ADVANCED_LABS   ? PlanetType::ADV_SCIENCE
                            : bit == TechBit::ADVANCED_MINING ? PlanetType::ADV_MATERIALS
                                                              : PlanetType::ANY;
    if (type == PlanetType::ANY) return 0;
    int n = 0;
    for (const auto& column : s.galaxy.grid)
      for (const Sector& x : column) {
        if (x.sector_id == 0 || x.owner_id != pid) continue;
        const auto& slots = get_sector_definition(x.sector_id)->slots;
        for (size_t i = 0; i < slots.size(); ++i)
          n += slots[i].type == type && !((x.occupied_slots_mask >> i) & 1);
      }
    return (type == PlanetType::ADV_MONEY ? 6 : 3) * std::min(n, 2) - 3;
  }

  double TechScore(int index, int track) const {
    const TechDefinition& def = TECH_TABLE[index];
    const TechCategory c = static_cast<TechCategory>(track);
    return kTechValue[index] + Unlocked(def.bit) + get_track_tile_count(me, c) - 0.3 * calculate_research_cost(me, def, c);
  }

  double BestTech() const {
    double best = kNever;
    for (int i = 0; i < static_cast<int>(TECH_TOTAL); ++i) {
      const TechDefinition& def = TECH_TABLE[i];
      if (me.has_tech(def.bit) || s.get_tech_tray_count(def.bit) == 0) continue;
      const bool rare = def.category == TechCategory::RARE;
      for (int t = rare ? 0 : static_cast<int>(def.category); t < 3; ++t) {
        const TechCategory c = static_cast<TechCategory>(t);
        const int cost = calculate_research_cost(me, def, c);
        if (get_track_tile_count(me, c) < 8 && cost <= me.resources.science && Spare(1, cost) >= 0)
          best = std::max(best, TechScore(i, t));
        if (!rare) break;
      }
    }
    return best;
  }

  int Ships(int type) const {
    int n = 0;
    for (const Unit& u : s.unit_registry) n += u.player_id == pid && static_cast<int>(u.type) == type;
    return n;
  }

  double UpgradeGain(int ship, int slot, ShipPartId part) const {
    Blueprint bp = me.blueprints[ship];
    bp.slots[slot] = part;
    bp.recompute();
    const double weight = ship == static_cast<int>(ShipType::STARBASE) ? 0.3 : 0.5 + 0.3 * std::min(Ships(ship), 4);
    return weight * (Value(bp, ship) - Value(me.blueprints[ship], ship));
  }

  double BestUpgrade() const {
    ShipPartId parts[64];
    int n = 0;
    for (const ShipPart& p : SHIP_PART_TABLE)
      if (!p.is_discovery && (p.required_tech.tech == TechBit::NONE || me.has_tech(p.required_tech.tech)))
        parts[n++] = p.id;
    for (ShipPartId p : me.parts_inventory) parts[n++] = p;
    double best = 0;
    for (int ship = 0; ship < 3; ++ship)
      for (int slot = 0; slot < me.blueprints[ship].capacity; ++slot)
        for (int i = 0; i < n; ++i) best = std::max(best, UpgradeGain(ship, slot, parts[i]));
    return best;
  }

  double BuildValue(BuildType type) const {
    const bool crowded = Ships(0) + Ships(1) + Ships(2) >= kEnoughShips;
    switch (type) {
      case BuildType::INTERCEPTOR: return crowded ? 5 : Ships(0) < 3 ? 40 : 22;
      case BuildType::CRUISER:     return crowded ? 10 : 90;
      case BuildType::DREADNOUGHT: return crowded ? 15 : 55;
      case BuildType::STARBASE:    return 12;
      case BuildType::ORBITAL:     return MoneyShort() ? 40 : 15;
      case BuildType::MONOLITH:    return 65 + 3 * s.current_round;
    }
    return 0;
  }

  double BestBuild() const {
    double best = kNever;
    for (int t = 0; t < BUILD_TYPE_COUNT; ++t) {
      const BuildType type = static_cast<BuildType>(t);
      const int cost = calculate_build_cost(me, type);
      if (cost > me.resources.materials || Spare(1, 0, cost) < 0) continue;
      for (int c = 0; c < GALAXY_CELL_COUNT; ++c)
        if (can_build(s, pid, type, c)) {
          best = std::max(best, BuildValue(type));
          break;
        }
    }
    return best;
  }

  double BestMove() const {
    const Board b(s, pid);
    double best = 0;
    int seen = -1;  // last (cell, type) checked: identical ships share the answer
    for (int u = 0; u < static_cast<int>(s.unit_registry.size()); ++u) {
      const Unit& unit = s.unit_registry[u];
      const int type = static_cast<int>(unit.type);
      if (unit.player_id != pid || type > 2 || me.blueprints[type].total_stats.movement == 0) continue;
      const int from = UnitCell(s, u);
      if (from < 0 || from * 4 + type == seen || !can_leave_sector(s, pid, unit.sector_id)) continue;
      seen = from * 4 + type;
      double here = 0;
      bool known = false;
      for (int d = 0; d < 6; ++d) {
        const int to = Step(s, from, d);
        if (to < 0) continue;
        if (!known) here = Potential(s, b, pid, from, from), known = true;
        best = std::max(best, Potential(s, b, pid, from, to) - here);
      }
    }
    return best > 2 ? 70 + std::min(best, 50.0) : kNever;
  }

  double BestInfluence() const {
    const InfluenceShipMap ships = BuildInfluenceShipMap(s, pid);
    double best = kNever;
    for (int c = 0; c < GALAXY_CELL_COUNT; ++c) {
      const HexCoord h = index_to_hex(c);
      const Sector& x = s.galaxy.at(h.q, h.r);
      if (x.sector_id != 0 && x.owner_id == 255 && can_influence_to_sector(s, pid, c, &ships))
        best = std::max(best, 70.0 + 5 * x.points);
    }
    return best;
  }

  int Sectors() const {
    int n = 0;
    for (const auto& column : s.galaxy.grid)
      for (const Sector& x : column) n += x.sector_id != 0 && x.owner_id == pid;
    return n;
  }

  // Discovery reward (vs 2 VP): goods early, permanent things always.
  double RewardScore() const {
    const uint64_t bit = static_cast<uint64_t>(s.current_revealed_discovery);
    const auto in = [bit](DiscoveryBit first, DiscoveryBit last) {
      return bit >= static_cast<uint64_t>(first) && bit <= static_cast<uint64_t>(last);
    };
    if (in(DiscoveryBit::ANCIENT_MONOLITH, DiscoveryBit::ANCIENT_CRUISER)) return 10;
    if (in(DiscoveryBit::RESOURCES_3MONEY_3ANY, DiscoveryBit::RESOURCES_8_MONEY))
      return s.current_round < kLastRound - 1 ? 10 : 0;
    if (in(DiscoveryBit::PART_ANTIMATTER_MISSILE, DiscoveryBit::PART_RIFT_CONDUCTOR))
      return s.current_round < 6 ? 10 : 0;
    return 0;
  }

  double CombatRetreat() const {
    const CombatState& cs = s.combat_state;
    Fleet mine, foe;
    for (const Unit& u : s.unit_registry)
      if (u.sector_id == cs.active_sector_id) (u.player_id == pid ? mine : foe).Add(ShipFleet(s, u));
    return mine.strength() < kHopeless * foe.strength() ? 20 : -20;
  }

  double DieTarget(int unit) const {
    const CombatState& cs = s.combat_state;
    const Unit& t = s.unit_registry[unit];
    const int roll = cs.pending_die_values[cs.pending_die_index];
    const DieColor color = static_cast<DieColor>(cs.pending_die_colors[cs.pending_die_index]);
    const int type = static_cast<int>(t.type);
    int computer = 0, shield = 0, hull = 0;
    if (type < 4) {
      const ShipStats& st = s.players[t.player_id].blueprints[type].total_stats;
      shield = st.shield, hull = st.hull;
    } else {
      hull = static_cast<int>(ShipFleet(s, t).hp) - 1;
    }
    const int attacker = static_cast<int>(cs.pending_target_group_type);
    if (attacker < 4) computer = me.blueprints[attacker].total_stats.computer;
    const bool rift = color == DieColor::PURPLE;
    const int damage = rift ? RIFT_CANNON_FACES[roll - 1].damage : DIE_DAMAGE[static_cast<int>(color)];
    if (!rift && roll != 6 && (roll == 1 || roll + computer - shield < 6)) return -10;
    const int size = type == 0 ? 1 : type == 2 ? 3 : 2;
    const int left = hull + 1 - t.damage;
    return 10 + 5 * size - left + (damage >= left ? 50 : 0);
  }

  double Score(Action a) const {
    if (a == action_pass) return 0;
    const bool top = s.current_phase == RoundPhase::ACTION;
    const int round = s.current_round;

    if (a == action_research) {
      const double v = me.resources.materials >= 5 ? 0 : BestTech();
      return v > 0 ? 30 + 4 * v : kNever;
    }
    if (a == action_build || a == action_reaction_build) return BestBuild();
    if (a == action_explore)
      return !Affordable(2) ? kNever : Sectors() >= kEnoughSectors ? 15 : round <= 5 ? 80 : 70;
    if (a == action_influence_start) return Affordable(2) ? BestInfluence() : kNever;
    if (a == action_upgrade || a == action_reaction_upgrade) {
      const double g = Affordable(1) ? BestUpgrade() : 0;
      return g > kMinUpgrade ? 45 + 10 * std::min(g, 3.0) : kNever;
    }
    if (a == action_move || a == action_reaction_move) return Affordable(1) ? BestMove() : kNever;

    if (a == action_research_stop || a == action_build_stop || a == action_upgrade_stop ||
        a == action_move_stop || a == action_influence_stop)
      return 0;
    if (a >= action_research_standard_start && a < action_research_rare_start) {
      const int i = a - action_research_standard_start;
      return 10 + TechScore(i, static_cast<int>(TECH_TABLE[i].category));
    }
    if (a >= action_research_rare_start && a < action_build) {
      const int code = a - action_research_rare_start;
      return 10 + TechScore(TECH_TABLE_SIZE + code / 3, code % 3);
    }

    if (a == explore_stop) return Affordable(1) ? -10 : 100;
    if (a == explore_place) return 10;
    if (a == explore_discard || a == explore_claim_no || a == explore_skip_second) return 0;
    if (a == explore_draw_again) return 1;
    if (a == explore_claim_yes || a == action_combat_influence_yes) return Affordable(1) ? 20 : kNever;
    if (a == action_combat_influence_no) return 0;
    if (a == explore_discovery_reward || a == action_combat_discovery_reward) return RewardScore();
    if (a == explore_discovery_vp || a == action_combat_discovery_vp) return 5;
    if (a >= explore_select_tile_start && a < explore_draw_again)
      return 5 * get_sector_definition(s.explore_state.drawn_sector_ids[a - explore_select_tile_start])->points;
    if (a >= explore_rotation_start && a < explore_claim_yes) {
      // Count the wormholes this rotation lines up with, own sectors first.
      const ExploreState& es = s.explore_state;
      const uint8_t mask = rotate_edge_mask(get_sector_definition(es.selected_sector_id)->wormholes_mask,
                                            a - explore_rotation_start);
      double score = 0;
      for (int d = 0; d < 6; ++d) {
        if (!has_edge(mask, d)) continue;
        const auto [to, back] = GetAdjacency(s, {es.zone_q, es.zone_r}, d);
        if (!in_galaxy_bounds(to.q, to.r)) continue;
        const Sector& n = s.galaxy.at(to.q, to.r);
        if (n.sector_id == 0)
          score += 1;
        else if (has_edge(rotate_edge_mask(get_sector_definition(n.sector_id)->wormholes_mask, n.rotation), back))
          score += n.owner_id == pid ? 5 : 2;
      }
      return score;
    }
    if (a >= explore_zone_start && a < action_trade_start) {
      const HexCoord h = index_to_hex(a - explore_zone_start);
      return 40 - 4 * hex_distance(h.q, h.r, 0, 0);
    }

    if (a >= action_trade_start && a < action_colony_ship_start) {
      if (s.upkeep_state.step == UpkeepState::Step::inactive) return kNever;
      // Sell the fuller stock first.
      const int from = a - action_trade_start;
      return 100 + (from < 4 ? me.resources.science : me.resources.materials);
    }
    if (a >= action_colony_ship_start && a < action_influence_start)
      return 1000 + 5 * TrackNeed((a - action_colony_ship_start) % COLONY_SHIP_TRACKS);
    if (a == action_upkeep_colony_done) return 0;
    if (a == action_upkeep_pay_done) return 1000;

    if (a >= action_influence_to_cell_start && a < action_reclaim_from_cell_start) {
      const HexCoord h = index_to_hex(a - action_influence_to_cell_start);
      return Affordable(1) ? 10 + 5 * s.galaxy.at(h.q, h.r).points : kNever;
    }
    if (a >= action_reclaim_from_cell_start && a < action_choose_return_track_start) {
      const HexCoord h = index_to_hex(a - action_reclaim_from_cell_start);
      const Sector& x = s.galaxy.at(h.q, h.r);
      const double loss = 3 * x.points + 2 * __builtin_popcount(x.occupied_slots_mask);
      if (s.upkeep_state.step != UpkeepState::Step::inactive) return -loss;
      return Affordable(0) ? kNever : 5 - loss;
    }
    if (a >= action_choose_return_track_start && a < action_choose_return_track_start + 3)
      return -TrackNeed(a - action_choose_return_track_start);

    if (a >= action_build_choice_start && a < action_build_end) {
      const int code = a - action_build_choice_start;
      const HexCoord h = index_to_hex(code % GALAXY_CELL_COUNT);
      if (Spare(0, 0, calculate_build_cost(me, static_cast<BuildType>(code / GALAXY_CELL_COUNT))) < 0) return kNever;
      return BuildValue(static_cast<BuildType>(code / GALAXY_CELL_COUNT)) - hex_distance(h.q, h.r, 0, 0);
    }

    if (a >= action_upgrade_choice_start && a < action_upgrade_choice_start + UPGRADE_SHIP_COUNT * kUpgradeSpan) {
      const int code = a - action_upgrade_choice_start;
      const double g = UpgradeGain(code / kUpgradeSpan, code % kUpgradeSpan / UPGRADE_PART_COUNT,
                                   static_cast<ShipPartId>(code % UPGRADE_PART_COUNT));
      return g > kMinUpgrade ? 10 + 10 * g : kNever;
    }

    if (a >= action_move_choice_start && a < action_move_warp_start) {
      const int code = a - action_move_choice_start;
      const int unit = code / MOVE_CODES_PER_UNIT, direction = code % MOVE_CODES_PER_UNIT;
      if (direction == MOVE_WARP_DIRECTION) return -5;
      const int from = UnitCell(s, unit);
      const int to = from < 0 ? -1 : Step(s, from, direction);
      if (to < 0) return -5;  // jump drive, or a unit with no hex
      const Board b(s, pid);
      const double gain = Potential(s, b, pid, from, to) - Potential(s, b, pid, from, from);
      return gain > 0 ? 10 + gain : -10;
    }
    if (a >= action_move_warp_destination_start && a < action_upkeep_colony_done) {
      const Board b(s, pid);
      const int from = UnitCell(s, s.move_state.warp_unit_idx);
      return 1 + Potential(s, b, pid, from, a - action_move_warp_destination_start);
    }

    if (a == action_combat_attack || a == action_combat_continue) return 10;
    if (a >= action_combat_retreat_to_cell_start && a < action_combat_dice_target_start) return CombatRetreat();
    if (a >= action_combat_dice_target_start && a < action_combat_rep_select_start)
      return DieTarget(a - action_combat_dice_target_start);

    if (a >= action_diplomacy_propose_start && a < action_diplomacy_propose_end) return top ? 25 : kNever;
    if (a == action_diplomacy_accept) return 20;
    if (a == action_diplomacy_decline) return 0;
    if (a >= action_diplomacy_pick_track_start && a < action_diplomacy_pick_track_end)
      return TrackNeed((a - action_diplomacy_pick_track_start) % 3);
    if (a >= action_diplomacy_return_start && a < action_diplomacy_return_end)
      return -static_cast<int>(me.reputation_track[(a - action_diplomacy_return_start) % 5].rep_value);
    if (a >= action_diplomacy_swap_start && a < action_diplomacy_swap_end) {
      const int code = (a - action_diplomacy_swap_start) % 20;
      return me.reputation_track[code % 5].rep_value == ReputationTiles::NONE ? 10 : kNever;
    }
    if (a >= action_minor_species_start && a < action_minor_species_end) {
      const int cost = MINOR_SPECIES_TABLE[a - action_minor_species_start].cost;
      return Spare(1) >= cost ? 30 : kNever;
    }
    if (a >= action_minor_species_track_start && a < action_minor_species_track_end)
      return TrackNeed(a - action_minor_species_track_start);
    if (a >= action_artifact_key_track_start && a < action_artifact_key_track_end)
      return TrackNeed(a - action_artifact_key_track_start);
    return 0;  // ship order, bombardment targets, actions added later: any
  }
};

}  // namespace

void ScriptedPriors(const EclipseState& state, const std::vector<Action>& legal, std::vector<float>* priors) {
  priors->assign(legal.size(), 1.0f / legal.size());
  if (legal.size() < 2 || state.IsChanceNode()) return;
  const ::State& s = state.RawState();
  const int pid = state.CurrentPlayer();
  const Script script{s, pid, s.players[pid]};
  const double heat = std::binary_search(legal.begin(), legal.end(), action_pass) ? kTopHeat : kHeat;
  double best = -1e18;
  for (size_t i = 0; i < legal.size(); ++i) {
    (*priors)[i] = script.Score(legal[i]);
    best = std::max<double>(best, (*priors)[i]);
  }
  float sum = 0;
  for (float& p : *priors) sum += p = std::exp(std::max((p - best) / heat, kMinExponent));
  for (float& p : *priors) p /= sum;
}

Action ScriptedMove(const EclipseState& state, const std::vector<Action>& legal, uint64_t* rng) {
  thread_local std::vector<float> priors;
  ScriptedPriors(state, legal, &priors);
  // splitmix64, then walk the distribution.
  uint64_t z = (*rng += 0x9e3779b97f4a7c15ULL);
  z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
  z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
  double u = ((z ^ (z >> 31)) >> 11) * 0x1.0p-53;
  for (size_t i = 0; i < legal.size(); ++i)
    if ((u -= priors[i]) < 0) return legal[i];
  return legal.back();
}

}  // namespace eclipse_az
