// PruneMoves: drops options that are useless or identical in effect to an earlier one.
#include "az/encoding.h"
#include "open_spiel/games/eclipse/action_ids.h"
#include "open_spiel/games/eclipse/species.h"
#include "open_spiel/games/eclipse/systems/actions/diplomacy.h"
#include "open_spiel/games/eclipse/systems/actions/research.h"

namespace eclipse_az {
namespace {
using namespace open_spiel::eclipse;

constexpr int kShipSupply[] = {8, 4, 2, 4};  // by BuildType; see build.cpp
constexpr int kTrackLimit = 8;
constexpr int kUpgradeSpan = UPGRADE_SLOTS_PER_SHIP * UPGRADE_PART_COUNT;

// Cheapest price above `have` among the things this resource buys, 999 if none.
int NextMaterialsPrice(const ::State& s, const ::Player& p, int pid) {
  const bool can_act = p.available_influence_discs() > 0 ||
                       (s.build_state.phase != ::BuildState::Phase::inactive && s.build_state.player_id == pid);
  if (!can_act) return 999;
  int ships[4] = {0, 0, 0, 0};
  for (const Unit& u : s.unit_registry)
    if (u.player_id == pid && static_cast<int>(u.type) < 4) ++ships[static_cast<int>(u.type)];
  bool sector = false, no_orbital = false, no_monolith = false;
  for (const auto& column : s.galaxy.grid)
    for (const Sector& x : column)
      if (x.sector_id != 0 && x.owner_id == pid) {
        sector = true;
        no_orbital |= !x.orbital_built;
        no_monolith |= !x.monolith_built;
      }
  int best = 999;
  for (int t = 0; t < BUILD_TYPE_COUNT; ++t) {
    const BuildType type = static_cast<BuildType>(t);
    const bool possible =
        type == BuildType::ORBITAL    ? no_orbital && p.has_tech(TechBit::ORBITAL)
        : type == BuildType::MONOLITH ? no_monolith && p.has_tech(TechBit::MONOLITH)
                                      : sector && ships[t] < kShipSupply[t] &&
                                            (type != BuildType::STARBASE || p.has_tech(TechBit::STARBASE));
    if (!possible) continue;
    const int cost = calculate_build_cost(p, type);
    if (cost > p.resources.materials && cost < best) best = cost;
  }
  return best;
}

int NextSciencePrice(const ::State& s, const ::Player& p, int pid) {
  const bool can_act = p.available_influence_discs() > 0 ||
                       (s.research_state.phase != ::ResearchState::Phase::inactive && s.research_state.player_id == pid);
  if (!can_act) return 999;
  int best = 999;
  for (const TechDefinition& def : TECH_TABLE) {
    if (p.has_tech(def.bit) || s.get_tech_tray_count(def.bit) == 0) continue;
    const bool rare = def.category == TechCategory::RARE;
    for (int track = rare ? 0 : static_cast<int>(def.category); track < 3; ++track) {
      const TechCategory c = static_cast<TechCategory>(track);
      if (get_track_tile_count(p, c) < kTrackLimit) {
        const int cost = calculate_research_cost(p, def, c);
        if (cost > p.resources.science && cost < best) best = cost;
      }
      if (!rare) break;
    }
  }
  return best;
}

int NextMoneyPrice(const ::State& s, const ::Player& p) {
  int best = 999;
  if (!has_free_ambassador_slot(p)) return best;
  for (uint8_t ms : s.minor_species_pool) {
    const int cost = MINOR_SPECIES_TABLE[ms].cost;
    if (cost > p.resources.gold && cost < best) best = cost;
  }
  return best;
}

bool TradeHelps(const ::State& s, int pid, int conversion) {
  // Order of TradeConversion; resources are 0=money, 1=science, 2=materials.
  static constexpr int kTo[TRADE_CONVERSION_COUNT] = {1, 2, 0, 2, 0, 1};
  if (s.upkeep_state.step != UpkeepState::Step::inactive) return true;  // only money trades, only when broke
  const ::Player& p = s.players[pid];
  const int to = kTo[conversion];
  const int stock[3] = {p.resources.gold, p.resources.science, p.resources.materials};
  int reachable = stock[to];
  for (int r = 0; r < 3; ++r)
    if (r != to) reachable += stock[r] / p.trade_rate;
  const int price = to == 0   ? NextMoneyPrice(s, p)
                    : to == 1 ? NextSciencePrice(s, p, pid)
                              : NextMaterialsPrice(s, p, pid);
  return price <= reachable;
}

// Same owner, type, hex, damage and active status.
bool SameShip(const ::State& s, int a, int b) {
  const Unit& x = s.unit_registry[a];
  const Unit& y = s.unit_registry[b];
  const ::MoveState& ms = s.move_state;
  const auto active = [&](int u) { return ms.active_unit_idx == u && ms.steps_remaining > 0; };
  return x.player_id == y.player_id && x.type == y.type && x.sector_id == y.sector_id &&
         x.damage == y.damage && active(a) == active(b);
}

bool HasTwin(const ::State& s, int unit) {
  for (int v = 0; v < unit; ++v)
    if (SameShip(s, v, unit)) return true;
  return false;
}

bool SameSlot(const ReputationSlot& a, const ReputationSlot& b) {
  return a.kind == b.kind && a.holds_ambassador == b.holds_ambassador && a.rep_value == b.rep_value;
}

bool Useless(const ::State& s, int pid, Action a) {
  if (a >= action_trade_start && a < action_colony_ship_start)
    return !TradeHelps(s, pid, a - action_trade_start);

  if (a >= action_colony_ship_start && a < action_influence_start) {
    const int code = a - action_colony_ship_start;
    const HexCoord h = index_to_hex(code / COLONY_SHIP_CODES_PER_CELL);
    const int slot = code % COLONY_SHIP_CODES_PER_CELL / COLONY_SHIP_TRACKS;
    const Sector& sector = s.galaxy.at(h.q, h.r);
    const auto& slots = get_sector_definition(sector.sector_id)->slots;
    for (int i = 0; i < slot; ++i)
      if (slots[i].type == slots[slot].type && !((sector.occupied_slots_mask >> i) & 1)) return true;
    return false;
  }

  if (a >= action_upgrade_choice_start && a < action_upgrade_choice_start + UPGRADE_SHIP_COUNT * kUpgradeSpan) {
    const int code = a - action_upgrade_choice_start;
    const Blueprint& bp = s.players[pid].blueprints[code / kUpgradeSpan];
    const int slot = code % kUpgradeSpan / UPGRADE_PART_COUNT;
    if (bp.slots[slot] == static_cast<ShipPartId>(code % UPGRADE_PART_COUNT)) return true;
    for (int i = 0; i < slot; ++i)
      if (bp.slots[i] == bp.slots[slot]) return true;
    return false;
  }

  if (a >= action_move_choice_start && a < action_move_warp_start)
    return HasTwin(s, (a - action_move_choice_start) / MOVE_CODES_PER_UNIT);
  if (a >= action_combat_dice_target_start && a < action_combat_rep_select_start)
    return HasTwin(s, a - action_combat_dice_target_start);

  // Rotations that open the same edges are the same placement.
  if (a >= explore_rotation_start && a < explore_claim_yes) {
    const uint8_t mask = get_sector_definition(s.explore_state.selected_sector_id)->wormholes_mask;
    const int rotation = a - explore_rotation_start;
    for (int r = 0; r < rotation; ++r)
      if (rotate_edge_mask(mask, r) == rotate_edge_mask(mask, rotation)) return true;
    return false;
  }

  if (a >= action_combat_pop_target_start && a < action_combat_influence_yes) {
    const Sector& sector = *s.galaxy.FindSectorById(s.combat_state.pop_attack_sector_id);
    const auto& slots = get_sector_definition(sector.sector_id)->slots;
    const int slot = a - action_combat_pop_target_start;
    for (int i = 0; i < slot; ++i)
      if (((sector.occupied_slots_mask >> i) & 1) && slots[i].type == slots[slot].type) return true;
    return false;
  }

  if (a >= action_diplomacy_return_start && a < action_diplomacy_return_end) {
    const auto& track = s.players[pid].reputation_track;
    const int slot = (a - action_diplomacy_return_start) % 5;
    for (int i = 0; i < slot; ++i)
      if (SameSlot(track[i], track[slot])) return true;
    return false;
  }
  if (a >= action_diplomacy_swap_start && a < action_diplomacy_swap_end) {
    const auto& track = s.players[pid].reputation_track;
    const int code = (a - action_diplomacy_swap_start) % 20;
    return track[code / 5].rep_value == track[code % 5].rep_value;  // swaps nothing
  }
  return false;
}

}  // namespace

// A move step back to the hex just left is not pruned: MoveState keeps no previous hex.
void PruneMoves(const EclipseState& state, std::vector<Action>* legal) {
  if (legal->size() < 2 || state.IsChanceNode()) return;
  const ::State& s = state.RawState();
  const int pid = state.CurrentPlayer();
  size_t kept = 0;
  for (const Action a : *legal)
    if (!Useless(s, pid, a)) (*legal)[kept++] = a;
  if (kept > 0) legal->resize(kept);  // kept == 0 leaves the list untouched
}

}  // namespace eclipse_az
