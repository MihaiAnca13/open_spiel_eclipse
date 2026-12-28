//
// Combat Phase state machine implementation.
//
// Randomness model: combat is fully deterministic given the chance outcomes
// fed to it. Every weapon die is rolled by a PendingRandomEvent::combat_roll
// chance node (one node per die) and every reputation tile is drawn by a
// PendingRandomEvent::reputation_draw chance node. No std::mt19937 lives in
// this file, so cloned MCTS states share no hidden RNG and the search sees the
// true combat variance.
//

#include "combat.h"
#include "../state.h"
#include "open_spiel/games/eclipse/warped_universe/adjacency.h"
#include "../resources.h"
#include "../galaxy.h"
#include "../tech.h"
#include "../species.h"
#include "../dice.h"
#include <algorithm>
#include <tuple>

namespace open_spiel::eclipse {

// ---- helpers -----------------------------------------------------------

bool IsNPC(uint8_t p) { return p == NPC_PLAYER_ID; }

static bool IsDraco(const ::State& state, uint8_t player_id) {
    return player_id < state.players.size() &&
           state.players[player_id].species_id == Species::DESCENDANTS_OF_DRACO;
}

// Whether the sector's NPC ships are all Ancients (no Guardian or GCDS).
static bool OnlyAncients(const ::State& state, uint16_t sector_id) {
    for (const Unit& u : state.unit_registry) {
        if (u.sector_id == sector_id && u.player_id == NPC_PLAYER_ID &&
            u.type != ShipType::ANCIENT) {
            return false;
        }
    }
    return true;
}

// Counts alive ships of a (player, type) pair currently in the given sector.
uint8_t CountAliveInSector(const ::State& state, uint8_t player_id,
                           ShipType type, uint16_t sector_id) {
    uint8_t count = 0;
    for (const Unit& u : state.unit_registry) {
        if (u.player_id == player_id && u.type == type &&
            u.sector_id == sector_id) {
            ++count;
        }
    }
    return count;
}

uint8_t CountAliveInSectorAnyType(const ::State& state, uint8_t player_id,
                                  uint16_t sector_id) {
    uint8_t count = 0;
    for (const Unit& u : state.unit_registry) {
        if (u.player_id == player_id && u.sector_id == sector_id) {
            ++count;
        }
    }
    return count;
}

// Build a unique list of player_ids that have at least one ship in the given
// sector. Ancients and the Descendants of Draco coexist, so Ancients only take
// part when another faction is there to fight them.
std::vector<uint8_t> CollectSectorParticipants(const ::State& state,
                                               uint16_t sector_id) {
    std::vector<uint8_t> result;
    for (const Unit& u : state.unit_registry) {
        if (u.sector_id == sector_id) {
            if (std::find(result.begin(), result.end(), u.player_id) ==
                result.end()) {
                result.push_back(u.player_id);
            }
        }
    }
    bool fought = !OnlyAncients(state, sector_id);
    for (const Unit& u : state.unit_registry) {
        fought |= u.sector_id == sector_id && u.player_id != NPC_PLAYER_ID &&
                  !IsDraco(state, u.player_id);
    }
    if (!fought) {
        result.erase(std::remove(result.begin(), result.end(), NPC_PLAYER_ID),
                     result.end());
    }
    return result;
}

namespace {
// Resolve an NPC stat row for a (type, difficulty) lookup. Returns nullptr if
// no row matches.
const NPC* NpcRow(const ::State& state, ShipType type) {
    NPCType nt = (type == ShipType::GCDS)       ? NPCType::GCDS
               : (type == ShipType::GUARDIAN)   ? NPCType::GUARDIAN
                                                : NPCType::ANCIENT;
    NPCDifficulty diff = (nt == NPCType::GCDS)       ? state.gcds_difficulty
                       : (nt == NPCType::GUARDIAN)   ? state.guardian_difficulty
                                                     : state.ancient_difficulty;
    for (const NPC& row : NPC_TABLE) {
        if (row.type == nt && row.difficulty == diff) return &row;
    }
    return nullptr;
}
}  // namespace

int ComputerForPlayer(const ::State& state, uint8_t player_id, ShipType type) {
    if (player_id == NPC_PLAYER_ID) {
        const NPC* row = NpcRow(state, type);
        return row ? row->computer : 0;
    }
    return state.players[player_id]
        .blueprints[static_cast<size_t>(type)]
        .total_stats.computer;
}

int ShieldForPlayer(const ::State& state, uint8_t player_id, ShipType type) {
    if (player_id == NPC_PLAYER_ID) {
        const NPC* row = NpcRow(state, type);
        return row ? row->shield : 0;
    }
    return state.players[player_id]
        .blueprints[static_cast<size_t>(type)]
        .total_stats.shield;
}

int HullForPlayer(const ::State& state, uint8_t player_id, ShipType type) {
    if (player_id == NPC_PLAYER_ID) {
        const NPC* row = NpcRow(state, type);
        return row ? row->hull : 1;
    }
    return state.players[player_id]
        .blueprints[static_cast<size_t>(type)]
        .total_stats.hull;
}

int InitiativeForPlayer(const ::State& state, uint8_t player_id, ShipType type) {
    if (player_id == NPC_PLAYER_ID) {
        const NPC* row = NpcRow(state, type);
        return row ? row->initiative : 0;
    }
    return state.players[player_id]
        .blueprints[static_cast<size_t>(type)]
        .total_stats.initiative;
}

bool IsCurrentPairParticipant(const CombatState& cs, uint8_t player_id) {
    if (cs.current_attacker_id == kNoPlayer &&
        cs.current_defender_id == kNoPlayer) {
        return true;
    }
    return player_id == cs.current_attacker_id ||
           player_id == cs.current_defender_id;
}

bool IsEnemyInCurrentPair(const CombatState& cs, uint8_t attacker_id,
                          uint8_t target_id) {
    if (target_id == attacker_id) return false;
    if (cs.current_attacker_id == kNoPlayer &&
        cs.current_defender_id == kNoPlayer) {
        return true;
    }
    return IsCurrentPairParticipant(cs, attacker_id) &&
           IsCurrentPairParticipant(cs, target_id);
}

int DamageForDie(uint8_t roll, DieColor color) {
    if (color == DieColor::PURPLE) {
        return RIFT_CANNON_FACES[roll - 1].damage;
    }
    const int color_idx = static_cast<int>(color);
    if (color_idx >= 0 && color_idx < 4) return DIE_DAMAGE[color_idx];
    return 0;
}

int SelfDamageForDie(uint8_t roll, DieColor color) {
    if (color == DieColor::PURPLE) {
        return RIFT_CANNON_FACES[roll - 1].self_damage;
    }
    return 0;
}

// Whether a die hits a target with the given shield value.
//
// The Rift Cannon (purple) uses its own die faces: a face hits iff it shows
// target damage, completely ignoring Computers and Shields and the usual
// 6-always-hits / 1-always-misses rules. Every other die follows the standard
// rule: blank (1) always misses, burst (6) always hits, otherwise
// roll + computers - shields >= 6.
bool DieHitsShield(const ::State& state, uint8_t attacker_id,
                   ShipType attacker_type, uint8_t roll, DieColor color,
                   int shield) {
    if (color == DieColor::NONE) return false;
    if (color == DieColor::PURPLE) {
        return RIFT_CANNON_FACES[roll - 1].damage > 0;
    }
    if (roll == 1) return false;
    if (roll == 6) return true;
    const int computer = ComputerForPlayer(state, attacker_id, attacker_type);
    return roll + computer - shield >= 6;
}

bool DieHitsTarget(const ::State& state, uint8_t attacker_id,
                   ShipType attacker_type, uint8_t roll, DieColor color,
                   const Unit& target) {
    const int shield = (color == DieColor::PURPLE)
                           ? 0
                           : ShieldForPlayer(state, target.player_id,
                                             target.type);
    return DieHitsShield(state, attacker_id, attacker_type, roll, color, shield);
}

void RecordDestroyedShip(::State& state, uint8_t owner, ShipType type,
                         uint8_t destroyed_by) {
    DestroyedShipRecord rec{owner, type, 1, destroyed_by};
    if (owner < state.players.size() && type == ShipType::STARBASE &&
        state.players[owner].species_id == Species::EXILES) {
        Sector* sector = state.galaxy.FindSectorById(state.combat_state.active_sector_id);
        const SectorDefinition* def =
            sector ? get_sector_definition(sector->sector_id) : nullptr;
        if (def != nullptr) {
            sector->occupied_slots_mask &= static_cast<uint16_t>(~(1u << def->slots.size()));
            // Its owner picks the Money or Science track at cleanup.
            ++state.players[owner].graveyard_counts[0];
            ++state.players[owner].graveyard_orbital;
        }
    }
    CombatState& cs = state.combat_state;
    if (cs.destroyed_ships_size < kMaxDestroyedPerBattle) {
        cs.destroyed_ships[cs.destroyed_ships_size++] = rec;
    }
}

void ApplyDamageToUnit(::State& state, Unit& unit, int damage,
                       uint8_t destroyed_by) {
    if (damage <= 0) return;
    unit.damage = static_cast<uint8_t>(unit.damage + damage);
    if (unit.damage > HullForPlayer(state, unit.player_id, unit.type)) {
        RecordDestroyedShip(state, unit.player_id, unit.type, destroyed_by);
        unit.sector_id = kGraveyardSectorId;
    }
}

bool UnitHasMorphShield(const ::State& state, const Unit& unit) {
    if (unit.player_id >= state.players.size()) return false;
    const Blueprint& bp =
        state.players[unit.player_id].blueprints[static_cast<size_t>(unit.type)];
    for (uint8_t i = 0; i < bp.capacity; ++i) {
        if (bp.slots[i] == ShipPartId::MORPH_SHIELD) return true;
    }
    return false;
}

// Morph Shield (Discovery ship part): after each Combat Round is resolved,
// every still-alive ship of either side in the current engagement carrying
// one heals 1 damage, unconditionally. Scoped to the current attacker/
// defender pair, not the whole Sector -- a third player's ships still
// waiting their own pairing haven't had a Combat Round yet. Destroyed ships
// are already moved to the graveyard sector by ApplyDamageToUnit as damage
// lands, so a plain sector/owner scan already excludes them.
void HealMorphShieldsAfterRound(::State& state) {
    const CombatState& cs = state.combat_state;
    for (Unit& unit : state.unit_registry) {
        if (unit.sector_id != cs.active_sector_id) continue;
        if (unit.player_id != cs.current_attacker_id &&
            unit.player_id != cs.current_defender_id) {
            continue;
        }
        if (unit.damage == 0) continue;
        if (!UnitHasMorphShield(state, unit)) continue;
        --unit.damage;
    }
}

void WeaponDicePerColor(const ::State& state, uint8_t attacker_id,
                        ShipType type, bool missiles,
                        uint8_t (&dice_per_color)[5]);

// The bot's getRiftBackfireAllocation: a volley's backfire is pooled over the
// firing player's Rift-armed ships, destroying the costliest it can, then
// damaging the costliest. A ship lost this way is the opponent's kill.
void ApplyRiftBackfire(::State& state, uint8_t owner, uint16_t sector,
                       int damage) {
    if (damage <= 0) return;
    const CombatState& cs = state.combat_state;
    const uint8_t opponent = owner == cs.current_attacker_id
                                 ? cs.current_defender_id
                                 : cs.current_attacker_id;
    struct Entry { int cost, needed; size_t unit; };
    std::array<Entry, 128> entries;
    size_t size = 0;
    for (size_t i = 0; i < state.unit_registry.size(); ++i) {
        const Unit& u = state.unit_registry[i];
        if (u.player_id != owner || u.sector_id != sector) continue;
        uint8_t dice[5];
        WeaponDicePerColor(state, owner, u.type, /*missiles=*/false, dice);
        if (dice[static_cast<int>(DieColor::PURPLE)] == 0) continue;
        const int cost = u.type == ShipType::DREADNOUGHT ? 8
                         : u.type == ShipType::CRUISER   ? 5
                                                         : 3;
        entries[size++] = {cost, HullForPlayer(state, owner, u.type) + 1 - u.damage, i};
    }
    std::sort(entries.begin(), entries.begin() + size,
              [](const Entry& a, const Entry& b) {
                  return a.cost != b.cost ? a.cost > b.cost : a.needed < b.needed;
              });
    for (const bool finishing : {true, false}) {
        for (size_t i = 0; i < size; ++i) {
            Entry& e = entries[i];
            const int given = std::min(damage, e.needed);
            if (given <= 0 || (finishing && given < e.needed)) continue;
            ApplyDamageToUnit(state, state.unit_registry[e.unit], given, opponent);
            damage -= given;
            e.needed -= given;
        }
    }
}

bool IsLegalDieTarget(const ::State& state, uint8_t attacker_id,
                      size_t target_idx) {
    if (target_idx >= state.unit_registry.size()) return false;
    const Unit& target = state.unit_registry[target_idx];
    const CombatState& cs = state.combat_state;
    return target.sector_id == cs.active_sector_id &&
           IsEnemyInCurrentPair(cs, attacker_id, target.player_id);
}

uint8_t CountLegalTargets(const ::State& state, uint8_t attacker_id) {
    uint8_t n = 0;
    for (size_t i = 0; i < state.unit_registry.size(); ++i) {
        if (IsLegalDieTarget(state, attacker_id, i)) ++n;
    }
    return n;
}

uint8_t CountHittableTargets(const ::State& state, uint8_t attacker_id,
                             ShipType type, uint8_t roll, DieColor color) {
    uint8_t n = 0;
    for (size_t i = 0; i < state.unit_registry.size(); ++i) {
        if (!IsLegalDieTarget(state, attacker_id, i)) continue;
        if (DieHitsTarget(state, attacker_id, type, roll, color,
                          state.unit_registry[i])) {
            ++n;
        }
    }
    return n;
}

// Pick the best legal target the die would hit: prefer one this die can
// destroy, then larger ship types, then higher damage. This implements the
// non-player damage-assignment rule ("destroy your largest ships first; else
// inflict as much damage as possible, largest first") and is also used to
// auto-resolve player dice with no meaningful choice.
size_t ChooseBestTarget(const ::State& state, uint8_t attacker_id,
                        ShipType attacker_type, uint8_t roll, DieColor color) {
    size_t best_idx = SIZE_MAX;
    int best_score = -1;
    const int damage = DamageForDie(roll, color);
    for (size_t i = 0; i < state.unit_registry.size(); ++i) {
        if (!IsLegalDieTarget(state, attacker_id, i)) continue;
        const Unit& target = state.unit_registry[i];
        if (!DieHitsTarget(state, attacker_id, attacker_type, roll, color,
                           target)) {
            continue;
        }
        const int remaining_hull =
            HullForPlayer(state, target.player_id, target.type) - target.damage;
        const int score = (damage > remaining_hull ? 1000 : 0) +
                          static_cast<int>(target.type) * 10 + damage;
        if (score > best_score) {
            best_score = score;
            best_idx = i;
        }
    }
    return best_idx;
}

// Antimatter Splitter: each point of a red cannon die is assigned on its own.
bool DieSplits(const ::State& state) {
    const CombatState& cs = state.combat_state;
    const uint8_t attacker = cs.pending_target_group_player;
    return !cs.pending_dice_are_missiles && !cs.pending_dice_pop_attack &&
           attacker < state.players.size() &&
           cs.pending_die_index < cs.pending_die_count &&
           static_cast<DieColor>(cs.pending_die_colors[cs.pending_die_index]) ==
               kAntimatterDie &&
           state.players[attacker].has_tech(TechBit::ANTIMATTER_SPLITTER);
}

// Apply `damage` from a die to `target_idx` if the die hits it.
bool ApplyHitDamage(::State& state, uint8_t attacker_id, ShipType attacker_type,
                    uint8_t roll, DieColor color, size_t target_idx,
                    int damage) {
    if (!IsLegalDieTarget(state, attacker_id, target_idx)) return false;
    Unit& target = state.unit_registry[target_idx];
    if (damage <= 0 || !DieHitsTarget(state, attacker_id, attacker_type, roll,
                                      color, target)) {
        return false;
    }
    ApplyDamageToUnit(state, target, damage, attacker_id);
    return true;
}

namespace {
// The bot's getAIHitAllocation: NPC dice are allocated as one salvo, destroying
// as many of the costliest ships as possible, then damaging the costliest most.
// shortcut: ranks by printed cost, so faction discounts that swap two ship types
// are ignored; exhaustive search, fine for the few dice NPCs roll.
constexpr ShipType kByCost[4] = {ShipType::DREADNOUGHT, ShipType::CRUISER,
                                 ShipType::STARBASE, ShipType::INTERCEPTOR};

struct SalvoSearch {
    const ::State& state;
    std::array<int, 128> damage{};  // -1 once destroyed
    std::array<int, kMaxPendingDice> current{}, best{};
    std::array<int, 8> score{};  // destroyed per cost rank, then damage
    std::array<int, 8> best_score{};
    bool found = false;

    void Search(int die) {
        const CombatState& cs = state.combat_state;
        if (die == cs.pending_die_count) {
            std::array<int, 8> total = score;
            for (size_t i = 0; i < state.unit_registry.size(); ++i) {
                if (!IsLegalDieTarget(state, NPC_PLAYER_ID, i) || damage[i] < 0) continue;
                for (int rank = 0; rank < 4; ++rank) {
                    if (state.unit_registry[i].type == kByCost[rank]) total[4 + rank] += damage[i];
                }
            }
            if (!found || total > best_score) {
                found = true;
                best_score = total;
                best = current;
            }
            return;
        }
        const uint8_t face = cs.pending_die_values[die];
        const DieColor color = static_cast<DieColor>(cs.pending_die_colors[die]);
        const int dealt = DamageForDie(face, color);
        bool assigned = false;
        for (int rank = 0; rank < 4; ++rank) {
            // Identical ships are interchangeable: hit the most damaged one.
            int target = -1;
            for (size_t i = 0; i < state.unit_registry.size(); ++i) {
                const Unit& u = state.unit_registry[i];
                if (u.type != kByCost[rank] || damage[i] < 0 || dealt <= 0 ||
                    !IsLegalDieTarget(state, NPC_PLAYER_ID, i) ||
                    !DieHitsTarget(state, NPC_PLAYER_ID, cs.pending_target_group_type,
                                   face, color, u)) {
                    continue;
                }
                if (target < 0 || damage[i] > damage[target]) target = static_cast<int>(i);
            }
            if (target < 0) continue;
            assigned = true;
            const Unit& u = state.unit_registry[target];
            const int before = damage[target];
            const bool destroys = before + dealt > HullForPlayer(state, u.player_id, u.type);
            damage[target] = destroys ? -1 : before + dealt;
            score[rank] += destroys;
            current[die] = target;
            Search(die + 1);
            score[rank] -= destroys;
            damage[target] = before;
        }
        if (!assigned) {
            current[die] = -1;
            Search(die + 1);
        }
    }
};

void AllocateNpcSalvo(::State& state) {
    CombatState& cs = state.combat_state;
    SalvoSearch search{state};
    for (size_t i = 0; i < state.unit_registry.size(); ++i) {
        search.damage[i] = state.unit_registry[i].damage;
    }
    search.Search(0);
    for (uint8_t die = 0; die < cs.pending_die_count; ++die) {
        if (search.best[die] < 0) continue;
        ApplyHitDamage(state, NPC_PLAYER_ID, cs.pending_target_group_type,
                       cs.pending_die_values[die],
                       static_cast<DieColor>(cs.pending_die_colors[die]),
                       search.best[die],
                       DamageForDie(cs.pending_die_values[die],
                                    static_cast<DieColor>(cs.pending_die_colors[die])));
    }
}
}  // namespace

// Drain destroyed units out of the registry at the end of a battle.
void FlushDestroyedShips(::State& state) {
    FixedVector<Unit, 128> kept;
    for (const Unit& u : state.unit_registry) {
        if (u.sector_id == kGraveyardSectorId) continue;
        kept.push_back(u);
    }
    state.unit_registry = kept;
    state.combat_state.destroyed_ships_size = 0;
}

// Build the initiative timeline for the current battle. Excludes any group
// with zero alive ships in the active sector.
void RebuildInitiativeTimeline(::State& state) {
    CombatState& cs = state.combat_state;
    cs.initiative_size = 0;
    cs.initiative_idx = 0;
    const uint16_t sector = cs.active_sector_id;
    const uint8_t defender = cs.current_defender_id;

    std::array<std::pair<uint8_t, ShipType>, 32> seen;
    uint8_t seen_size = 0;
    for (const Unit& u : state.unit_registry) {
        if (u.sector_id != sector) continue;
        if (!IsCurrentPairParticipant(cs, u.player_id)) continue;
        bool found = false;
        for (uint8_t k = 0; k < seen_size; ++k) {
            if (seen[k].first == u.player_id && seen[k].second == u.type) {
                found = true;
                break;
            }
        }
        if (found) continue;
        if (seen_size < seen.size()) {
            seen[seen_size++] = {u.player_id, u.type};
        }
    }
    for (uint8_t k = 0; k < seen_size; ++k) {
        InitiativeGroup g{};
        g.player_id = seen[k].first;
        g.type = seen[k].second;
        g.is_npc = (g.player_id == NPC_PLAYER_ID);
        g.initiative = static_cast<int8_t>(std::min<int>(
            127, InitiativeForPlayer(state, g.player_id, g.type)));
        g.alive_count = CountAliveInSector(state, g.player_id, g.type, sector);
        g.destroyed_count = 0;
        g.destroyed = (g.alive_count == 0);
        g.retreating = false;
        if (cs.initiative_size < kMaxInitiativeGroups) {
            cs.initiative_timeline[cs.initiative_size++] = g;
        }
    }
    // Sort: higher initiative first; defender wins ties.
    std::sort(cs.initiative_timeline.begin(),
              cs.initiative_timeline.begin() + cs.initiative_size,
              [&](const InitiativeGroup& a, const InitiativeGroup& b) {
                  if (a.initiative != b.initiative) {
                      return a.initiative > b.initiative;
                  }
                  if (a.player_id == defender) return true;
                  if (b.player_id == defender) return false;
                  return a.player_id < b.player_id;
              });
}

uint8_t CountCurrentPairParticipantsWithShips(const ::State& state);
bool CompleteRetreatIfReady(::State& state, uint8_t player_id, ShipType type);
bool StartNextPairInActiveSector(::State& state);

// Whether any ship in the active sector still has a cannon to fire.
bool BattleHasCannons(const ::State& state) {
    for (const Unit& u : state.unit_registry) {
        if (u.sector_id != state.combat_state.active_sector_id) continue;
        if (u.player_id == NPC_PLAYER_ID) return true;
        for (auto dice : state.players[u.player_id].blueprints[static_cast<size_t>(u.type)]
                             .total_stats.cannons) {
            if (dice > 0) return true;
        }
    }
    return false;
}

// Move the initiative cursor past any group with zero alive ships. Returns
// true when a non-exhausted group is found at the cursor.
bool AdvanceToNextAliveGroup(::State& state) {
    CombatState& cs = state.combat_state;
    while (cs.initiative_idx < cs.initiative_size &&
           CountCurrentPairParticipantsWithShips(state) > 1) {
        InitiativeGroup& g = cs.initiative_timeline[cs.initiative_idx];
        g.alive_count = CountAliveInSector(state, g.player_id, g.type,
                                           cs.active_sector_id);
        if (g.alive_count > 0 &&
            CompleteRetreatIfReady(state, g.player_id, g.type)) {
            ++cs.initiative_idx;
            continue;
        }
        if (g.alive_count > 0) {
            cs.active_ship_type = g.type;
            return true;
        }
        ++cs.initiative_idx;
    }
    return false;
}

uint8_t CountParticipantsWithShips(const ::State& state, uint16_t sector_id) {
    std::array<uint8_t, kMaxParticipantsPerBattle> participants{};
    uint8_t size = 0;
    for (const Unit& u : state.unit_registry) {
        if (u.sector_id != sector_id) continue;
        bool seen = false;
        for (uint8_t i = 0; i < size; ++i) {
            if (participants[i] == u.player_id) {
                seen = true;
                break;
            }
        }
        if (!seen && size < participants.size()) {
            participants[size++] = u.player_id;
        }
    }
    return size;
}

uint8_t CountCurrentPairParticipantsWithShips(const ::State& state) {
    const CombatState& cs = state.combat_state;
    uint8_t count = 0;
    if (cs.current_attacker_id != kNoPlayer &&
        CountAliveInSectorAnyType(state, cs.current_attacker_id,
                                  cs.active_sector_id) > 0) {
        ++count;
    }
    if (cs.current_defender_id != kNoPlayer &&
        CountAliveInSectorAnyType(state, cs.current_defender_id,
                                  cs.active_sector_id) > 0) {
        ++count;
    }
    return count;
}

uint8_t FindParticipantIndex(const CombatSectorInfo& battle, uint8_t player_id) {
    for (uint8_t i = 0; i < battle.participant_count; ++i) {
        if (battle.participant_ids[i] == player_id) return i;
    }
    return kNoPlayer;
}

bool IsRetreatingGroup(const CombatState& cs, uint8_t player_id, ShipType type,
                       uint8_t* index = nullptr) {
    for (uint8_t i = 0; i < cs.retreating_group_count; ++i) {
        if (cs.retreating_players[i] == player_id &&
            cs.retreating_types[i] == type) {
            if (index) *index = i;
            return true;
        }
    }
    return false;
}

bool AllAliveShipsAreRetreating(const ::State& state, uint8_t player_id) {
    const CombatState& cs = state.combat_state;
    bool has_ship = false;
    for (const Unit& u : state.unit_registry) {
        if (u.player_id != player_id || u.sector_id != cs.active_sector_id) {
            continue;
        }
        has_ship = true;
        if (!IsRetreatingGroup(cs, player_id, u.type)) return false;
    }
    return has_ship;
}

void AddRetreatingGroup(::State& state, uint8_t player_id, ShipType type,
                        uint16_t destination_sector_id) {
    CombatState& cs = state.combat_state;
    if (!IsRetreatingGroup(cs, player_id, type) &&
        cs.retreating_group_count < kMaxRetreatingGroups) {
        const uint8_t i = cs.retreating_group_count++;
        cs.retreating_players[i] = player_id;
        cs.retreating_types[i] = type;
        cs.retreating_destinations[i] = destination_sector_id;
        cs.retreating_rounds[i] = cs.engagement_round;
    }
    // Retreat penalty: if all of a player's remaining ships are retreating they
    // forfeit the participation reputation tile.
    if (AllAliveShipsAreRetreating(state, player_id)) {
        const auto& battle = cs.battle_queue[cs.current_battle_idx];
        const uint8_t participant_idx = FindParticipantIndex(battle, player_id);
        if (participant_idx < kMaxParticipantsPerBattle) {
            cs.reputation_retreat_penalty_mask[participant_idx] = 1;
        }
    }
}

bool CompleteRetreatIfReady(::State& state, uint8_t player_id, ShipType type) {
    CombatState& cs = state.combat_state;
    uint8_t idx = 0;
    if (!IsRetreatingGroup(cs, player_id, type, &idx)) return false;
    if (cs.engagement_round <= cs.retreating_rounds[idx]) return false;
    const uint16_t destination = cs.retreating_destinations[idx];
    for (size_t i = 0; i < state.unit_registry.size(); ++i) {
        Unit& u = state.unit_registry[i];
        if (u.player_id == player_id && u.type == type &&
            u.sector_id == cs.active_sector_id) {
            u.arrival_order = state.EntryOrder(player_id, destination);
            u.sector_id = destination;
        }
    }
    for (uint8_t i = idx + 1; i < cs.retreating_group_count; ++i) {
        cs.retreating_players[i - 1] = cs.retreating_players[i];
        cs.retreating_types[i - 1] = cs.retreating_types[i];
        cs.retreating_destinations[i - 1] = cs.retreating_destinations[i];
        cs.retreating_rounds[i - 1] = cs.retreating_rounds[i];
    }
    --cs.retreating_group_count;
    return true;
}

// Transient sector_id -> coordinate index. Built on demand (a single galaxy
// scan) and lives only on the stack, so it never bloats State / Clone. Sector
// ids are < 395 (see sectors.h).
constexpr int kSectorIdLimit = 400;
struct SectorCoordIndex {
    std::array<int16_t, kSectorIdLimit> q;
    std::array<int16_t, kSectorIdLimit> r;
    void Build(const ::State& state) {
        q.fill(INT16_MIN);
        for (int qq = -GALAXY_RADIUS; qq <= GALAXY_RADIUS; ++qq) {
            for (int rr = -GALAXY_RADIUS; rr <= GALAXY_RADIUS; ++rr) {
                if (!in_galaxy_bounds(qq, rr)) continue;
                const uint16_t sid = state.galaxy.at(qq, rr).sector_id;
                if (sid != 0 && sid < kSectorIdLimit) {
                    q[sid] = static_cast<int16_t>(qq);
                    r[sid] = static_cast<int16_t>(rr);
                }
            }
        }
    }
    Sector* Get(::State& state, uint16_t sector_id) const {
        if (sector_id >= kSectorIdLimit || q[sector_id] == INT16_MIN) {
            return nullptr;
        }
        return &state.galaxy.at(q[sector_id], r[sector_id]);
    }
};

bool StartNextPairInActiveSector(::State& state) {
    CombatState& cs = state.combat_state;
    const auto participants =
        CollectSectorParticipants(state, cs.active_sector_id);
    if (participants.size() < 2) return false;
    auto present = [&](uint8_t p) {
        return std::find(participants.begin(), participants.end(), p) !=
               participants.end();
    };

    // Reverse order of entry: the two latest entrants fight first. The sector's
    // controller counts as earlier than any entrant, and NPCs earlier still.
    const Sector* sector = state.galaxy.FindSectorById(cs.active_sector_id);
    const uint8_t owner = sector != nullptr ? sector->owner_id : kNoPlayer;
    uint8_t attacker = kNoPlayer, defender = kNoPlayer;
    int64_t attacker_key = -1, defender_key = -1;
    for (uint8_t p : participants) {
        int64_t key = p == NPC_PLAYER_ID ? 0 : 1;
        if (p != NPC_PLAYER_ID && p != owner) {
            uint32_t earliest = UINT32_MAX;
            for (const Unit& u : state.unit_registry) {
                if (u.player_id == p && u.sector_id == cs.active_sector_id) {
                    earliest = std::min(earliest, u.arrival_order);
                }
            }
            key = 2 + static_cast<int64_t>(earliest);
        }
        if (key > attacker_key) {
            defender = attacker;
            defender_key = attacker_key;
            attacker = p;
            attacker_key = key;
        } else if (key > defender_key) {
            defender = p;
            defender_key = key;
        }
    }
    if (defender == NPC_PLAYER_ID && IsDraco(state, attacker) &&
        OnlyAncients(state, cs.active_sector_id)) {
        return false;
    }
    if (attacker == kNoPlayer || defender == kNoPlayer) return false;
    cs.current_attacker_id = attacker;
    cs.current_defender_id = defender;
    cs.initiative_idx = 0;
    cs.engagement_round = 0;
    // Ships still retreating when a battle ends leave at their next activation.
    cs.retreating_rounds.fill(0);
    cs.pending_player = kNoPlayer;
    cs.ship_order_size = 0;
    cs.ship_order_idx = 0;
    cs.pending_target_count = 0;
    cs.pending_die_count = 0;
    cs.pending_target_group_player = kNoPlayer;
    RebuildInitiativeTimeline(state);
    cs.phase = CombatState::Phase::missile_phase;
    return true;
}

// Reputation value per destroyed ship type.
int ReputationValueFor(ShipType t) {
    switch (t) {
        case ShipType::INTERCEPTOR:
        case ShipType::STARBASE:
        case ShipType::ANCIENT:
            return 1;
        case ShipType::CRUISER:
        case ShipType::GUARDIAN:
            return 2;
        case ShipType::DREADNOUGHT:
        case ShipType::GCDS:
            return 3;
    }
    return 0;
}

void DrawOneReputationTile(::State& state, ReputationTiles value) {
    CombatState& cs = state.combat_state;
    // Remove one instance of `value` from the bag (order is irrelevant — draws
    // are sampled, so unselected tiles are simply appended back later).
    for (size_t i = 0; i < state.reputation_tiles.size(); ++i) {
        if (state.reputation_tiles[i] == value) {
            for (size_t j = i + 1; j < state.reputation_tiles.size(); ++j) {
                state.reputation_tiles[j - 1] = state.reputation_tiles[j];
            }
            state.reputation_tiles.pop_back();
            break;
        }
    }
    if (cs.drawn_tiles_size < kMaxReputationDraw) {
        cs.drawn_tiles[cs.drawn_tiles_size++] = value;
    }
}

// Compute the hex cells neighboring the active sector that are legal retreat
// destinations: wormhole-connected, controlled by retreating_player, and
// containing no opponent ships (Wormhole Generator relaxes connectivity).
void ComputeLegalRetreatDestinations(const ::State& state,
                                     uint8_t retreating_player,
                                     std::array<uint16_t, 6>& out,
                                     uint8_t& out_size) {
    out_size = 0;
    const uint16_t sector = state.combat_state.active_sector_id;
    const HexCoord src = state.galaxy.FindSectorCoord(sector);
    if (src.q == -128) return;
    const Sector& src_sec = state.galaxy.at(src.q, src.r);
    const SectorDefinition* src_def = get_sector_definition(src_sec.sector_id);
    if (src_def == nullptr) return;
    const uint8_t src_edges =
        rotate_edge_mask(src_def->wormholes_mask, src_sec.rotation);
    const bool wormhole_generator =
        retreating_player < state.players.size() &&
        state.players[retreating_player].has_wormhole_generator();

    for (int d = 0; d < 6; ++d) {
        auto [neighbor_coord, opposite_edge] = GetAdjacency(state, src, d);

        const int nq = neighbor_coord.q;
        const int nr = neighbor_coord.r;
        const Sector& ns = state.galaxy.at(nq, nr);
        if (ns.sector_id == 0) continue;
        if (ns.owner_id != retreating_player) continue;  // must Control it
        const SectorDefinition* ndef = get_sector_definition(ns.sector_id);
        if (ndef == nullptr) continue;
        const uint8_t n_edges = rotate_edge_mask(ndef->wormholes_mask, ns.rotation);
        const bool my_edge = has_edge(src_edges, d);
        const bool their_edge = has_edge(n_edges, opposite_edge);
        const bool connected =
            wormhole_generator ? (my_edge || their_edge) : (my_edge && their_edge);
        if (!connected) continue;
        bool has_opponent = false;
        for (const Unit& u : state.unit_registry) {
            if (u.sector_id == ns.sector_id && u.player_id != retreating_player) {
                has_opponent = true;
                break;
            }
        }
        if (has_opponent) continue;
        if (out_size < out.size()) out[out_size++] = ns.sector_id;
    }
}

bool identify_combat_sectors(const ::State& state,
                             std::array<CombatSectorInfo, kMaxCombatBattles>& out,
                             uint8_t& out_size) {
    out_size = 0;
    SectorCoordIndex index;
    index.Build(state);

    std::array<uint16_t, 64> candidate_ids;
    uint8_t cand_size = 0;
    for (int q = -GALAXY_RADIUS; q <= GALAXY_RADIUS; ++q) {
        for (int r = -GALAXY_RADIUS; r <= GALAXY_RADIUS; ++r) {
            if (!in_galaxy_bounds(q, r)) continue;
            const Sector& s = state.galaxy.at(q, r);
            if (s.sector_id == 0) continue;
            auto participants = CollectSectorParticipants(state, s.sector_id);
            if (participants.size() < 2) continue;
            if (cand_size < candidate_ids.size()) {
                candidate_ids[cand_size++] = s.sector_id;
            }
        }
    }
    // Resolve battles in descending sector-number order.
    std::sort(candidate_ids.begin(), candidate_ids.begin() + cand_size,
              [](uint16_t a, uint16_t b) { return a > b; });
    for (uint8_t i = 0; i < cand_size && out_size < kMaxCombatBattles; ++i) {
        CombatSectorInfo info{};
        info.sector_id = candidate_ids[i];
        auto participants = CollectSectorParticipants(state, info.sector_id);
        info.participant_count = static_cast<uint8_t>(participants.size());
        for (uint8_t k = 0; k < info.participant_count; ++k) {
            info.participant_ids[k] = participants[k];
            uint32_t earliest = UINT32_MAX;
            for (const Unit& u : state.unit_registry) {
                if (u.sector_id == info.sector_id &&
                    u.player_id == participants[k]) {
                    earliest = std::min(earliest, u.arrival_order);
                }
            }
            info.entry_order[k] = earliest;
        }
        // Sort participants ascending by entry order (earliest first).
        for (uint8_t a = 0; a < info.participant_count; ++a) {
            for (uint8_t b = static_cast<uint8_t>(a + 1);
                 b < info.participant_count; ++b) {
                if (info.entry_order[b] < info.entry_order[a]) {
                    std::swap(info.entry_order[a], info.entry_order[b]);
                    std::swap(info.participant_ids[a], info.participant_ids[b]);
                }
            }
        }
        // Defender: NPC if present; else the player who Controls the sector;
        // else the earliest entrant.
        bool defender_found = false;
        for (uint8_t k = 0; k < info.participant_count; ++k) {
            if (IsNPC(info.participant_ids[k])) {
                info.defender_idx = k;
                defender_found = true;
                break;
            }
        }
        if (!defender_found) {
            const Sector* sec = index.Get(const_cast<::State&>(state),
                                          info.sector_id);
            if (sec != nullptr) {
                for (uint8_t k = 0; k < info.participant_count; ++k) {
                    if (sec->owner_id == info.participant_ids[k]) {
                        info.defender_idx = k;
                        defender_found = true;
                        break;
                    }
                }
            }
        }
        if (!defender_found) {
            uint8_t min_idx = 0;
            for (uint8_t k = 1; k < info.participant_count; ++k) {
                if (info.entry_order[k] < info.entry_order[min_idx]) {
                    min_idx = k;
                }
            }
            info.defender_idx = min_idx;
        }
        out[out_size++] = info;
    }
    return out_size > 0;
}

void begin_combat_phase(::State& state) {
    state.current_phase = RoundPhase::COMBAT;
    state.combat_state.Reset();
    state.combat_state.phase = CombatState::Phase::determine_battles;
    identify_combat_sectors(state, state.combat_state.battle_queue,
                            state.combat_state.battle_queue_size);
    if (state.combat_state.battle_queue_size == 0) {
        // No ship battles, but combat still has population, influence,
        // discovery, and repair steps.
        state.combat_state.phase = CombatState::Phase::attack_population;
        return;
    }
    state.combat_state.current_battle_idx = 0;
    state.combat_state.active_sector_id =
        state.combat_state.battle_queue[0].sector_id;
    StartNextPairInActiveSector(state);
}

// ----------------------------------------------------------------------
// Dice volleys
// ----------------------------------------------------------------------

void WeaponDicePerColor(const ::State& state, uint8_t attacker_id,
                        ShipType type, bool missiles,
                        uint8_t (&dice_per_color)[5]) {
    std::fill(std::begin(dice_per_color), std::end(dice_per_color), 0);
    if (attacker_id == NPC_PLAYER_ID) {
        const NPC* row = NpcRow(state, type);
        if (row != nullptr) {
            const DieColor color = missiles ? row->missile : row->cannon;
            if (color != DieColor::NONE) {
                dice_per_color[static_cast<int>(color)] =
                    missiles ? row->missile_amount : row->cannon_amount;
            }
        }
    } else {
        const auto& stats = state.players[attacker_id]
                                .blueprints[static_cast<size_t>(type)]
                                .total_stats;
        for (int i = 0; i < 5; ++i) {
            dice_per_color[i] = missiles ? stats.missiles[i] : stats.cannons[i];
        }
    }
}

uint8_t CountOccupiedSlots(uint16_t mask) {
    uint8_t count = 0;
    while (mask != 0) {
        mask &= static_cast<uint16_t>(mask - 1);
        ++count;
    }
    return count;
}

// Queue all dice for one (player, ship-type) group firing missiles or cannons.
// Values are left 0 (unrolled); each is rolled by a chance node. Returns the
// number of dice queued (0 if the group has no dice of the requested kind).
int SetupVolley(::State& state, uint8_t attacker_id, ShipType type,
                bool missiles, bool pop_attack) {
    CombatState& cs = state.combat_state;
    uint8_t dice_per_color[5] = {0, 0, 0, 0, 0};
    WeaponDicePerColor(state, attacker_id, type, missiles, dice_per_color);
    const int n_ships =
        pop_attack ? 1
                   : CountAliveInSector(state, attacker_id, type,
                                        cs.active_sector_id);
    cs.pending_die_count = 0;
    cs.pending_die_index = 0;
    for (int c = 0; c < 5; ++c) {
        for (int ship = 0; ship < n_ships; ++ship) {
            for (int d = 0; d < dice_per_color[c]; ++d) {
                if (cs.pending_die_count >= kMaxPendingDice) break;
                cs.pending_die_values[cs.pending_die_count] = 0;  // unrolled
                cs.pending_die_colors[cs.pending_die_count] =
                    static_cast<uint8_t>(c);
                ++cs.pending_die_count;
            }
        }
    }
    if (cs.pending_die_count == 0) {
        cs.pending_target_group_player = kNoPlayer;
        return 0;
    }
    cs.pending_target_group_player = attacker_id;
    cs.pending_target_group_type = type;
    cs.pending_dice_are_missiles = missiles;
    cs.pending_dice_pop_attack = pop_attack;
    return cs.pending_die_count;
}

// Fill the ship-order queue with the current group's player's alive types that
// share its initiative (the timeline sort keeps them adjacent).
void QueueTiedTypes(::State& state) {
    CombatState& cs = state.combat_state;
    const InitiativeGroup& g = cs.initiative_timeline[cs.initiative_idx];
    cs.ship_order_size = 0;
    for (uint8_t i = cs.initiative_idx; i < cs.initiative_size; ++i) {
        const auto& candidate = cs.initiative_timeline[i];
        if (candidate.player_id != g.player_id) break;
        if (candidate.initiative != g.initiative) break;
        if (CountAliveInSector(state, candidate.player_id, candidate.type,
                               cs.active_sector_id) == 0) continue;
        if (cs.ship_order_size < kMaxInitiativeGroups) {
            cs.ship_order_queue[cs.ship_order_size++] = candidate.type;
        }
    }
}

// Called when the last die of a volley is resolved.
void OnVolleyComplete(::State& state) {
    CombatState& cs = state.combat_state;
    const bool pop_attack = cs.pending_dice_pop_attack;
    int backfire = 0;
    for (uint8_t i = 0; i < cs.pending_die_count; ++i) {
        backfire += SelfDamageForDie(cs.pending_die_values[i],
                                     static_cast<DieColor>(cs.pending_die_colors[i]));
    }
    ApplyRiftBackfire(state, cs.pending_target_group_player,
                      pop_attack ? cs.pop_attack_sector_id : cs.active_sector_id,
                      backfire);
    cs.pending_target_group_player = kNoPlayer;
    cs.pending_die_count = 0;
    cs.pending_die_index = 0;
    cs.pending_dice_are_missiles = false;
    cs.pending_dice_pop_attack = false;
    if (pop_attack) {
        return;
    }
    if (CountCurrentPairParticipantsWithShips(state) <= 1) {
        cs.ship_order_size = 0;
        cs.ship_order_idx = 0;
        cs.initiative_idx = cs.initiative_size;
        if (cs.phase == CombatState::Phase::engagement_firing) {
            cs.phase = CombatState::Phase::choose_engagement_action;
        }
        return;
    }
    // If draining the ship-order queue, advance within it rather than advancing
    // initiative_idx (which still points at the first tied group).
    if (cs.ship_order_size > 0) {
        ++cs.ship_order_idx;
        if (cs.ship_order_idx < cs.ship_order_size) {
            // More tied types to fire this round; stay in firing phase with
            // the next type.
            cs.active_ship_type = cs.ship_order_queue[cs.ship_order_idx];
            return;
        }
        // Queue exhausted. Advance initiative_idx past the tied batch.
        cs.initiative_idx += cs.ship_order_size;
        cs.ship_order_size = 0;
        cs.ship_order_idx = 0;
        cs.phase = cs.engagement_round == 0 ? CombatState::Phase::missile_phase
                                            : CombatState::Phase::choose_engagement_action;
        return;
    }
    ++cs.initiative_idx;
    if (cs.phase == CombatState::Phase::engagement_firing) {
        cs.phase = CombatState::Phase::choose_engagement_action;
    }
}

void AdvanceDie(::State& state) {
    CombatState& cs = state.combat_state;
    cs.pending_split_damage = 0;
    ++cs.pending_die_index;
    if (cs.pending_die_index >= cs.pending_die_count) {
        OnVolleyComplete(state);
    }
}

namespace {
// Whether the die being resolved does nothing.
bool DieMisses(const ::State& state) {
    const CombatState& cs = state.combat_state;
    const uint8_t i = cs.pending_die_index;
    const uint8_t face = cs.pending_die_values[i];
    const uint8_t attacker = cs.pending_target_group_player;
    const ShipType type = cs.pending_target_group_type;
    const DieColor color = static_cast<DieColor>(cs.pending_die_colors[i]);
    if (cs.pending_dice_pop_attack) {
        return !DieHitsShield(state, attacker, type, face, color, /*shield=*/0);
    }
    return CountLegalTargets(state, attacker) > 0 &&
           (DamageForDie(face, color) == 0 ||
            CountHittableTargets(state, attacker, type, face, color) == 0);
}

// Apply rolled dice in order until one needs a decision.
void ResolveRolledDice(::State& state) {
    CombatState& cs = state.combat_state;
    while (cs.pending_target_group_player != kNoPlayer &&
           cs.pending_die_index < cs.pending_die_count) {
        if (cs.pending_target_group_player == NPC_PLAYER_ID) {
            AllocateNpcSalvo(state);
            OnVolleyComplete(state);
            return;
        }
        if (LyraMayReroll(state)) return;
        const uint8_t i = cs.pending_die_index;
        const uint8_t face = cs.pending_die_values[i];
        const uint8_t attacker = cs.pending_target_group_player;
        const ShipType type = cs.pending_target_group_type;
        const DieColor color = static_cast<DieColor>(cs.pending_die_colors[i]);

        if (cs.pending_dice_pop_attack) {
            if (DieHitsShield(state, attacker, type, face, color, /*shield=*/0)) {
                Sector* sec = state.galaxy.FindSectorById(cs.pop_attack_sector_id);
                const int cap = sec ? CountOccupiedSlots(sec->occupied_slots_mask) : 0;
                const int total = std::min<int>(
                    cap, cs.pop_attack_damage_remaining + DamageForDie(face, color));
                cs.pop_attack_damage_remaining = static_cast<uint8_t>(total);
            }
            AdvanceDie(state);
            continue;
        }

        int damage = DamageForDie(face, color);
        if (DieSplits(state)) {
            if (cs.pending_split_damage == 0) cs.pending_split_damage = damage;
            damage = cs.pending_split_damage;
        }
        const uint8_t hittable =
            CountHittableTargets(state, attacker, type, face, color);
        // A player decision is only worth a node when the die deals damage and
        // the player has a genuine target choice (two or more ships it could
        // hit). Misses and forced single-target hits resolve here.
        if (damage > 0 && hittable >= 2) return;
        if (damage > 0 && hittable == 1) {
            ApplyHitDamage(state, attacker, type, face, color,
                           ChooseBestTarget(state, attacker, type, face, color),
                           damage);
        }
        AdvanceDie(state);
    }
}
}  // namespace

uint8_t NextUnrolledDie(const CombatState& cs) {
    for (uint8_t i = cs.pending_die_index; i < cs.pending_die_count; ++i) {
        if (cs.pending_die_values[i] == 0) return i;
    }
    return cs.pending_die_count;
}

bool LyraMayReroll(const ::State& state) {
    const CombatState& cs = state.combat_state;
    const uint8_t attacker = cs.pending_target_group_player;
    if (attacker == kNoPlayer || attacker >= state.players.size() ||
        cs.pending_die_index >= cs.pending_die_count ||
        cs.pending_split_damage > 0 ||
        NextUnrolledDie(cs) < cs.pending_die_count) {
        return false;
    }
    const ::Player& player = state.players[attacker];
    return player.species_id == Species::LYRA && player.colony_ships_available > 0 &&
           SelfDamageForDie(cs.pending_die_values[cs.pending_die_index],
                            static_cast<DieColor>(cs.pending_die_colors[cs.pending_die_index])) == 0 &&
           DieMisses(state);
}

void RerollMissedDie(::State& state) {
    if (!LyraMayReroll(state)) return;
    CombatState& cs = state.combat_state;
    --state.players[cs.pending_target_group_player].colony_ships_available;
    cs.pending_die_values[cs.pending_die_index] = 0;  // rolled again by chance
}

void KeepMissedDie(::State& state) {
    if (!LyraMayReroll(state)) return;
    AdvanceDie(state);
    ResolveRolledDice(state);
}

// The whole volley is rolled (one chance node per die) before any die is
// assigned.
void ResolveCombatDie(::State& state, uint8_t face) {
    CombatState& cs = state.combat_state;
    const uint8_t i = NextUnrolledDie(cs);
    if (cs.pending_target_group_player == kNoPlayer || i >= cs.pending_die_count) {
        return;
    }
    cs.pending_die_values[i] = face;
    if (NextUnrolledDie(cs) >= cs.pending_die_count) ResolveRolledDice(state);
}

void ApplyPlayerDieTarget(::State& state, size_t target_idx) {
    CombatState& cs = state.combat_state;
    if (cs.pending_target_group_player == kNoPlayer ||
        cs.pending_die_index >= cs.pending_die_count) {
        return;
    }
    const uint8_t i = cs.pending_die_index;
    const uint8_t face = cs.pending_die_values[i];
    if (face == 0) return;  // not rolled yet
    const uint8_t attacker = cs.pending_target_group_player;
    const ShipType type = cs.pending_target_group_type;
    const DieColor color = static_cast<DieColor>(cs.pending_die_colors[i]);
    const bool splits = DieSplits(state) && cs.pending_split_damage > 0;
    ApplyHitDamage(state, attacker, type, face, color, target_idx,
                   splits ? 1 : DamageForDie(face, color));
    if (!splits || --cs.pending_split_damage == 0) AdvanceDie(state);
    ResolveRolledDice(state);
}

// ----------------------------------------------------------------------
// State machine
// ----------------------------------------------------------------------

// Pick the next battle. Resets engagement bookkeeping.
void AdvanceToNextBattle(::State& state) {
    FlushDestroyedShips(state);
    CombatState& cs = state.combat_state;
    cs.destroyed_ships_size = 0;
    cs.engagement_round = 0;
    cs.reputation_drawn_mask.fill(0);
    cs.reputation_retreat_penalty_mask.fill(0);
    cs.retreating_group_count = 0;
    cs.current_attacker_id = kNoPlayer;
    cs.current_defender_id = kNoPlayer;
    cs.tile_select_player = kNoPlayer;
    cs.rep_draw_target = 0;
    cs.drawn_tiles_size = 0;
    ++cs.current_battle_idx;
    if (cs.current_battle_idx >= cs.battle_queue_size) {
        cs.phase = CombatState::Phase::attack_population;
        return;
    }
    cs.active_sector_id = cs.battle_queue[cs.current_battle_idx].sector_id;
    StartNextPairInActiveSector(state);
}

bool StepCombat(::State& state) {
    CombatState& cs = state.combat_state;
    switch (cs.phase) {
        case CombatState::Phase::inactive:
            return false;
        case CombatState::Phase::determine_battles:
            return false;  // already done in begin_combat_phase
        case CombatState::Phase::missile_phase: {
            // Missiles fire once, by ship type, in initiative order.
            while (cs.initiative_idx < cs.initiative_size) {
                const InitiativeGroup& g =
                    cs.initiative_timeline[cs.initiative_idx];
                // A player with tied missile Ship types chooses their order.
                if (cs.ship_order_size == 0 && !g.is_npc) {
                    QueueTiedTypes(state);
                    int armed = 0;
                    for (uint8_t i = 0; i < cs.ship_order_size; ++i) {
                        uint8_t dice[5];
                        WeaponDicePerColor(state, g.player_id, cs.ship_order_queue[i],
                                           /*missiles=*/true, dice);
                        armed += std::any_of(dice, dice + 5, [](uint8_t n) { return n > 0; });
                    }
                    if (armed > 1) {
                        cs.pending_player = g.player_id;
                        cs.active_ship_type = g.type;
                        cs.ship_order_idx = 0;
                        cs.phase = CombatState::Phase::select_ship_order;
                        return true;
                    }
                    cs.ship_order_size = 0;
                }
                const bool queued = cs.ship_order_size > 0;
                cs.active_ship_type =
                    queued ? cs.ship_order_queue[cs.ship_order_idx] : g.type;
                if (SetupVolley(state, g.player_id, cs.active_ship_type,
                                /*missiles=*/true, /*pop_attack=*/false) > 0) {
                    return false;  // dice rolled via chance; idx advances on done
                }
                if (!queued) {
                    ++cs.initiative_idx;
                } else if (++cs.ship_order_idx >= cs.ship_order_size) {
                    cs.initiative_idx += cs.ship_order_size;
                    cs.ship_order_size = 0;
                    cs.ship_order_idx = 0;
                }
            }
            cs.engagement_round = 1;
            cs.initiative_idx = 0;
            cs.phase = CombatState::Phase::choose_engagement_action;
            return false;
        }
        case CombatState::Phase::choose_engagement_action: {
            if (!AdvanceToNextAliveGroup(state)) {
                HealMorphShieldsAfterRound(state);
                const uint8_t cap = BattleHasCannons(state) ? kMaxArmedEngagementRounds
                                                            : kMaxEngagementRounds;
                if (CountCurrentPairParticipantsWithShips(state) > 1 &&
                    cs.engagement_round < cap) {
                    ++cs.engagement_round;
                    RebuildInitiativeTimeline(state);
                    return false;
                }
                if (CountCurrentPairParticipantsWithShips(state) > 1 &&
                    cs.engagement_round >= cap &&
                    cs.current_attacker_id != kNoPlayer) {
                    // Stalemate breaker: the attacker's ships are destroyed.
                    for (size_t i = 0; i < state.unit_registry.size(); ++i) {
                        Unit& u = state.unit_registry[i];
                        if (u.player_id == cs.current_attacker_id &&
                            u.sector_id == cs.active_sector_id) {
                            RecordDestroyedShip(state, u.player_id, u.type,
                                                cs.current_defender_id);
                            u.sector_id = kGraveyardSectorId;
                        }
                    }
                }
                if (CountParticipantsWithShips(state, cs.active_sector_id) > 1 &&
                    StartNextPairInActiveSector(state)) {
                    return false;
                }
                cs.phase = CombatState::Phase::select_reputation_tile;
                return false;
            }
            const InitiativeGroup& g = cs.initiative_timeline[cs.initiative_idx];
            if (g.is_npc) {
                cs.active_ship_type = g.type;
                cs.phase = CombatState::Phase::engagement_firing;
                return false;
            }
            // Check whether this player has multiple groups with the same
            // initiative value still alive (tied initiative). If so, the
            // player must choose the firing order once per round.
            QueueTiedTypes(state);
            if (cs.ship_order_size > 1) {
                // Tied initiative: player chooses firing order.
                cs.pending_player = g.player_id;
                cs.active_ship_type = g.type;
                cs.ship_order_idx = 0;
                cs.phase = CombatState::Phase::select_ship_order;
                return true;
            }
            cs.ship_order_size = 0;  // no tie or only one group
            cs.pending_player = g.player_id;
            cs.active_ship_type = g.type;
            ComputeLegalRetreatDestinations(state, g.player_id,
                                            cs.retreat_destinations,
                                            cs.retreat_destinations_size);
            if (g.type == ShipType::STARBASE) cs.retreat_destinations_size = 0;
            return true;
        }
        case CombatState::Phase::engagement_firing: {
            if (cs.ship_order_size > 0 && cs.ship_order_idx < cs.ship_order_size) {
                // Draining the ship-order queue: fire one tied group at a time.
                // The player is the owner of the first group in the tied batch
                // (all groups in the queue belong to the same player).
                const uint8_t player =
                    cs.initiative_timeline[cs.initiative_idx].player_id;
                const ShipType qtype = cs.ship_order_queue[cs.ship_order_idx];
                cs.active_ship_type = qtype;
                if (SetupVolley(state, player, qtype, /*missiles=*/false,
                                /*pop_attack=*/false) > 0) {
                    return false;
                }
                ++cs.ship_order_idx;
                if (cs.ship_order_idx < cs.ship_order_size) {
                    cs.active_ship_type = cs.ship_order_queue[cs.ship_order_idx];
                    return false;
                }
                // Queue exhausted; advance initiative_idx past the tied batch.
                cs.initiative_idx += cs.ship_order_size;
                cs.ship_order_size = 0;
                cs.ship_order_idx = 0;
                cs.phase = CombatState::Phase::choose_engagement_action;
                return false;
            }
            if (cs.initiative_idx < cs.initiative_size) {
                const InitiativeGroup& g =
                    cs.initiative_timeline[cs.initiative_idx];
                cs.active_ship_type = g.type;
                if (SetupVolley(state, g.player_id, g.type, /*missiles=*/false,
                                /*pop_attack=*/false) > 0) {
                    return false;  // dice rolled via chance; OnVolleyComplete
                                   // advances idx and returns to choose phase
                }
                ++cs.initiative_idx;
            }
            cs.phase = CombatState::Phase::choose_engagement_action;
            return false;
        }
        case CombatState::Phase::select_reputation_tile: {
            if (cs.tile_select_player != kNoPlayer) {
                // A draw / selection is in flight; handled by the chance and
                // decision layers, not by stepping.
                return false;
            }
            const auto& b = cs.battle_queue[cs.current_battle_idx];
            // Players draw in order of entry; participant_ids is sorted ascending
            // by arrival, so the earliest entrant (the defender) draws first.
            uint8_t next_player = kNoPlayer;
            uint8_t next_k = 0;
            for (uint8_t k = 0; k < b.participant_count; ++k) {
                const uint8_t pid = b.participant_ids[k];
                if (pid == NPC_PLAYER_ID) continue;
                if (cs.reputation_drawn_mask[k]) continue;
                next_player = pid;
                next_k = k;
                break;
            }
            if (next_player == kNoPlayer) {
                AdvanceToNextBattle(state);
                return false;
            }
            // 1 tile for participating (unless every ship retreated) + tiles for
            // each destroyed opponent ship, capped at five.
            int earned = cs.reputation_retreat_penalty_mask[next_k] ? 0 : 1;
            for (uint8_t i = 0; i < cs.destroyed_ships_size; ++i) {
                const auto& rec = cs.destroyed_ships[i];
                if (rec.destroyed_by != next_player) continue;
                earned += ReputationValueFor(rec.type) * rec.count;
            }
            cs.reputation_drawn_mask[next_k] = 1;  // processed
            cs.reputation_earned = static_cast<uint8_t>(std::min<int>(earned, 255));
            const uint8_t target = static_cast<uint8_t>(std::min<int>(
                std::min<int>(kMaxReputationDraw, earned),
                static_cast<int>(state.reputation_tiles.size())));
            if (target == 0) return false;  // nothing to draw; next participant
            cs.tile_select_player = next_player;
            cs.rep_draw_target = target;
            cs.drawn_tiles_size = 0;
            return false;  // draws happen via chance, then the player selects
        }
        case CombatState::Phase::attack_population: {
            if (cs.pop_attack_damage_remaining > 0) return true;  // assign cubes
            if (cs.pop_attack_unit_index == 0) {
                // Sector by Sector, each player's Ships in Initiative order. Sorted once:
                // a Ship lost to its own Rift Cannon must not shift the ones still to fire.
                const auto key = [&](const Unit& u) {
                    return std::make_tuple(-int{u.sector_id}, int{u.player_id},
                                           -int{InitiativeForPlayer(state, u.player_id, u.type)});
                };
                std::stable_sort(state.unit_registry.begin(), state.unit_registry.end(),
                                 [&](const Unit& a, const Unit& b) { return key(a) < key(b); });
            }
            while (cs.pop_attack_unit_index < state.unit_registry.size()) {
                Unit& attacker = state.unit_registry[cs.pop_attack_unit_index];
                ++cs.pop_attack_unit_index;
                if (attacker.sector_id == kGraveyardSectorId) continue;
                if (attacker.player_id == NPC_PLAYER_ID) continue;
                Sector* sector = state.galaxy.FindSectorById(attacker.sector_id);
                if (sector == nullptr || sector->owner_id == 255) continue;
                if (sector->owner_id == attacker.player_id) continue;
                // A player's Ships roll together, so Rift Cannons still backfire after
                // an earlier volley has destroyed the last cube.
                const bool emptied = sector->occupied_slots_mask == 0;
                if (emptied && (sector->sector_id != cs.pop_attack_sector_id ||
                                attacker.player_id != cs.pop_attack_player)) {
                    continue;
                }
                cs.pop_attack_sector_id = sector->sector_id;
                cs.pop_attack_player = attacker.player_id;
                cs.pop_attack_owner = sector->owner_id;
                cs.pop_attack_damage_remaining = 0;
                // Neutron Bombs destroy all population automatically (no roll)
                // unless the defender has Neutron Absorber. Planta's cubes are
                // always destroyed (rulebook.md:1791).
                const ::Player* defender =
                    sector->owner_id < state.players.size()
                        ? &state.players[sector->owner_id] : nullptr;
                const bool bombs =
                    attacker.player_id < state.players.size() &&
                    state.players[attacker.player_id].has_tech(
                        TechBit::NEUTRON_BOMBS) &&
                    !(defender && defender->has_tech(TechBit::NEUTRON_ABSORBER));
                if (bombs || (defender && defender->species_id == Species::PLANTA)) {
                    if (emptied) continue;
                    cs.pop_attack_damage_remaining =
                        CountOccupiedSlots(sector->occupied_slots_mask);
                    return true;
                }
                if (SetupVolley(state, attacker.player_id, attacker.type,
                                /*missiles=*/false, /*pop_attack=*/true) > 0) {
                    return false;  // bombardment dice rolled via chance
                }
            }
            cs.pop_attack_unit_index = 0;
            cs.pop_attack_sector_id = 0;
            cs.pop_attack_player = kNoPlayer;
            cs.phase = CombatState::Phase::influence_sectors;
            return false;
        }
        case CombatState::Phase::influence_sectors: {
            if (cs.influence_uncontrolled_size == 0 &&
                cs.influence_scan_index == 0 &&
                cs.influence_decision_player == kNoPlayer) {
                for (int q = -GALAXY_RADIUS; q <= GALAXY_RADIUS; ++q) {
                    for (int r = -GALAXY_RADIUS; r <= GALAXY_RADIUS; ++r) {
                        if (!in_galaxy_bounds(q, r)) continue;
                        Sector& s = state.galaxy.at(q, r);
                        if (s.sector_id == 0) continue;
                        if (s.owner_id == 255) continue;  // already unowned
                        if (s.occupied_slots_mask != 0) continue;
                        bool has_ship = false;
                        for (const Unit& u : state.unit_registry) {
                            // Only another faction's Ship removes a disc.
                            if (u.sector_id == s.sector_id && u.player_id != s.owner_id &&
                                u.player_id != NPC_PLAYER_ID) {
                                has_ship = true;
                                break;
                            }
                        }
                        if (!has_ship) continue;
                        if (s.owner_id < state.players.size() &&
                            state.players[s.owner_id].disks_on_sectors > 0) {
                            state.players[s.owner_id].disks_on_sectors--;
                        }
                        s.owner_id = 255;
                        if (cs.influence_uncontrolled_size < kMaxGalaxyCells) {
                            cs.influence_uncontrolled_sectors[
                                cs.influence_uncontrolled_size++] = s.sector_id;
                        }
                    }
                }
                // ...and every other disc-less Sector with a Ship and no NPC.
                for (const Unit& u : state.unit_registry) {
                    if (u.player_id == NPC_PLAYER_ID) continue;
                    const Sector* s = state.galaxy.FindSectorById(u.sector_id);
                    if (s == nullptr || s->owner_id != 255) continue;
                    const SectorDefinition* def = get_sector_definition(s->sector_id);
                    if (def != nullptr && !def->takes_disc()) continue;
                    bool skip = false;
                    for (const Unit& other : state.unit_registry) {
                        skip |= other.sector_id == u.sector_id && other.player_id == NPC_PLAYER_ID;
                    }
                    // Draco may Control a Sector guarded only by Ancients.
                    skip &= !(IsDraco(state, u.player_id) && OnlyAncients(state, u.sector_id));
                    for (uint16_t i = 0; i < cs.influence_uncontrolled_size; ++i) {
                        skip |= cs.influence_uncontrolled_sectors[i] == u.sector_id;
                    }
                    if (!skip && cs.influence_uncontrolled_size < kMaxGalaxyCells) {
                        cs.influence_uncontrolled_sectors[
                            cs.influence_uncontrolled_size++] = u.sector_id;
                    }
                }
            }
            if (cs.influence_uncontrolled_size == 0) {
                cs.phase = CombatState::Phase::discovery_award;
                return false;
            }

            while (cs.influence_scan_index < cs.influence_uncontrolled_size) {
                const uint16_t sid =
                    cs.influence_uncontrolled_sectors[cs.influence_scan_index];
                Sector* sector = state.galaxy.FindSectorById(sid);
                if (sector == nullptr || sector->owner_id != 255) {
                    ++cs.influence_scan_index;
                    continue;
                }
                for (uint8_t p = cs.influence_turn_order_index;
                     p < MAX_PLAYERS; ++p) {
                    const uint8_t player = state.turn_order[p];
                    if (player >= MAX_PLAYERS) break;
                    if (player >= state.players.size()) continue;
                    if (state.players[player].eliminated) continue;
                    if (state.players[player].available_influence_discs() == 0) {
                        continue;
                    }
                    for (const Unit& u : state.unit_registry) {
                        if (u.sector_id == sid && u.player_id == player) {
                            cs.influence_decision_player = player;
                            cs.influence_decision_sector = sid;
                            cs.influence_turn_order_index = p;
                            return true;
                        }
                    }
                }
                ++cs.influence_scan_index;
                cs.influence_turn_order_index = 0;
            }
            cs.influence_decision_player = kNoPlayer;
            cs.influence_decision_sector = 0;
            cs.influence_uncontrolled_size = 0;
            cs.influence_scan_index = 0;
            cs.influence_turn_order_index = 0;
            cs.phase = CombatState::Phase::discovery_award;
            return false;
        }
        case CombatState::Phase::discovery_award: {
            for (int q = -GALAXY_RADIUS; q <= GALAXY_RADIUS; ++q) {
                for (int r = -GALAXY_RADIUS; r <= GALAXY_RADIUS; ++r) {
                    if (!in_galaxy_bounds(q, r)) continue;
                    Sector& s = state.galaxy.at(q, r);
                    if (s.sector_id == 0) continue;
                    if (!s.discovery_tile_present) continue;
                    uint8_t claimant = kNoPlayer;
                    uint32_t earliest = UINT32_MAX;
                    bool guarded = false;
                    for (const Unit& u : state.unit_registry) {
                        if (u.sector_id != s.sector_id) continue;
                        if (u.player_id == NPC_PLAYER_ID) {
                            guarded = true;
                        } else if (u.arrival_order < earliest) {
                            earliest = u.arrival_order;
                            claimant = u.player_id;
                        }
                    }
                    if (s.owner_id < state.players.size()) claimant = s.owner_id;
                    if (guarded || claimant == kNoPlayer) continue;
                    cs.discovery_decision_sector = s.sector_id;
                    cs.discovery_decision_player = claimant;
                    RevealDiscovery(state, s);
                    return true;
                }
            }
            cs.phase = CombatState::Phase::repair;
            return false;
        }
        case CombatState::Phase::repair: {
            // The last battle's wrecks: no dice or bombardment index survives this.
            FlushDestroyedShips(state);
            for (size_t i = 0; i < state.unit_registry.size(); ++i) {
                state.unit_registry[i].damage = 0;
            }
            state.combat_state.Reset();
            state.combat_state.phase = CombatState::Phase::inactive;
            return false;
        }
    }
    return false;
}

void advance_combat_state(::State& state) { StepCombat(state); }

}  // namespace open_spiel::eclipse
