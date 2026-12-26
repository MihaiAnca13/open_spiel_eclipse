//
// Created by Mihai on 28/05/2026.
//

#include "research.h"
#include <algorithm>

#include "../../state.h"
#include "../../tech.h"
#include "../../minor_species.h"
#include "../../galaxy.h"
#include "../../sectors.h"
#include "explore.h"
#include "influence.h"  // get_matching_track


namespace open_spiel::eclipse {

namespace {

// Shrine Board, left to right: resource (0 money, 1 science, 2 materials), cost.
constexpr uint8_t kShrineColor[kShrineSpaces] = {1, 0, 2, 2, 1, 0, 0, 2, 1};
constexpr uint8_t kShrineCost[kShrineSpaces] = {2, 3, 4, 3, 4, 5, 4, 5, 6};

// Indexed by the number of tiles already on the track.
constexpr uint8_t kTrackDiscount[] = {0, 1, 2, 3, 4, 6, 8};

}  // namespace

void ResolveHomeDiscovery(::State& state, uint8_t player_id) {
    ::Sector scratch{};  // no board Sector context; forces a bag draw
    const DiscoveryBit drawn = RevealDiscovery(state, scratch);
    state.current_revealed_discovery = DiscoveryBit::NONE;  // held by the player
    if (drawn == DiscoveryBit::NONE) return;  // bag empty
    state.players[player_id].pending_discoveries.push_back(drawn);
}

namespace {
// Some tiles (Monolith, Orbital, Cruiser, Warp Portal) go in a Sector: the
// Starting Sector, else the first Controlled one in board order.
int HomeDiscoveryCell(const ::State& state, uint8_t player_id) {
    const uint16_t home = state.players[player_id].home_sector;
    int first = -1;
    for (int cell = 0; cell < GALAXY_CELL_COUNT; ++cell) {
        const HexCoord coord = index_to_hex(cell);
        const ::Sector& sector = state.galaxy.at(coord.q, coord.r);
        if (sector.sector_id == 0 || sector.owner_id != player_id) continue;
        if (sector.sector_id == home) return cell;
        if (first < 0) first = cell;
    }
    return first;
}

// The Black Hole the tile being claimed was found in, or nullptr for a home tile.
::Sector* BlackHoleDiscovery(::State& state, DiscoveryBit drawn) {
    for (uint16_t id : {396, 399}) {  // the two Black Hole tiles
        ::Sector* sector = state.galaxy.FindSectorById(id);
        if (sector != nullptr && sector->discovery_tile_present && sector->discovery_tile == drawn) {
            return sector;
        }
    }
    return nullptr;
}

bool SectorTied(DiscoveryBit drawn) {
    return drawn == DiscoveryBit::ANCIENT_MONOLITH || drawn == DiscoveryBit::ANCIENT_ORBITAL ||
           drawn == DiscoveryBit::ANCIENT_CRUISER || drawn == DiscoveryBit::WARP_PORTAL;
}
}  // namespace

bool CanTakeHomeDiscovery(const ::State& state, uint8_t player_id) {
    const DiscoveryBit drawn = state.players[player_id].pending_discoveries[0];
    return !SectorTied(drawn) || HomeDiscoveryCell(state, player_id) >= 0 ||
           BlackHoleDiscovery(const_cast<::State&>(state), drawn) != nullptr;
}

void TakeHomeDiscovery(::State& state, uint8_t player_id, bool take_reward) {
    ::Player& player = state.players[player_id];
    auto& pending = player.pending_discoveries;
    if (pending.empty()) return;
    const DiscoveryBit drawn = pending[0];
    take_reward &= CanTakeHomeDiscovery(state, player_id);
    ::Sector scratch{};
    ::Sector* target = &scratch;
    ::Sector* black_hole = BlackHoleDiscovery(state, drawn);
    if (black_hole != nullptr) {
        black_hole->discovery_tile_present = false;
        black_hole->discovery_tile = DiscoveryBit::NONE;
        if (take_reward) target = black_hole;
    } else if (take_reward && SectorTied(drawn)) {
        const int cell = HomeDiscoveryCell(state, player_id);
        if (cell >= 0) {
            const HexCoord coord = index_to_hex(cell);
            target = &state.galaxy.at(coord.q, coord.r);
        }
    }
    for (size_t i = 1; i < pending.size(); ++i) pending[i - 1] = pending[i];
    pending.pop_back();
    if (!take_reward || !apply_discovery_reward(state, player_id, *target, drawn)) {
        player.discovery_vp_tiles_kept++;
    }
}

bool can_place_shrine(const ::State& state, uint8_t player_id, int space, bool gray, int cell) {
    const ::Player& player = state.players[player_id];
    if (player.species_id != Species::LYRA || (player.shrines_placed >> space) & 1) return false;
    const int color = kShrineColor[space];
    const int stock = color == 0 ? player.resources.gold
                    : color == 1 ? player.resources.science
                                 : player.resources.materials;
    if (stock < kShrineCost[space]) return false;
    const HexCoord coord = index_to_hex(cell);
    const ::Sector& sector = state.galaxy.at(coord.q, coord.r);
    if (sector.sector_id == 0 || sector.owner_id != player_id ||
        (sector.shrines >> (gray ? 3 : color)) & 1) {
        return false;
    }
    const SectorDefinition* def = get_sector_definition(sector.sector_id);
    if (def == nullptr) return false;
    for (const auto& slot : def->slots) {
        const bool any = slot.type == PlanetType::ANY || slot.type == PlanetType::ADV_ANY;
        if (gray ? any : !any && static_cast<int>(get_matching_track(slot.type)) == color) {
            return true;
        }
    }
    return false;
}

bool can_place_any_shrine(const ::State& state, uint8_t player_id) {
    if (state.players[player_id].species_id != Species::LYRA) return false;
    for (int cell = 0; cell < GALAXY_CELL_COUNT; ++cell) {
        const HexCoord coord = index_to_hex(cell);
        if (state.galaxy.at(coord.q, coord.r).owner_id != player_id) continue;
        for (int space = 0; space < kShrineSpaces; ++space) {
            if (can_place_shrine(state, player_id, space, false, cell) ||
                can_place_shrine(state, player_id, space, true, cell)) {
                return true;
            }
        }
    }
    return false;
}

void place_shrine(::State& state, uint8_t player_id, int space, bool gray, int cell) {
    ::Player& player = state.players[player_id];
    const int color = kShrineColor[space];
    uint8_t& stock = color == 0 ? player.resources.gold
                   : color == 1 ? player.resources.science
                                : player.resources.materials;
    stock -= kShrineCost[space];
    const HexCoord coord = index_to_hex(cell);
    state.galaxy.at(coord.q, coord.r).shrines |= 1 << (gray ? 3 : color);
    player.shrines_placed |= 1 << space;

    // Emptying a row of the Shrine Board pays its bonus once (row 1 is
    // has_wormhole_generator()).
    const int row = space / 3;
    if (((player.shrines_placed >> (row * 3)) & 7) != 7) return;
    if (row == 1) ResolveHomeDiscovery(state, player_id);
    if (row == 2) ++player.extra_influence_discs;
}

uint8_t get_track_tile_count(const ::Player& player, TechCategory category) {
    uint64_t mask;
    uint64_t range;
    switch (category) {
        case TechCategory::MILITARY:
            mask = player.researched_techs_military;
            range = MIL_STANDARD_RANGE;
            break;
        case TechCategory::GRID:
            mask = player.researched_techs_grid;
            range = GRID_STANDARD_RANGE;
            break;
        case TechCategory::NANO:
            mask = player.researched_techs_nano;
            range = NANO_STANDARD_RANGE;
            break;
        case TechCategory::RARE:
            return 0;  // rare techs are tracked via track masks
    }
    return static_cast<uint8_t>(__builtin_popcountll(mask & (RARE_BITMASK | range)));
}

uint8_t calculate_research_cost(const ::Player& player, const TechDefinition& tech_def, TechCategory target_track) {
    // Discount = number of tiles already on target track (standard + rare).
    // Rare techs both give and receive discounts just like standard techs.
    uint8_t discount = kTrackDiscount[std::min<int>(6, get_track_tile_count(player, target_track))];

    // Minor Species DISCOUNT_RESEARCH: subtract ability_param from cost
    // (rulebook: minimum science cost still applies).
    for (uint8_t ms_idx : player.owned_minor_species) {
        const MinorSpeciesData& ms = MINOR_SPECIES_TABLE[ms_idx];
        if (ms.ability == MinorSpeciesAbility::DISCOUNT_RESEARCH) {
            discount += ms.ability_param;
        }
    }

    int16_t cost = static_cast<int16_t>(tech_def.base_cost) - discount;
    return static_cast<uint8_t>(std::max(static_cast<int16_t>(tech_def.min_cost), cost));
}

bool research_tech(::State& state, uint8_t player_id, const TechDefinition& tech_def, TechCategory target_track) {
    if (player_id >= state.players.size()) return false;
    ::Player& player = state.players[player_id];

    // Already owned
    if (player.has_tech(tech_def.bit)) return false;

    // Check availability in tech tray
    if (state.get_tech_tray_count(tech_def.bit) == 0) return false;

    // Validate target track
    if (tech_def.category != TechCategory::RARE && tech_def.category != target_track) {
        return false; // Standard tech must go to its own track
    }
    if (tech_def.category == TechCategory::RARE) {
        size_t track_idx = static_cast<size_t>(target_track);
        if (track_idx >= 3) return false; // Invalid track index
    }

    // Check track capacity (max 7 tiles per track)
    if (get_track_tile_count(player, target_track) >= kTechTrackSlots) {
        return false;
    }

    uint8_t cost = calculate_research_cost(player, tech_def, target_track);
    if (player.resources.science < cost) return false;

    // Subtract cost and place the tile on exactly one tech track.
    player.resources.science -= cost;
    uint64_t bit = static_cast<uint64_t>(tech_def.bit);
    switch (target_track) {
        case TechCategory::MILITARY: player.researched_techs_military |= bit; break;
        case TechCategory::GRID:     player.researched_techs_grid |= bit; break;
        case TechCategory::NANO:     player.researched_techs_nano |= bit; break;
        case TechCategory::RARE:     return false;  // rejected above
    }

    // Remove from market tray
    state.remove_from_tech_tray(tech_def.bit);

    // Rulebook page 7: researching the Warp Portal Rare Tech grants the player
    // a Warp Portal Tile that may be placed on any Controlled Sector.
    if (tech_def.bit == TechBit::WARP_PORTAL) {
        player.warp_portal_eligible = true;
    }

    // Ancient Labs (Rare Tech): immediately draw and resolve one Discovery Tile.
    if (tech_def.bit == TechBit::ANCIENT_LABS) {
        ResolveHomeDiscovery(state, player_id);
    }

    // Magellan: the first fourth Tech on any track resolves the board's tile.
    if (player.species_id == Species::MAGELLAN && !player.mag_disc_used &&
        get_track_tile_count(player, target_track) == 4) {
        player.mag_disc_used = true;
        ResolveHomeDiscovery(state, player_id);
    }

    // Artifact Key (Nano Tech): immediately gain 5 Resources of a single type
    // per Artifact symbol on Sectors you Control. The choice is deferred to a
    // pending sub-action so the player picks Materials / Science / Money.
    if (tech_def.bit == TechBit::ARTIFACT_KEY) {
        int count = 0;
        for (int q = -GALAXY_RADIUS; q <= GALAXY_RADIUS; ++q) {
            for (int r = -GALAXY_RADIUS; r <= GALAXY_RADIUS; ++r) {
                if (!in_galaxy_bounds(q, r)) continue;
                const auto& sector = state.galaxy.at(q, r);
                if (sector.owner_id != player_id) continue;
                if (sector.sector_id == 0) continue;
                const SectorDefinition* def = get_sector_definition(sector.sector_id);
                if (def && def->has_artifact) ++count;
            }
        }
        player.pending_artifact_key_chunks = static_cast<uint8_t>(count);
    }

    return true;
}

} // namespace open_spiel::eclipse

