//
// Created by Mihai on 28/05/2026.
//

#include "setup.h"

#include <algorithm>
#include <array>
#include <numeric>
#include <stdexcept>
#include <unordered_map>

#include "../species.h"
#include "../sectors.h"
#include "../discovery_tiles.h"
#include "../warped_universe/warped_universe.h"
#include "actions/explore.h"

namespace {

// Pre-defined balanced starting positions in Ring II (distance 2 from center)
static constexpr HexCoord kBalancedPositions[] = {
    { 2, -2}, // Position 0
    { 0, -2}, // Position 1
    {-2,  0}, // Position 2
    {-2,  2}, // Position 3
    { 0,  2}, // Position 4
    { 2,  0}  // Position 5
};

// The tile art needs two clockwise steps from the wormhole-mask orientation.
// Opposite positions need a half-turn so their artwork faces the center.
//   Pos 0 → rot 5   Pos 1 → rot 0   Pos 2 → rot 1
//   Pos 3 → rot 2   Pos 4 → rot 3   Pos 5 → rot 4
static constexpr uint8_t kRingIIRotation[] = {5, 0, 1, 2, 3, 4};

std::vector<size_t> PlayerPositionIndices(size_t player_count) {
    if (player_count == 6) return {0, 1, 2, 3, 4, 5};
    if (player_count == 5) return {0, 1, 2, 3, 4};
    if (player_count == 4) return {0, 1, 3, 4};
    if (player_count == 3) return {0, 2, 4};
    return {0, 3};
}

std::vector<size_t> GuardianPositionIndices(size_t player_count) {
    if (player_count == 6) return {};
    if (player_count == 5) return {5};
    if (player_count == 4) return {2, 5};
    if (player_count == 3) return {1, 3, 5};
    return {1, 2, 4, 5};
}

}  // namespace

SetupConfig NormalizeSetupConfig(SetupConfig config) {
    if (config.players < 2 || config.players > MAX_PLAYERS) {
        throw std::invalid_argument("players must be between 2 and 6");
    }
    config.staged_players.resize(config.players);
    return config;
}

namespace {

// Printed Blueprints (bot data/factions.json), in ShipType order.
struct PrintedShip {
    uint8_t capacity;
    int8_t initiative, energy, hull, computer, shield;
    ShipPartId slots[8];
};

std::array<PrintedShip, 4> PrintedShips(Species species) {
    constexpr ShipPartId _ = ShipPartId::NONE, ION = ShipPartId::ION_CANNON,
        NUS = ShipPartId::NUCLEAR_SOURCE, NUD = ShipPartId::NUCLEAR_DRIVE,
        HUL = ShipPartId::HULL, ELC = ShipPartId::ELECTRON_COMPUTER,
        GAS = ShipPartId::GAUSS_SHIELD, TUR = ShipPartId::ION_TURRET_EXILE;
    std::array<PrintedShip, 4> ships = {{
        {4, 2, 0, 0, 0, 0, {ION, NUS, NUD}},
        {6, 1, 0, 0, 0, 0, {ION, _, NUS, NUD, HUL, ELC}},
        {8, 0, 0, 0, 0, 0, {ION, ION, _, NUS, HUL, NUD, HUL, ELC}},
        {5, 4, 3, 0, 0, 0, {ION, _, HUL, HUL, ELC}},
    }};
    switch (species) {
        case Species::PLANTA:
            return {{{3, 0, 2, 0, 1, 0, {ION, NUS, NUD}},
                     {5, 0, 2, 0, 1, 0, {NUS, ION, _, HUL, NUD}},
                     {7, 0, 2, 0, 1, 0, {NUS, ION, ION, _, HUL, HUL, NUD}},
                     {4, 2, 5, 0, 1, 0, {ELC, HUL, ION, HUL}}}};
        case Species::ORION_HEGEMONY:
            return {{{4, 3, 1, 0, 0, 0, {ION, NUS, NUD, GAS}},
                     {6, 2, 2, 0, 0, 0, {ION, GAS, NUS, NUD, HUL, ELC}},
                     {8, 1, 3, 0, 0, 0, {ION, ION, GAS, NUS, HUL, NUD, HUL, ELC}},
                     {5, 5, 3, 0, 0, 0, {ION, GAS, HUL, HUL, ELC}}}};
        case Species::ERIDANI_EMPIRE:
            for (int i = 0; i < 3; ++i) ships[i].energy = 1;
            break;
        case Species::EXILES:
            // No Starbases: the STARBASE Blueprint is the Orbital's.
            return {{{4, 2, 0, 0, 0, 0, {ION, NUS, NUD, ELC}},
                     {6, 1, 0, 0, 0, 0, {ION, ELC, NUS, NUD, HUL, ELC}},
                     {8, 0, 0, 0, 0, 0, {ION, ION, ELC, NUS, HUL, NUD, HUL, ELC}},
                     {3, 0, 4, 2, 0, 0, {TUR, ELC, HUL}}}};
        case Species::RHO_INDI:
            ships[0].initiative = 3;
            ships[1].initiative = 2;
            ships[2] = {};  // no Dreadnoughts
            for (int i : {0, 1, 3}) ships[i].shield = 1;
            break;
        default:
            break;
    }
    return ships;
}

}  // namespace

void RandomizeSetupForEpisode(std::mt19937_64& rng, SetupConfig& config,
                              bool randomize_difficulty,
                              bool randomize_warped, double warped_prob,
                              bool randomize_modules) {
    config = NormalizeSetupConfig(config);

    // Race assignment: every draw is uniform over the factions left. "Terran" is one
    // entry that stays in the pool; the others can be drawn once.
    constexpr Species kTerran = Species::TERRAN_FACTIONS;
    const auto is_terran = [](Species s) { return s >= kTerran && s <= Species::TERRAN_UNION; };
    const auto board = [](Species s) { return 1u << SPECIES_TABLE[static_cast<size_t>(s)].board; };
    std::vector<Species> pool{kTerran}, terrans;
    for (Species s : ALL_SPECIES) (is_terran(s) ? terrans : pool).push_back(s);
    uint32_t taken_boards = 0;
    for (uint8_t i = 0; i < config.players; ++i) {
        const size_t pick = std::uniform_int_distribution<size_t>(0, pool.size() - 1)(rng);
        config.staged_players[i].species = pool[pick];
        if (pick == 0) continue;
        taken_boards |= board(pool[pick]);
        pool.erase(pool.begin() + pick);
    }
    // Which Terrans they are: any whose double-sided board is free.
    std::shuffle(terrans.begin(), terrans.end(), rng);
    for (uint8_t i = 0; i < config.players; ++i) {
        if (config.staged_players[i].species != kTerran) continue;
        const auto free = std::find_if(terrans.begin(), terrans.end(),
                                       [&](Species s) { return !(board(s) & taken_boards); });
        config.staged_players[i].species = *free;
        taken_boards |= board(*free);
    }

    if (randomize_difficulty || randomize_modules) {
        std::uniform_int_distribution<int> diff(0, 2);
        config.npc_difficulty = static_cast<NPCDifficulty>(diff(rng));
        config.guardian_difficulty = diff(rng);
        config.ancient_difficulty = diff(rng);
    }

    if (randomize_modules) {
        std::bernoulli_distribution coin(0.5);
        GameOptions& o = config.options;
        for (bool* flag : {&o.hyperlanes, &o.rift_cannon, &o.community_parts,
                           &o.community_rep_mod, &o.galactic_events, &o.pass_turn_order}) {
            *flag = coin(rng);
        }
        o.hyperlanes &= config.players == 4 || config.players == 5;
    }

    if (randomize_warped) {
        std::bernoulli_distribution warp_pick(warped_prob);
        config.warped_universe = warp_pick(rng);
    }
}


State InitializeDeterministicSetupState(const SetupConfig& raw_config) {
    SetupConfig config = NormalizeSetupConfig(raw_config);
    State state{};

    state.gcds_difficulty = config.npc_difficulty;
    state.guardian_difficulty = config.guardian_difficulty < 0
        ? config.npc_difficulty
        : static_cast<NPCDifficulty>(config.guardian_difficulty);
    state.ancient_difficulty = config.ancient_difficulty < 0
        ? config.npc_difficulty
        : static_cast<NPCDifficulty>(config.ancient_difficulty);
    state.options = config.options;

    state.players.clear();
    for (uint8_t i = 0; i < config.players; ++i) {
        Player player{};
        player.id = i;
        player.species_id = config.staged_players[i].species;
        player.is_ai = config.staged_players[i].is_ai;
        player.score = 0;
        player.has_passed = false;
        state.players.push_back(player);
    }

    state.reputation_tiles.clear();
    state.tech_bag.clear();
    state.discovery_bag.clear();
    state.unit_registry.clear();
    state.pass_order.clear();
    state.tech_tray.fill(0);
    state.current_player = 255;
    state.current_round = 1;
    state.current_phase = RoundPhase::ACTION;
    for (uint8_t& player_id : state.turn_order) {
        player_id = 255;
    }
    return state;
}

void ResolveInitialSetupRandomness(std::mt19937_64& rng,
                                   const SetupConfig& raw_config,
                                   State& state) {
    const SetupConfig config = NormalizeSetupConfig(raw_config);

    // 1. Populate the tech bag with standard tiles from the TECH_TABLE.
    state.tech_bag.clear();
    for (const auto& tech_def : TECH_TABLE) {
        if (tech_def.bit == TechBit::RIFT_CANNON && !config.options.rift_cannon) continue;
        for (uint8_t c = 0; c < tech_def.copies; ++c) {
            state.tech_bag.push_back(tech_def.bit);
        }
    }
    std::shuffle(state.tech_bag.begin(), state.tech_bag.end(), rng);

    // 2. Draw initial tech tiles for the round 1 market based on player count.
    uint8_t target_regular_tiles = 12;
    if (config.players == 3) target_regular_tiles = 14;
    else if (config.players == 4) target_regular_tiles = 16;
    else if (config.players == 5) target_regular_tiles = 18;
    else if (config.players >= 6) target_regular_tiles = 20;

    uint8_t regular_drawn = 0;
    state.tech_tray.fill(0);
    while (regular_drawn < target_regular_tiles && !state.tech_bag.empty()) {
        TechBit drawn = state.tech_bag.back();
        state.tech_bag.pop_back();

        TechCategory category = TechCategory::MILITARY;
        for (const auto& def : TECH_TABLE) {
            if (def.bit == drawn) {
                category = def.category;
                break;
            }
        }

        state.add_to_tech_tray(drawn);
        if (category != TechCategory::RARE) {
            ++regular_drawn;
        }
    }

    // 3. Populate and shuffle the reputation tiles bag.
    state.reputation_tiles.clear();
    for (size_t i = 0; i < 4; ++i) {
        ReputationTiles tile = static_cast<ReputationTiles>(i);
        for (int copies = 0; copies < REPUTATION_TILE_COUNTS[i]; ++copies) {
            state.reputation_tiles.push_back(tile);
        }
    }
    std::shuffle(state.reputation_tiles.begin(), state.reputation_tiles.end(),
                 rng);

    // 3.5. Populate and shuffle the discovery tile bag.
    state.discovery_bag.clear();
    for (const auto& tile_def : DISCOVERY_TILE_TABLE) {
        if (tile_def.discovery == DiscoveryBit::PART_RIFT_CONDUCTOR && !config.options.rift_cannon) continue;
        for (uint8_t c = 0; c < tile_def.copies; ++c) {
            state.discovery_bag.push_back(tile_def.discovery);
        }
    }
    std::shuffle(state.discovery_bag.begin(), state.discovery_bag.end(), rng);

    // 4. Randomize initial turn order.
    std::vector<uint8_t> initial_turns(config.players);
    for (uint8_t i = 0; i < config.players; ++i) {
        initial_turns[i] = i;
    }
    std::shuffle(initial_turns.begin(), initial_turns.end(), rng);
    for (size_t i = 0; i < MAX_PLAYERS; ++i) {
        state.turn_order[i] =
            i < initial_turns.size() ? initial_turns[i] : static_cast<uint8_t>(255);
    }
    state.current_player = state.turn_order[0];
    state.current_round = 1;
    state.current_phase = RoundPhase::ACTION;
    state.pass_order.clear();

    // 5. Populate sector bags as bitmasks.
    state.sector_bag_inner = (1U << 10) - 1;
    // Galactic Events adds the Nebula (the last Ring II tile).
    state.sector_bag_middle = (1U << (state.options.galactic_events ? 14 : 13)) - 1;
    state.sector_discard_inner = 0;
    state.sector_discard_middle = 0;
    state.sector_discard_outer = 0;

    size_t outer_count = 0;
    while (open_spiel::eclipse::ring_bit_to_sector_id(
               SectorType::OUTER, static_cast<uint8_t>(outer_count)) != 0) {
        ++outer_count;
    }
    std::vector<uint8_t> outer_indices(outer_count);
    std::iota(outer_indices.begin(), outer_indices.end(), 0);
    std::shuffle(outer_indices.begin(), outer_indices.end(), rng);
    // Only one of the two Black Holes is used, and none without Galactic Events.
    const uint16_t unused_black_hole = rng() % 2 ? 396 : 399;
    const auto excluded = [&](uint8_t bit) {
        const uint16_t id = open_spiel::eclipse::ring_bit_to_sector_id(SectorType::OUTER, bit);
        return get_sector_definition(id)->feature != SectorFeature::NONE &&
               (!state.options.galactic_events || id == unused_black_hole);
    };
    outer_indices.erase(std::remove_if(outer_indices.begin(), outer_indices.end(), excluded),
                        outer_indices.end());

    size_t target_outer_tiles = 18;
    if (config.players == 2) target_outer_tiles = 5;
    else if (config.players == 3) target_outer_tiles = 8;
    else if (config.players == 4) target_outer_tiles = 14;
    else if (config.players == 5) target_outer_tiles = 16;

    state.sector_bag_outer = 0;
    for (size_t i = 0; i < target_outer_tiles && i < outer_indices.size(); ++i) {
        state.sector_bag_outer |= (1U << outer_indices[i]);
    }

    // 5.5. Randomly select 4 Minor Species tiles for the pool (rulebook: shuffle
    //       all 9, randomly pick 4 for the play area).
    state.minor_species_pool.clear();
    std::vector<uint8_t> all_ms(MINOR_SPECIES_COUNT);
    std::iota(all_ms.begin(), all_ms.end(), 0);
    std::shuffle(all_ms.begin(), all_ms.end(), rng);
    for (uint8_t i = 0; i < 4 && i < MINOR_SPECIES_COUNT; ++i) {
        state.minor_species_pool.push_back(all_ms[i]);
    }

    // 6. Populate the fixed galaxy sectors resolved during setup.
    state.galaxy = Galaxy{};
    state.unit_registry.clear();
    state.warped_universe = config.warped_universe;
    open_spiel::eclipse::RebuildWarpLinks(state, config.players);

    state.galaxy.at(0, 0) = Sector{
        .sector_id = 1,
        .owner_id = 255,
        .coords = {0, 0},
        .rotation = 3,
        .points = 4,
        .occupied_slots_mask = 0,
        .discovery_tile_present = true,
        .discovery_tile = state.discovery_bag.empty()
            ? DiscoveryBit::NONE
            : state.discovery_bag.back(),
        .orbital_built = false,
        .monolith_built = false,
    };
    if (!state.discovery_bag.empty()) state.discovery_bag.pop_back();
    state.unit_registry.push_back(Unit{
        .player_id = NPC_PLAYER_ID,
        .type = ShipType::GCDS,
        .sector_id = 1,
        .damage = 0,
        .arrival_order = state.AllocateArrivalOrder(),
    });

    const auto guardian_positions = GuardianPositionIndices(config.players);
    if (!state.warped_universe && !state.options.hyperlanes && !guardian_positions.empty()) {
        std::vector<uint16_t> guardian_sectors = {271, 272, 273, 274};
        std::shuffle(guardian_sectors.begin(), guardian_sectors.end(), rng);

        for (size_t i = 0; i < guardian_positions.size(); ++i) {
            const size_t pos_idx = guardian_positions[i];
            const HexCoord coord = kBalancedPositions[pos_idx];
            const uint16_t sector_id =
                guardian_sectors[i % guardian_sectors.size()];
            const SectorDefinition* sector_def = get_sector_definition(sector_id);

            state.galaxy.at(coord.q, coord.r) = Sector{
                .sector_id = sector_id,
                .owner_id = 255,
                .coords = coord,
                .rotation = kRingIIRotation[pos_idx],
                .points = sector_def ? sector_def->points : static_cast<uint8_t>(2),
                .occupied_slots_mask = 0,
                .discovery_tile_present = true,
                .discovery_tile = state.discovery_bag.empty()
                    ? DiscoveryBit::NONE
                    : state.discovery_bag.back(),
                .orbital_built = false,
                .monolith_built = false,
            };
            if (!state.discovery_bag.empty()) state.discovery_bag.pop_back();
            state.unit_registry.push_back(Unit{
                .player_id = NPC_PLAYER_ID,
                .type = ShipType::GUARDIAN,
                .sector_id = sector_id,
                .damage = 0,
                .arrival_order = state.AllocateArrivalOrder(),
            });
        }
    }
}

void FinalizeGameSetup(State& state,
                       const std::vector<PlayerConfig>& player_choices) {
    const size_t player_count = player_choices.size();
    FixedVector<Unit, 128> preserved_units;
    for (const Unit& unit : state.unit_registry) {
        if (unit.player_id == NPC_PLAYER_ID) {
            preserved_units.push_back(unit);
        }
    }
    state.unit_registry = preserved_units;

    // 1. Initialize player boards, blueprints, and resource tracks.
    for (size_t i = 0; i < player_count; ++i) {
        Player& player = state.players[i];
        const PlayerConfig& config = player_choices[i];
        player.species_id = config.species;
        player.is_ai = config.is_ai;
        player.score = 0;
        player.has_passed = false;

        const SpeciesData& species_data =
            SPECIES_TABLE[static_cast<size_t>(config.species)];
        player.resources = species_data.starting_resources;
        player.trade_rate = species_data.trade_rate;
        player.disks_on_sectors = 1;
        player.disks_on_actions = 0;
        player.disks_on_reactions = 0;
        player.extra_influence_discs = 0;
        player.orbitals = 0;
        player.monoliths = 0;
        player.researched_techs_military = 0;
        player.researched_techs_grid = 0;
        player.researched_techs_nano = 0;
        // Distribute starting techs into the appropriate track mask(s).
        for (size_t i = 0; i < TECH_TOTAL; ++i) {
            TechBit bit = TECH_TABLE[i].bit;
            if (species_data.starting_techs & static_cast<uint64_t>(bit)) {
                uint64_t b = static_cast<uint64_t>(bit);
                switch (TECH_TABLE[i].category) {
                    case TechCategory::RARE:  // printed on the Military Track
                    case TechCategory::MILITARY: player.researched_techs_military |= b; break;
                    case TechCategory::GRID:     player.researched_techs_grid |= b; break;
                    case TechCategory::NANO:     player.researched_techs_nano |= b; break;
                }
            }
        }
        player.bonus_tiles = 0;
        player.pending_wild = 0;
        player.discovery_parts_used = 0;
        player.mag_disc_used = false;
        player.shrines_placed = 0;
        player.pending_discoveries.clear();
        player.orbital_pending = config.species == Species::EXILES;
        player.colony_ships_total = species_data.starting_colony_ships;
        player.colony_ships_available = species_data.starting_colony_ships;
        // One cube on each square valued 3-28: 11 per track, "2" visible.
        player.resources.gold_prod      = 11;
        player.resources.science_prod   = 11;
        player.resources.materials_prod = 11;
        player.reputation_track.clear();
        // Initialize species-specific Reputation Track slots.
        // Empty slots default to holds_ambassador=false with rep_value=NONE.
        for (uint8_t slot_idx = 0; slot_idx < species_data.reputation_track.count; ++slot_idx) {
            player.reputation_track.push_back({
                species_data.reputation_track.slots[slot_idx],
                /*holds_ambassador=*/false,
                ReputationTiles::NONE,
                /*ambassador_from=*/255,
                /*pending_track_choice=*/false
            });
        }

        // Eridani start with two Reputation Tiles.
        if (config.species == Species::ERIDANI_EMPIRE) {
            for (size_t slot = 0; slot < 2 && !state.reputation_tiles.empty(); ++slot) {
                player.reputation_track[slot].rep_value = state.reputation_tiles.back();
                state.reputation_tiles.pop_back();
            }
        }

        const auto printed = PrintedShips(config.species);
        for (size_t ship_idx = 0; ship_idx < 4; ++ship_idx) {
            Blueprint& blueprint = player.blueprints[ship_idx];
            const PrintedShip& ship = printed[ship_idx];
            blueprint.capacity = ship.capacity;
            for (size_t slot = 0; slot < 8; ++slot) {
                blueprint.slots[slot] = ship.slots[slot];
                blueprint.printed[slot] = ship.slots[slot];
            }
            blueprint.community = state.options.community_parts;
            blueprint.muon = false;
            blueprint.base_stats = ShipStats{};
            blueprint.base_stats.initiative = ship.initiative;
            blueprint.base_stats.energy_net = ship.energy;
            blueprint.base_stats.hull = ship.hull;
            blueprint.base_stats.computer = ship.computer;
            blueprint.base_stats.shield = ship.shield;
            blueprint.recompute();
        }
    }

    // 2. Place player starting sectors and spawn their starting ships.
    // Several seats may be the generic "Terran Factions": they take the Terran
    // homes nobody else claims, since sector ids must be unique.
    static const uint16_t kTerranHomeSectors[] = {221, 223, 225, 227, 229, 231};
    uint32_t homes_taken = 0;  // bit = home sector - 221
    for (size_t i = 0; i < player_count; ++i) {
        const Species species = state.players[i].species_id;
        if (species != Species::TERRAN_FACTIONS) {
            homes_taken |= 1u << (SPECIES_TABLE[static_cast<size_t>(species)].starting_sector - 221);
        }
    }
    // Hyperlane homes are the bot's 203, 205, 209 and 211, and 201 with 5 players.
    const auto player_positions = state.options.hyperlanes
        ? (player_count == 5 ? std::vector<size_t>{0, 5, 4, 2, 1} : std::vector<size_t>{5, 4, 2, 1})
        : PlayerPositionIndices(player_count);
    for (size_t i = 0; i < player_count; ++i) {
        const Player& player = state.players[i];
        uint16_t start_sector_id =
            SPECIES_TABLE[static_cast<size_t>(player.species_id)].starting_sector;
        if (player.species_id == Species::TERRAN_FACTIONS) {
            for (uint16_t home : kTerranHomeSectors) {
                if ((homes_taken >> (home - 221)) & 1) continue;
                start_sector_id = home;
                break;
            }
            homes_taken |= 1u << (start_sector_id - 221);
        }
        const SectorDefinition* sector_def = get_sector_definition(start_sector_id);
        const HexCoord coord = kBalancedPositions[player_positions[i]];

        // Place starting population cubes in non-advanced slots.
        // Hydran Progress special rule: also place in ADV_SCIENCE slot.
        uint16_t start_mask = 0;
        Player& mutable_player = state.players[i];
        if (sector_def) {
            for (uint8_t s = 0; s < static_cast<uint8_t>(sector_def->slots.size()); ++s) {
                PlanetType stype = sector_def->slots[s].type;
                bool is_adv = (stype == PlanetType::ADV_MONEY ||
                               stype == PlanetType::ADV_SCIENCE ||
                               stype == PlanetType::ADV_MATERIALS ||
                               stype == PlanetType::ADV_ANY);
                bool hydran_adv_sci = (mutable_player.species_id == Species::HYDRAN_PROGRESS &&
                                       stype == PlanetType::ADV_SCIENCE);
                if (!is_adv || hydran_adv_sci) {
                    start_mask |= static_cast<uint16_t>(1u << s);
                    // Decrement cubes-on-track counter for the matching track.
                    if (stype == PlanetType::MONEY || stype == PlanetType::ADV_MONEY) {
                        if (mutable_player.resources.gold_prod > 0) --mutable_player.resources.gold_prod;
                    } else if (stype == PlanetType::SCIENCE || stype == PlanetType::ADV_SCIENCE) {
                        if (mutable_player.resources.science_prod > 0) --mutable_player.resources.science_prod;
                    } else { // MATERIALS, ANY, ADV_ANY
                        if (mutable_player.resources.materials_prod > 0) --mutable_player.resources.materials_prod;
                    }
                }
            }
        }

        state.galaxy.at(coord.q, coord.r) = Sector{
            .sector_id = start_sector_id,
            .owner_id = player.id,
            .coords = coord,
            .rotation = kRingIIRotation[player_positions[i]],
            .points = sector_def ? sector_def->points : static_cast<uint8_t>(3),
            .occupied_slots_mask = start_mask,
            .discovery_tile_present = false,
            .orbital_built = player.species_id == Species::EXILES,
            .monolith_built = false,
        };
        mutable_player.home_sector = start_sector_id;

        ShipType starting_ship = ShipType::INTERCEPTOR;
        if (player.species_id == Species::ORION_HEGEMONY) {
            starting_ship = ShipType::CRUISER;
        }
        const int starting_ships = player.species_id == Species::RHO_INDI ? 2 : 1;
        for (int ship = 0; ship < starting_ships; ++ship) {
            state.unit_registry.push_back(Unit{
                .player_id = player.id,
                .type = starting_ship,
                .sector_id = start_sector_id,
                .damage = 0,
                .arrival_order = state.AllocateArrivalOrder(),
            });
        }
    }
    state.galaxy.RebuildSectorCoordMap();
}

SetupSnapshot CreatePreChoiceSnapshot(const SetupConfig& raw_config) {
    const SetupConfig config = NormalizeSetupConfig(raw_config);
    std::mt19937_64 rng(config.rng_seed);

    SetupSnapshot snapshot;
    snapshot.config = config;
    snapshot.state = InitializeDeterministicSetupState(config);
    ResolveInitialSetupRandomness(rng, config, snapshot.state);
    snapshot.finalized = false;
    return snapshot;
}

SetupSnapshot FinalizeSetupSnapshot(
    const SetupSnapshot& snapshot,
    const std::vector<PlayerConfig>& player_choices) {
    if (player_choices.size() != snapshot.config.players) {
        throw std::invalid_argument("player choice count does not match config");
    }

    SetupSnapshot finalized_snapshot = snapshot;
    FinalizeGameSetup(finalized_snapshot.state, player_choices);
    finalized_snapshot.finalized = true;
    finalized_snapshot.config.staged_players.clear();
    finalized_snapshot.config.staged_players.reserve(player_choices.size());
    for (const PlayerConfig& choice : player_choices) {
        finalized_snapshot.config.staged_players.push_back(
            StagedPlayerConfig{.species = choice.species, .is_ai = choice.is_ai});
    }
    return finalized_snapshot;
}
