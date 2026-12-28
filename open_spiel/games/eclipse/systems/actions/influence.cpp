//
// Created by Mihai on 05/06/2026.
//

#include "open_spiel/games/eclipse/systems/actions/influence.h"

#include <algorithm>
#include <bitset>

#include "open_spiel/games/eclipse/state.h"
#include "open_spiel/games/eclipse/warped_universe/adjacency.h"
#include "open_spiel/games/eclipse/galaxy.h"
#include "open_spiel/games/eclipse/sectors.h"
#include "open_spiel/games/eclipse/species.h"
#include "open_spiel/games/eclipse/tech.h"
#include "open_spiel/games/eclipse/systems/actions/bonus.h" // For refresh_colony_ships

namespace open_spiel::eclipse
{
    namespace
    {
        // Validates wormhole connections to a target hex from any block where the player anchors.
        bool has_influence_wormhole_access(const ::State& state, uint8_t player_id, int q, int r)
        {
            const Sector& dest = state.galaxy.at(q, r);
            const SectorDefinition* dest_def = get_sector_definition(dest.sector_id);
            if (!dest_def) return false;

            if ((dest.player_warp_portal_vp > 0 || dest_def->has_warp_portal) && player_has_warp_portal_anchor(state, player_id))
            {
                return true;
            }

            const bool wormhole_generator =
                state.players[player_id].has_wormhole_generator();
            const uint8_t dest_mask = rotate_edge_mask(dest_def->wormholes_mask, dest.rotation);

            for (uint8_t d = 0; d < 6; ++d)
            {
                auto [neighbor_coord, opposite_edge] = GetAdjacency(state, HexCoord{static_cast<int8_t>(q), static_cast<int8_t>(r)}, d);

                const int nq = neighbor_coord.q;
                const int nr = neighbor_coord.r;

                const Sector& nb = state.galaxy.at(nq, nr);
                if (nb.sector_id == 0) continue;

                // Neighbor must be controlled or hold a ship to source the connection.
                // Influence counts any ship (pinned or not) per the rulebook ("a Ship
                // or Control"); only Explore requires an Unpinned ship.
                if (!is_sector_anchor(state, player_id, nb)) continue;

                const SectorDefinition* ndef = get_sector_definition(nb.sector_id);
                if (!ndef) continue;

                // Check if neighbor facing edge contains a valid wormhole gateway
                uint8_t nb_mask = rotate_edge_mask(ndef->wormholes_mask, nb.rotation);
                bool my_edge = has_edge(dest_mask, d);
                bool their_edge = has_edge(nb_mask, opposite_edge);
                // The Generator still needs a Wormhole on one side (rulebook.md:767).
                if (wormhole_generator ? (my_edge || their_edge) : (my_edge && their_edge))
                {
                    return true;
                }
            }
            return false;
        }

        // Counts active enemy ships in a given sector.
        bool enemy_ships_present(const std::bitset<512>& enemy_ships, uint16_t sector_id)
        {
            return enemy_ships.test(sector_id);
        }

        // Returns true if ONLY the active player has ships in the unowned sector.
        bool only_own_ships_present(const std::bitset<512>& own_ships, const std::bitset<512>& enemy_ships, uint16_t sector_id)
        {
            return own_ships.test(sector_id) && !enemy_ships.test(sector_id);
        }

        // Whether the running Influence Action, if any, still allows this cell.
        bool activation_allows(const ::State& state, uint8_t cell, bool placing)
        {
            const InfluenceState& is = state.influence_state;
            if (is.phase != InfluenceState::Phase::choose_influence) return true;
            if (std::find(is.used_cells.begin(), is.used_cells.end(), cell) != is.used_cells.end()) return false;
            return is.activations_remaining > 0 || (placing && is.discs_returned > 0);
        }

        void continue_or_end_influence(::State& state)
        {
            InfluenceState& is = state.influence_state;
            if (is.activations_remaining == 0 && is.discs_returned == 0)
            {
                is = InfluenceState{};
            }
            else
            {
                is.phase = InfluenceState::Phase::choose_influence;
            }
        }

        void process_pending_returns(::State& state)
        {
            InfluenceState& is = state.influence_state;
            ::Player& player = state.players[is.player_id];

            while (!is.pending_returns.empty())
            {
                const auto& pending = is.pending_returns.front();

                if (pending_return_requires_choice(player, pending.type, pending.is_orbital))
                {
                    is.phase = InfluenceState::Phase::choose_return_track;
                    return;
                }

                apply_return_to_track(player, get_matching_track(pending.type));

                is.pending_returns.erase(is.pending_returns.begin());
            }

            continue_or_end_influence(state);
        }

    } // namespace

    PopTrack get_matching_track(PlanetType type)
    {
        if (type == PlanetType::SCIENCE || type == PlanetType::ADV_SCIENCE)
        {
            return PopTrack::SCIENCE;
        }
        if (type == PlanetType::MATERIALS || type == PlanetType::ADV_MATERIALS)
        {
            return PopTrack::MATERIALS;
        }
        return PopTrack::MONEY;
    }

    bool pending_return_requires_choice(const ::Player& player, PlanetType type, bool is_orbital)
    {
        if (is_orbital) return true;
        if (type == PlanetType::ANY || type == PlanetType::ADV_ANY) return true;

        PopTrack matching = get_matching_track(type);
        uint8_t current_val = 0;
        if (matching == PopTrack::MONEY) current_val = player.resources.gold_prod;
        else if (matching == PopTrack::SCIENCE) current_val = player.resources.science_prod;
        else current_val = player.resources.materials_prod;

        return current_val >= 12;
    }

    std::vector<PopTrack> get_legal_return_tracks(const ::Player& player, PlanetType type, bool is_orbital)
    {
        std::vector<PopTrack> tracks;

        if (is_orbital)
        {
            if (player.resources.gold_prod < 12) {
                tracks.push_back(PopTrack::MONEY);
            }
            if (player.resources.science_prod < 12) {
                tracks.push_back(PopTrack::SCIENCE);
            }
            if (tracks.empty() && player.resources.materials_prod < 12) {
                tracks.push_back(PopTrack::MATERIALS);
            }
            return tracks;
        }

        if (type == PlanetType::ANY || type == PlanetType::ADV_ANY)
        {
            if (player.resources.gold_prod < 12) tracks.push_back(PopTrack::MONEY);
            if (player.resources.science_prod < 12) tracks.push_back(PopTrack::SCIENCE);
            if (player.resources.materials_prod < 12) tracks.push_back(PopTrack::MATERIALS);
            return tracks;
        }

        PopTrack matching = get_matching_track(type);
        uint8_t current_val = 0;
        if (matching == PopTrack::MONEY) current_val = player.resources.gold_prod;
        else if (matching == PopTrack::SCIENCE) current_val = player.resources.science_prod;
        else current_val = player.resources.materials_prod;

        if (current_val < 12)
        {
            tracks.push_back(matching);
        }
        else
        {
            if (matching != PopTrack::MONEY && player.resources.gold_prod < 12) {
                tracks.push_back(PopTrack::MONEY);
            }
            if (matching != PopTrack::SCIENCE && player.resources.science_prod < 12) {
                tracks.push_back(PopTrack::SCIENCE);
            }
            if (matching != PopTrack::MATERIALS && player.resources.materials_prod < 12) {
                tracks.push_back(PopTrack::MATERIALS);
            }
        }
        return tracks;
    }

    void apply_return_to_track(::Player& player, PopTrack track)
    {
        if (track == PopTrack::SCIENCE) player.resources.science_prod++;
        else if (track == PopTrack::MATERIALS) player.resources.materials_prod++;
        else player.resources.gold_prod++;
    }

    std::vector<PendingReturn> collect_sector_population_returns(
        const ::State& state, uint8_t galaxy_cell_idx)
    {
        std::vector<PendingReturn> pending_returns;

        HexCoord coord = index_to_hex(galaxy_cell_idx);
        const Sector& sector = state.galaxy.at(coord.q, coord.r);
        const SectorDefinition* def = get_sector_definition(sector.sector_id);
        if (!def) {
            return pending_returns;
        }

        for (size_t i = 0; i < def->slots.size(); ++i)
        {
            if ((sector.occupied_slots_mask >> i) & 1u)
            {
                pending_returns.push_back({def->slots[i].type, false});
            }
        }
        if (sector.orbital_built)
        {
            size_t orbital_slot_idx = def->slots.size();
            if ((sector.occupied_slots_mask >> orbital_slot_idx) & 1u)
            {
                pending_returns.push_back({PlanetType::MONEY, true});
            }
        }

        return pending_returns;
    }

    bool abandon_sector(::State& state, uint8_t player_id, uint8_t galaxy_cell_idx,
                        std::vector<PendingReturn>* pending_returns)
    {
        if (!can_reclaim_from_sector(state, player_id, galaxy_cell_idx)) return false;

        ::Player& player = state.players[player_id];
        HexCoord coord = index_to_hex(galaxy_cell_idx);
        Sector& sector = state.galaxy.at(coord.q, coord.r);

        sector.owner_id = 255;
        if (player.disks_on_sectors > 0)
        {
            player.disks_on_sectors--;
        }

        if (pending_returns != nullptr)
        {
            *pending_returns = collect_sector_population_returns(state, galaxy_cell_idx);
        }

        sector.occupied_slots_mask = 0;
        return true;
    }

    InfluenceShipMap BuildInfluenceShipMap(const ::State& state, uint8_t player_id)
    {
        InfluenceShipMap m;
        for (const Unit& unit : state.unit_registry) {
            if (unit.sector_id >= 512) continue;
            if (unit.player_id == player_id) {
                m.own_ships.set(unit.sector_id);
            } else if (unit.player_id == NPC_PLAYER_ID) {
                if (unit.type == ShipType::ANCIENT) {
                    m.ancient_ships.set(unit.sector_id);
                } else {
                    m.other_npc_ships.set(unit.sector_id);
                }
            } else {
                m.enemy_ships.set(unit.sector_id);
            }
        }
        return m;
    }

    bool can_influence_to_sector(const ::State& state, uint8_t player_id, uint8_t galaxy_cell_idx,
                                 const InfluenceShipMap* map)
    {
        if (player_id >= state.players.size()) return false;
        const ::Player& player = state.players[player_id];
        if (!activation_allows(state, galaxy_cell_idx, /*placing=*/true)) return false;
        // Must have discs available on your internal sheet tracker track
        if (player.available_influence_discs() == 0) return false;

        HexCoord coord = index_to_hex(galaxy_cell_idx);
        const Sector& sector = state.galaxy.at(coord.q, coord.r);

        // Sector must be an explored tile and completely unowned/vacant
        if (sector.sector_id == 0 || sector.owner_id != 255) return false;
        const SectorDefinition* def = get_sector_definition(sector.sector_id);
        if (def != nullptr && !def->takes_disc()) return false;

        InfluenceShipMap local;
        const InfluenceShipMap* m = map;
        if (m == nullptr) {
            local = BuildInfluenceShipMap(state, player_id);
            m = &local;
        }

        // Ensure that if the sector contains NPCs, we follow proper rules:
        // - GCDS/Guardians block influence for everyone.
        // - Ancients block influence for non-Draco players.
        const bool has_ancients = m->ancient_ships.test(sector.sector_id);
        const bool has_other_npc = m->other_npc_ships.test(sector.sector_id);
        const bool is_draco = (player.species_id == Species::DESCENDANTS_OF_DRACO);
        if (has_other_npc || (has_ancients && !is_draco)) {
            return false;
        }

        // Condition A: Vacant, no opponent ships, has wormhole connection to control/ship anchor
        if (!m->enemy_ships.test(sector.sector_id) &&
            has_influence_wormhole_access(state, player_id, coord.q, coord.r))
        {
            return true;
        }

        // Condition B: Uncontrolled sector where ONLY you have a ship present
        if (only_own_ships_present(m->own_ships, m->enemy_ships, sector.sector_id))
        {
            return true;
        }

        return false;
    }

    bool can_reclaim_from_sector(const ::State& state, uint8_t player_id, uint8_t galaxy_cell_idx)
    {
        if (player_id >= state.players.size()) return false;
        if (!activation_allows(state, galaxy_cell_idx, /*placing=*/false)) return false;

        HexCoord coord = index_to_hex(galaxy_cell_idx);
        const Sector& sector = state.galaxy.at(coord.q, coord.r);

        // Sector must be explored and currently possessed by the active player
        if (sector.sector_id == 0 || sector.owner_id != player_id) return false;

        return true;
    }

    bool execute_influence_to_sector(::State& state, uint8_t player_id, uint8_t galaxy_cell_idx)
    {
        if (!can_influence_to_sector(state, player_id, galaxy_cell_idx)) return false;

        ::Player& player = state.players[player_id];
        HexCoord coord = index_to_hex(galaxy_cell_idx);
        Sector& sector = state.galaxy.at(coord.q, coord.r);

        // Drop leftmost disc onto the planet node map
        sector.owner_id = player_id;
        player.disks_on_sectors++;

        InfluenceState& is = state.influence_state;
        is.used_cells.push_back(galaxy_cell_idx);
        if (is.discs_returned > 0) --is.discs_returned;  // finishes moving a disc from another Sector
        else if (is.activations_remaining > 0) --is.activations_remaining;
        continue_or_end_influence(state);
        return true;
    }

    bool execute_reclaim_from_sector(::State& state, uint8_t player_id, uint8_t galaxy_cell_idx)
    {
        std::vector<PendingReturn> pending_returns;
        if (!abandon_sector(state, player_id, galaxy_cell_idx, &pending_returns)) return false;

        InfluenceState& is = state.influence_state;
        is.player_id = player_id;
        is.pending_returns = std::move(pending_returns);
        if (is.phase == InfluenceState::Phase::choose_influence)
        {
            is.used_cells.push_back(galaxy_cell_idx);
            ++is.discs_returned;
            --is.activations_remaining;
        }

        // Process the queued returns
        process_pending_returns(state);
        return true;
    }

    bool execute_choose_return_track(::State& state, uint8_t player_id, uint8_t track_code)
    {
        InfluenceState& is = state.influence_state;
        if (is.phase != InfluenceState::Phase::choose_return_track || is.player_id != player_id)
        {
            return false;
        }
        if (is.pending_returns.empty())
        {
            return false;
        }

        ::Player& player = state.players[player_id];
        const auto& pending = is.pending_returns.front();
        auto track = static_cast<PopTrack>(track_code);

        // Validate choice
        const std::vector<PopTrack> legal = get_legal_return_tracks(player, pending.type, pending.is_orbital);
        bool is_legal = false;
        for (const PopTrack t : legal)
        {
            if (t == track)
            {
                is_legal = true;
                break;
            }
        }
        if (!is_legal)
        {
            return false;
        }

        // Apply choice
        apply_return_to_track(player, track);

        // Remove the pending return
        is.pending_returns.erase(is.pending_returns.begin());

        // Process the rest of the pending returns
        process_pending_returns(state);
        return true;
    }

    std::vector<uint8_t> get_legal_return_tracks_for_current_pending(const ::State& state)
    {
        const InfluenceState& is = state.influence_state;
        if (is.pending_returns.empty() || is.player_id >= state.players.size())
        {
            return {};
        }
        const ::Player& player = state.players[is.player_id];
        const auto& [type, is_orbital] = is.pending_returns.front();
        const std::vector<PopTrack> tracks = get_legal_return_tracks(player, type, is_orbital);
        std::vector<uint8_t> result;
        for (PopTrack t : tracks)
        {
            result.push_back(static_cast<uint8_t>(t));
        }
        return result;
    }

    bool begin_influence(::State& state, const uint8_t player_id)
    {
        if (player_id >= state.players.size()) return false;

        InfluenceState& is = state.influence_state;
        is = InfluenceState{};
        is.player_id = player_id;

        // Fetch core influence performance counters via species definition structure profiles
        uint8_t activations = SPECIES_TABLE[static_cast<size_t>(state.players[player_id].species_id)].activations.
            influence;
        is.activations_remaining = activations > 0 ? activations : 1;

        // Mandatory rule: Activating an Influence action automatically restores up to 2 spent colony ships faceup
        refresh_colony_ships(state.players[player_id],
                             state.players[player_id].species_id == Species::MAGELLAN ? 1 : 2);

        is.phase = InfluenceState::Phase::choose_influence;
        return true;
    }
} // namespace open_spiel::eclipse
