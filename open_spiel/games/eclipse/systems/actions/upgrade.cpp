//
// Created by Gemini AI on 06/09/2026.
//

#include "open_spiel/games/eclipse/systems/actions/upgrade.h"

#include <algorithm>
#include "open_spiel/games/eclipse/state.h"
#include "open_spiel/games/eclipse/tech.h"
#include "open_spiel/games/eclipse/species.h"

namespace open_spiel::eclipse
{
    namespace
    {
        // Internal structural processing step to tick down tracking or close state sub-phase loop safely.
        void end_upgrade_activation(::State& state)
        {
            if (state.upgrade_state.activations_remaining > 0)
            {
                --state.upgrade_state.activations_remaining;
            }

            if (state.upgrade_state.activations_remaining == 0)
            {
                state.upgrade_state.phase = ::UpgradeState::Phase::inactive;
                state.upgrade_state.player_id = 255;
            }
            else
            {
                state.upgrade_state.phase = ::UpgradeState::Phase::choose_upgrade;
            }
        }
    } // namespace

    bool can_upgrade(const ::State& state, const uint8_t player_id, const ShipType ship_type, const uint8_t slot_idx, const ShipPartId part_id, bool is_free_immediate)
    {
        if (player_id >= state.players.size()) return false;
        const Player& player = state.players[player_id];

        // Safe index conversion from Blueprint indexing assumptions
        const size_t bp_idx = static_cast<size_t>(ship_type);
        if (bp_idx >= player.blueprints.size()) return false;

        const Blueprint& current_bp = player.blueprints[bp_idx];
        if (slot_idx >= current_bp.capacity) return false;

        // The Muon Source takes no slot: it is addressed as slot 0 and stays.
        if (part_id == ShipPartId::MUON_SOURCE) {
            const auto& inventory = player.parts_inventory;
            return slot_idx == 0 && !current_bp.muon &&
                   (is_free_immediate ||
                    std::find(inventory.begin(), inventory.end(), part_id) != inventory.end());
        }

        // Removal uncovers the printed part.
        const ShipPartId restored = current_bp.printed[slot_idx];
        const ShipPartId placed = part_id == ShipPartId::NONE ? restored : part_id;
        // Reject no-op assignments (also keeps free removals from looping forever)
        if (current_bp.slots[slot_idx] == placed) return false;

        const auto part_of = [](ShipPartId id) {
            return id == ShipPartId::NONE ? nullptr : &SHIP_PART_TABLE[static_cast<size_t>(id) - 1];
        };
        if (part_id == ShipPartId::NONE)
        {
            // Mobile units must retain at least 1 engine drive to move.
            if (ship_type != ShipType::STARBASE)
            {
                int drive_count = 0;
                for (uint8_t i = 0; i < current_bp.capacity; ++i)
                {
                    const ShipPart* existing =
                        part_of(i == slot_idx ? restored : current_bp.slots[i]);
                    if (existing != nullptr && existing->added_movement > 0) ++drive_count;
                }
                if (drive_count == 0) return false; // Thwarting engine-less mobile layouts
            }

            // Removing a part must keep the grid energy-positive (stats are linear).
            const ShipPart* removed = part_of(current_bp.slots[slot_idx]);
            const ShipPart* back = part_of(restored);
            return current_bp.total_stats.energy_net -
                       (removed ? removed->net_energy : 0) +
                       (back ? back->net_energy : 0) >= 0;
        }

        // Table index verification bounds guard
        const size_t part_table_idx = static_cast<size_t>(part_id) - 1;
        constexpr size_t total_parts = sizeof(SHIP_PART_TABLE) / sizeof(SHIP_PART_TABLE[0]);
        if (part_table_idx >= total_parts) return false;

        const ShipPart& targeted_part = SHIP_PART_TABLE[part_table_idx];

        // Starbase specific rule constraint filtering
        if (ship_type == ShipType::STARBASE && targeted_part.added_movement > 0)
        {
            return false; // Drive tiles cannot be assigned to structural starbases
        }

        // Technology requirement verification checks
        if (!targeted_part.is_discovery)
        {
            if (targeted_part.required_tech.tech != TechBit::NONE && !player.has_tech(targeted_part.required_tech.tech))
            {
                return false; // Blocked due to unlock prerequisites lack
            }
        }
        else if (!is_free_immediate)
        {
            // Verify that the player actually possesses this discovery part in their inventory
            bool possesses_part = false;
            for (size_t i = 0; i < player.parts_inventory.size(); ++i)
            {
                if (player.parts_inventory[i] == part_id)
                {
                    possesses_part = true;
                    break;
                }
            }
            if (!possesses_part)
            {
                return false;
            }
        }

        // Financial & Energy Simulation Balance check via localized delta math:
        // Blueprint::total_stats is freshly recomputed after every mutation and all
        // stats are linear sums, so the candidate grid equals the current totals
        // adjusted by the slot swap (no Blueprint copy + full recompute needed).
        const ShipPartId current_id = current_bp.slots[slot_idx];
        int8_t old_energy = 0;
        int8_t old_movement = 0;
        if (current_id != ShipPartId::NONE) {
            const ShipPart& old_part = SHIP_PART_TABLE[static_cast<size_t>(current_id) - 1];
            old_energy = old_part.net_energy;
            old_movement = old_part.added_movement;
        }
        const int32_t new_energy =
            current_bp.total_stats.energy_net - old_energy + targeted_part.net_energy;
        const int32_t new_movement =
            current_bp.total_stats.movement - old_movement + targeted_part.added_movement;

        // Prevent layout changes that plunge ship electrical networks into energy deficits
        if (new_energy < 0) return false;

        // Check layout rules: Mobile units must preserve layout integrity via 1 core propulsion unit minimum
        if (ship_type != ShipType::STARBASE && new_movement == 0)
        {
            return false;
        }

        return true;
    }

    std::vector<ShipPartId> PlaceablePartIds(const ::State& state, uint8_t player_id)
    {
        std::vector<ShipPartId> out;
        if (player_id >= state.players.size()) return out;
        const ::Player& player = state.players[player_id];
        constexpr size_t total_parts = sizeof(SHIP_PART_TABLE) / sizeof(SHIP_PART_TABLE[0]);
        for (size_t i = 1; i <= total_parts; ++i) {
            const ShipPart& part = SHIP_PART_TABLE[i - 1];
            const ShipPartId pid = static_cast<ShipPartId>(i);
            if (!part.is_discovery) {
                if (part.required_tech.tech == TechBit::NONE ||
                    player.has_tech(part.required_tech.tech)) {
                    out.push_back(pid);
                }
            } else {
                for (size_t k = 0; k < player.parts_inventory.size(); ++k) {
                    if (player.parts_inventory[k] == pid) {
                        out.push_back(pid);
                        break;
                    }
                }
            }
        }
        return out;
    }

    bool execute_upgrade(::State& state, const uint8_t player_id, const ShipType ship_type, const uint8_t slot_idx, const ShipPartId part_id, bool is_free_immediate)
    {
        if (!can_upgrade(state, player_id, ship_type, slot_idx, part_id, is_free_immediate)) return false;

        Player& player = state.players[player_id];
        const size_t bp_idx = static_cast<size_t>(ship_type);
        Blueprint& target_bp = player.blueprints[bp_idx];

        // Apply grid change mutation cleanly
        if (part_id == ShipPartId::MUON_SOURCE) {
            target_bp.muon = true;
        } else {
            target_bp.slots[slot_idx] =
                part_id == ShipPartId::NONE ? target_bp.printed[slot_idx] : part_id;
        }
        target_bp.recompute();

        // If the newly placed part is a discovery part, we must remove it from the player's personal inventory.
        if (part_id != ShipPartId::NONE && !is_free_immediate)
        {
            const size_t part_table_idx = static_cast<size_t>(part_id) - 1;
            const ShipPart& targeted_part = SHIP_PART_TABLE[part_table_idx];
            if (targeted_part.is_discovery)
            {
                // Remove one copy of part_id from parts_inventory
                for (size_t i = 0; i < player.parts_inventory.size(); ++i)
                {
                    if (player.parts_inventory[i] == part_id)
                    {
                        // Shift subsequent elements left
                        for (size_t j = i; j + 1 < player.parts_inventory.size(); ++j)
                        {
                            player.parts_inventory[j] = player.parts_inventory[j + 1];
                        }
                        player.parts_inventory.pop_back();
                        break;
                    }
                }
            }
        }

        // Returning Ship Parts costs nothing; only placements consume an activation.
        if (part_id != ShipPartId::NONE && !is_free_immediate)
        {
            end_upgrade_activation(state);
        }
        return true;
    }

    bool begin_upgrade(::State& state, const uint8_t player_id)
    {
        if (player_id >= state.players.size()) return false;

        UpgradeState& us = state.upgrade_state;
        us = UpgradeState{};
        us.player_id = player_id;

        // Query default structural action values matching base specifications tables
        uint8_t activations = SPECIES_TABLE[static_cast<size_t>(state.players[player_id].species_id)].activations.upgrade;

        // Check for permanent tracking modifiers or technology augmentations bonuses (Pico Modulator yields +2 Upgrade Activations)
        if (state.players[player_id].has_tech(TechBit::PICO_MODULATOR))
        {
            activations += 2;
        }

        us.activations_remaining = activations > 0 ? activations : 1;
        us.phase = ::UpgradeState::Phase::choose_upgrade;
        return true;
    }
} // namespace open_spiel::eclipse