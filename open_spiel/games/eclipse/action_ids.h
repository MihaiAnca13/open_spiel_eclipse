// Flat action id layout of the Eclipse game.
#ifndef OPEN_SPIEL_GAMES_ECLIPSE_ACTION_IDS_H_
#define OPEN_SPIEL_GAMES_ECLIPSE_ACTION_IDS_H_

#include "open_spiel/games/eclipse/state.h"
#include "open_spiel/games/eclipse/systems/actions/bonus.h"
#include "open_spiel/games/eclipse/systems/actions/build.h"
#include "open_spiel/games/eclipse/systems/actions/move.h"
#include "open_spiel/spiel_utils.h"

namespace open_spiel {
namespace eclipse {

constexpr Action chance_resolve = 0;

// Action layout:
//   0        = PASS  (also the no-op chance-resolve token)
//   1        = start RESEARCH action
//   2        = stop RESEARCH action (for multi-activation species)
//   3-26     = standard techs (24 indices, 0-23 of TECH_TABLE)
//   27-74    = rare techs (16 rare techs * 3 tracks = 48 indices)
//   75-82    = BUILD (index 0-7)
//   83       = start an EXPLORE action
//   84 / 85  = explore: place / discard the drawn tile
//   86-91    = explore: place with rotation 0-5
//   92 / 93  = explore: take control / decline
//   94 / 95  = explore: discovery reward / 2 VP
//   96 / 97  = explore (Draco): keep drawn tile 0 / 1
//   98 / 99  = explore (Draco): flip a second tile / proceed with one
//   100      = explore: stop (decline remaining activations)
//   101..325 = explore: choose zone == galaxy cell index (one id per hex)
//   326-331  = TRADE (index into TradeConversion enum)
//   332+     = COLONY_SHIP: cell_idx*(SLOTS*TRACKS) + slot_idx*TRACKS + track
//             track: 0=Money, 1=Science, 2=Materials
constexpr Action action_pass = 0;
constexpr Action action_research = 1;
constexpr Action action_research_stop = 2;
constexpr Action action_research_standard_start = 3;
constexpr Action action_research_rare_start = 27;
constexpr Action action_build = 75;
constexpr Action action_explore = 83;
constexpr Action explore_place = 84;
constexpr Action explore_discard = 85;
constexpr Action explore_rotation_start = 86;
constexpr Action explore_claim_yes = 92;
constexpr Action explore_claim_no = 93;
constexpr Action explore_discovery_reward = 94;
constexpr Action explore_discovery_vp = 95;
constexpr Action explore_select_tile_start = 96;
constexpr Action explore_draw_again = 98;
constexpr Action explore_skip_second = 99;
constexpr Action explore_stop = 100;
constexpr Action explore_zone_start = 101;  // + galaxy cell index (0..224)
constexpr Action action_trade_start        = 326;
constexpr Action action_colony_ship_start  = 332;
constexpr int COLONY_SHIP_SLOTS_PER_CELL   = 8;
constexpr int COLONY_SHIP_TRACKS           = POP_TRACK_COUNT;  // 3
constexpr int COLONY_SHIP_CODES_PER_CELL   =
    COLONY_SHIP_SLOTS_PER_CELL * COLONY_SHIP_TRACKS;

constexpr Action action_influence_start = action_colony_ship_start + GALAXY_CELL_COUNT * COLONY_SHIP_CODES_PER_CELL; // 5732
constexpr Action action_influence_stop = action_influence_start + 1; // 5733
constexpr Action action_influence_to_cell_start = action_influence_stop + 1; // 5734
constexpr Action action_reclaim_from_cell_start = action_influence_to_cell_start + GALAXY_CELL_COUNT; // 5959
constexpr Action action_choose_return_track_start = action_reclaim_from_cell_start + GALAXY_CELL_COUNT; // 6184

constexpr Action action_build_stop = action_choose_return_track_start + 3; // 6187
constexpr Action action_build_choice_start = action_build_stop + 1; // 6188
constexpr Action action_build_end = action_build_choice_start + BUILD_TYPE_COUNT * GALAXY_CELL_COUNT; // 6188 + 6*225 = 7538

// Upgrade action IDs (4 ship types * 8 slots * ~30 parts = 960 choices)
constexpr Action action_upgrade = action_build_end + 1; // 7539
constexpr Action action_upgrade_stop = action_upgrade + 1; // 7540
constexpr Action action_upgrade_choice_start = action_upgrade_stop + 1; // 7541
constexpr int UPGRADE_SHIP_COUNT = 4; // INTERCEPTOR, CRUISER, DREADNOUGHT, STARBASE
constexpr int UPGRADE_SLOTS_PER_SHIP = 8;
constexpr int UPGRADE_PART_COUNT = 50; // Increased to support all discovery ship parts as well
constexpr Action action_upgrade_end = action_upgrade_choice_start + UPGRADE_SHIP_COUNT * UPGRADE_SLOTS_PER_SHIP * UPGRADE_PART_COUNT; // 7541 + 960 = 8501
constexpr int num_distinct_actions_upgrade = action_upgrade_end + 1; // 8501 + 1 = 8502

// Move action IDs (128 units * 7 codes = 896 step codes, 128 warp entry codes, 225 warp destinations)
constexpr Action action_move = num_distinct_actions_upgrade; // 8502
constexpr Action action_move_stop = action_move + 1; // 8503
constexpr Action action_move_choice_start = action_move_stop + 1; // 8504
constexpr int MAX_MOVE_UNITS = 128; // unit_registry capacity
constexpr Action action_move_warp_start = action_move_choice_start + MAX_MOVE_UNITS * MOVE_CODES_PER_UNIT; // 8504 + 896 = 9400
constexpr Action action_move_warp_destination_start = action_move_warp_start + MAX_MOVE_UNITS; // 9400 + 128 = 9528
constexpr Action action_upkeep_colony_done = action_move_warp_destination_start + GALAXY_CELL_COUNT; // 9753
constexpr Action action_upkeep_pay_done = action_upkeep_colony_done + 1; // 9754

// Combat action IDs (appended after upkeep).
constexpr Action action_combat_continue = action_upkeep_pay_done + 1; // 9755
constexpr Action action_combat_attack    = action_combat_continue + 1; // 9756
constexpr Action action_combat_retreat_to_cell_start = action_combat_attack + 1; // 9757 (+ 225 cells)
constexpr Action action_combat_dice_target_start =
    action_combat_retreat_to_cell_start + GALAXY_CELL_COUNT; // 9982 (+ 128 units)
constexpr Action action_combat_rep_select_start =
    action_combat_dice_target_start + 128; // 10110 (+ 5 tiles)
constexpr Action action_combat_rep_skip =
    action_combat_rep_select_start + 5; // 10115
constexpr Action action_combat_pop_target_start =
    action_combat_rep_skip + 1; // 10116 (+ 16 slots)
constexpr Action action_combat_influence_yes =
    action_combat_pop_target_start + 16; // 10132
constexpr Action action_combat_influence_no = action_combat_influence_yes + 1; // 10133
constexpr Action action_combat_discovery_reward = action_combat_influence_no + 1; // 10134
constexpr Action action_combat_discovery_vp = action_combat_discovery_reward + 1; // 10135

// Ship order selection: player picks which of their tied-initiative ship types
// fires first. 4 ShipType values (INTERCEPTOR, CRUISER, DREADNOUGHT, STARBASE).
// This action appears during combat's select_ship_order phase.
constexpr Action action_combat_ship_order_start = action_combat_discovery_vp + 1; // 10136
constexpr Action action_combat_influence_to_cell_start =
    action_combat_ship_order_start + 4; // 10140 (+ 225 cells)

// ── Diplomacy action IDs (rulebook p.14-15) ──────────────────────────────────
// Propose: one per (proposer, partner) pair, 6*6 = 36 ids.
constexpr Action action_diplomacy_propose_start =
    action_combat_influence_to_cell_start + GALAXY_CELL_COUNT; // 10365
constexpr Action action_diplomacy_propose_end =
    action_diplomacy_propose_start + MAX_PLAYERS * MAX_PLAYERS; // 10397

// Each side's Pop Track pick at formation: 3 tracks x 2 sides = 6 ids.
// Encoding: action_diplomacy_pick_track_start + side*3 + track
//   side=0: proposer, side=1: partner
constexpr Action action_diplomacy_pick_track_start = action_diplomacy_propose_end; // 10397
constexpr Action action_diplomacy_pick_track_end =
    action_diplomacy_pick_track_start + 6; // 10403

// Rearrange: return tile to bag. 5 slots per side x 2 sides = 10 ids.
// Encoding: action_diplomacy_return_start + side*5 + slot
constexpr Action action_diplomacy_return_start = action_diplomacy_pick_track_end; // 10403
constexpr Action action_diplomacy_return_end =
    action_diplomacy_return_start + 10; // 10413

// Swap: AMBASSADOR_OR_REP slot <-> free REP_ONLY slot. 5 source slots * 5 dest
// slots - 5 self = 20 swaps per side x 2 sides = 40 ids.
// Encoding: action_diplomacy_swap_start + side*20 + (src*5 + dst) where src != dst
constexpr Action action_diplomacy_swap_start = action_diplomacy_return_end; // 10413
constexpr Action action_diplomacy_swap_end =
    action_diplomacy_swap_start + 40; // 10453

// Accept/decline a diplomacy proposal (Fix #1: partner-accept step).
constexpr Action action_diplomacy_accept = action_diplomacy_swap_end; // 10453
constexpr Action action_diplomacy_decline = action_diplomacy_accept + 1; // 10454

// ── Minor Species Diplomacy action IDs ─────────────────────────────────────
// Free bonus action: form diplomatic relations with a minor species.
// Encoding: action_minor_species_start + ms_idx (0..8)
constexpr Action action_minor_species_start = action_diplomacy_decline + 1; // 10455
constexpr Action action_minor_species_end =
    action_minor_species_start + MINOR_SPECIES_COUNT; // 10464

// PLACE_POP_CUBE track choice: 3 tracks (0=Money, 1=Science, 2=Materials).
constexpr Action action_minor_species_track_start = action_minor_species_end; // 10464
constexpr Action action_minor_species_track_end =
    action_minor_species_track_start + POP_TRACK_COUNT; // 10467

// Artifact Key resource-choice sub-action (3 ids: Materials/Science/Money).
constexpr Action action_artifact_key_track_start = action_minor_species_track_end; // 10467
constexpr Action action_artifact_key_track_end =
    action_artifact_key_track_start + POP_TRACK_COUNT; // 10470

// ── REACTION action IDs ─────────────────────────────────────────────────────
// After passing, players may take 1 Activation of Upgrade, Build, or Move.
constexpr Action action_reaction_upgrade = action_artifact_key_track_end;     // 10470
constexpr Action action_reaction_build   = action_artifact_key_track_end + 1; // 10471
constexpr Action action_reaction_move    = action_artifact_key_track_end + 2; // 10472

// "3 of any resource" discovery: 0=Money, 1=Science, 2=Materials.
constexpr Action action_wild_start = action_reaction_move + 1;  // 10473
// Magellan: flip a Colony Ship for 1 resource (same order).
constexpr Action action_colony_resource_start = action_wild_start + POP_TRACK_COUNT;  // 10476
// Lyra: answer a missed die.
constexpr Action action_combat_reroll = action_colony_resource_start + POP_TRACK_COUNT;  // 10479
constexpr Action action_combat_keep_die = action_combat_reroll + 1;  // 10480
// Lyra Shrine: space * 2 * cells + gray * cells + cell.
constexpr Action action_shrine_start = action_combat_keep_die + 1;  // 10481
constexpr Action action_shrine_end =
    action_shrine_start + kShrineSpaces * 2 * GALAXY_CELL_COUNT;  // 14531

// Pulsar: pulsar (0=393, 1=394) * 3 + {build, move, upgrade}.
constexpr Action action_pulsar_start = action_shrine_end;  // 14531
// Put a ship back after a Black Hole, per galaxy cell.
constexpr Action action_black_hole_start = action_pulsar_start + 6;  // 14537
constexpr Action action_black_hole_end = action_black_hole_start + GALAXY_CELL_COUNT;  // 14762

constexpr int num_distinct_actions = action_black_hole_end;

}  // namespace eclipse
}  // namespace open_spiel

#endif  // OPEN_SPIEL_GAMES_ECLIPSE_ACTION_IDS_H_
