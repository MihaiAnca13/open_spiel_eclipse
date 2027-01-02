//
// Diplomacy implementation. See diplomacy.h for the rulebook mapping.
//

#include "open_spiel/games/eclipse/systems/actions/diplomacy.h"

#include <array>
#include <bitset>

#include "open_spiel/games/eclipse/state.h"
#include "open_spiel/games/eclipse/warped_universe/adjacency.h"
#include "open_spiel/games/eclipse/galaxy.h"
#include "open_spiel/games/eclipse/sectors.h"
#include "open_spiel/games/eclipse/species.h"
#include "open_spiel/games/eclipse/tech.h"
#include "open_spiel/games/eclipse/systems/actions/bonus.h"

namespace open_spiel::eclipse
{
    namespace
    {
        constexpr uint8_t NO_SLOT = 255;
        constexpr uint8_t NO_PLAYER = 255;

        constexpr uint8_t kPopTrackMax = 12;

        bool increment_track(::Player& player, PopTrack track) {
            switch (track) {
                case PopTrack::MONEY: {
                    if (player.resources.gold_prod >= kPopTrackMax) return false;
                    ++player.resources.gold_prod;
                    return true;
                }
                case PopTrack::SCIENCE: {
                    if (player.resources.science_prod >= kPopTrackMax) return false;
                    ++player.resources.science_prod;
                    return true;
                }
                case PopTrack::MATERIALS: {
                    if (player.resources.materials_prod >= kPopTrackMax) return false;
                    ++player.resources.materials_prod;
                    return true;
                }
            }
            return false;
        }

        bool sector_controlled_by(const ::State& state, uint8_t player_id, uint16_t sector_id) {
            const Sector* s = state.galaxy.FindSectorById(sector_id);
            return s != nullptr && s->owner_id == player_id;
        }

        bool sector_has_opponent_ship(const ::State& state, uint8_t opponent_id, uint16_t sector_id) {
            if (sector_id == 0) return false;
            for (const Unit& u : state.unit_registry) {
                if (u.player_id == opponent_id && u.sector_id == sector_id &&
                    u.type != ShipType::GCDS &&
                    // a Starbase is a Ship; the Exiles' Orbital (its slot) is not
                    !(u.type == ShipType::STARBASE &&
                      state.players[opponent_id].species_id == Species::EXILES)) {
                    return true;
                }
            }
            return false;
        }

        // Diplomacy joins Sectors both Control; unlike Influence, a Ship is not enough.
        bool controls_warp_portal(const ::State& state, uint8_t player_id) {
            for (int cell = 0; cell < GALAXY_CELL_COUNT; ++cell) {
                const HexCoord at = index_to_hex(cell);
                if (!in_galaxy_bounds(at.q, at.r)) continue;
                const Sector& sector = state.galaxy.at(at.q, at.r);
                if (sector.sector_id == 0 || sector.owner_id != player_id) continue;
                const SectorDefinition* def = get_sector_definition(sector.sector_id);
                if (sector.player_warp_portal_vp > 0 || (def != nullptr && def->has_warp_portal)) {
                    return true;
                }
            }
            return false;
        }

        bool has_diplomacy_wormhole_inner(const ::State& state, uint8_t a, uint8_t b) {
            for (int qa = -GALAXY_RADIUS; qa <= GALAXY_RADIUS; ++qa) {
                for (int ra = -GALAXY_RADIUS; ra <= GALAXY_RADIUS; ++ra) {
                    if (!in_galaxy_bounds(qa, ra)) continue;
                    const Sector& sa = state.galaxy.at(qa, ra);
                    if (sa.sector_id == 0 || sa.owner_id != a) continue;
                    const SectorDefinition* da = get_sector_definition(sa.sector_id);
                    if (da == nullptr) continue;
                    const uint8_t a_edges = rotate_edge_mask(da->wormholes_mask, sa.rotation);

                    const bool a_has_portal = sa.player_warp_portal_vp != 0 || da->has_warp_portal;
                    if (a_has_portal && controls_warp_portal(state, b)) {
                        return true;
                    }

                    for (uint8_t dir = 0; dir < 6; ++dir) {
                        auto [neighbor_coord, opposite_edge] = GetAdjacency(state, HexCoord{static_cast<int8_t>(qa), static_cast<int8_t>(ra)}, dir);

                        const int qb = neighbor_coord.q;
                        const int rb = neighbor_coord.r;
                        const Sector& sb = state.galaxy.at(qb, rb);
                        if (sb.sector_id == 0 || sb.owner_id != b) continue;
                        const SectorDefinition* db = get_sector_definition(sb.sector_id);
                        if (db == nullptr) continue;
                        const uint8_t b_edges = rotate_edge_mask(db->wormholes_mask, sb.rotation);

                        if (has_edge(a_edges, dir) && has_edge(b_edges, opposite_edge)) {
                            if (!sector_has_opponent_ship(state, b, sa.sector_id) &&
                                !sector_has_opponent_ship(state, a, sb.sector_id)) {
                                return true;
                            }
                        }
                    }
                }
            }
            return false;
        }
    }  // namespace

    // ── Slot helpers ─────────────────────────────────────────────────────────

    bool slot_is_returnable(const ReputationSlot& slot) {
        if (slot.holds_ambassador) return false;
        if (!slot_kind_holds_rep(slot.kind)) return false;
        // An already-empty slot has nothing to return. Without this, the
        // choose_rearrange phase treats an emptied slot as forever
        // "returnable" and can ping-pong the proposer and partner back and
        // forth returning nothing, never freeing an actual ambassador slot,
        // until the 1000-move safety cap ends the game.
        if (slot.rep_value == ReputationTiles::NONE) return false;
        return true;
    }

    bool has_placeable_pop_cube(const ::Player& player) {
        return player.resources.gold_prod > 0 ||
               player.resources.science_prod > 0 ||
               player.resources.materials_prod > 0;
    }

    uint8_t find_free_ambassador_slot(const ::Player& player) {
        for (size_t i = 0; i < player.reputation_track.size(); ++i) {
            const ReputationSlot& s = player.reputation_track[i];
            if (!s.holds_ambassador && slot_kind_holds_ambassador(s.kind) &&
                s.rep_value == ReputationTiles::NONE) {
                return static_cast<uint8_t>(i);
            }
        }
        return NO_SLOT;
    }

    uint8_t find_free_rep_slot(const ::Player& player) {
        for (size_t i = player.reputation_track.size(); i > 0; --i) {
            const size_t idx = i - 1;
            const ReputationSlot& s = player.reputation_track[idx];
            if (!s.holds_ambassador && slot_kind_holds_rep(s.kind)) {
                return static_cast<uint8_t>(idx);
            }
        }
        return NO_SLOT;
    }

    bool has_free_ambassador_slot(const ::Player& player) {
        return find_free_ambassador_slot(player) != NO_SLOT;
    }

    namespace {
        // Lossless: move a Reputation tile (the cheapest first) out of a slot that
        // could hold an Ambassador into a free REP_ONLY slot. Keeps tile and VP.
        bool try_swap_rep_out_of_ambassador_slot(::Player& player) {
            ReputationSlot* from = nullptr;
            ReputationSlot* to = nullptr;
            for (ReputationSlot& slot : player.reputation_track) {
                if (slot.holds_ambassador) continue;
                if (slot.kind == ReputationSlotKind::REP_ONLY) {
                    if (slot.rep_value == ReputationTiles::NONE) to = &slot;
                } else if (slot.kind == ReputationSlotKind::AMBASSADOR_OR_REP &&
                           slot.rep_value != ReputationTiles::NONE &&
                           (from == nullptr || slot.rep_value < from->rep_value)) {
                    from = &slot;
                }
            }
            if (from == nullptr || to == nullptr) return false;
            std::swap(from->rep_value, to->rep_value);
            return true;
        }

        // Lossy fallback: give up the CHEAPEST Reputation tile, so the forced
        // concession costs as little VP as possible. Note ReputationTiles is
        // {ONE,TWO,THREE,FOUR,NONE}, so NONE is numerically 4 and comparing the
        // raw enum would rank "no tile" above a 4 VP tile; slot_is_returnable
        // screens NONE out, and rep_tile_vp() is the safe comparison elsewhere.
        bool try_return_cheapest_rep_tile(::State& state, ::Player& player) {
            uint8_t best_slot = NO_SLOT;
            int best_value = 0;
            for (size_t i = 0; i < player.reputation_track.size(); ++i) {
                const ReputationSlot& slot = player.reputation_track[i];
                if (!slot_is_returnable(slot)) continue;
                const int value = static_cast<int>(slot.rep_value) + 1;
                if (best_slot == NO_SLOT || value < best_value) {
                    best_slot = static_cast<uint8_t>(i);
                    best_value = value;
                }
            }
            if (best_slot == NO_SLOT) return false;
            ReputationSlot& slot = player.reputation_track[best_slot];
            state.reputation_tiles.push_back(slot.rep_value);
            slot.rep_value = ReputationTiles::NONE;
            slot.holds_ambassador = false;
            slot.ambassador_from = NO_PLAYER;
            slot.pending_track_choice = false;
            return true;
        }
    }  // namespace

    bool auto_free_ambassador_slot(::State& state, uint8_t player_id) {
        // As the bot (GamestateHelper._relation_slot): Reputation tiles first move
        // to free REP_ONLY slots; only a full track returns its lowest tile to the
        // bag, and a mixed slot then refills the slot it left.
        if (player_id >= state.players.size()) return false;
        ::Player& player = state.players[player_id];
        if (!has_freeable_ambassador_slot(player)) return false;
        while (try_swap_rep_out_of_ambassador_slot(player)) {}
        if (has_free_ambassador_slot(player)) return true;
        try_return_cheapest_rep_tile(state, player);
        try_swap_rep_out_of_ambassador_slot(player);
        return has_free_ambassador_slot(player);
    }

    bool has_freeable_ambassador_slot(const ::Player& player) {
        for (const ReputationSlot& slot : player.reputation_track) {
            if (!slot.holds_ambassador && slot_kind_holds_ambassador(slot.kind)) return true;
        }
        return false;
    }

    bool has_ambassador_from(const ::Player& player, uint8_t from_id) {
        for (const auto& slot : player.reputation_track) {
            if (slot.holds_ambassador && slot.ambassador_from == from_id) return true;
        }
        return false;
    }

    bool has_diplomacy_wormhole_connection(const ::State& state, uint8_t a, uint8_t b) {
        if (a >= state.players.size() || b >= state.players.size()) return false;
        return has_diplomacy_wormhole_inner(state, a, b);
    }

    // ── Rulebook p.14: "no sector anywhere has co-located ships" ──────────────
    // Diplomatic Relations are not allowed to be proposed between players if
    // either player's Ships are present in a Sector Controlled by or containing
    // a Ship from the other player.
    bool sector_has_co_located_players(const ::State& state,
                                        uint8_t a, uint8_t b) {
        for (const Unit& u : state.unit_registry) {
            if (u.sector_id == 0 || u.sector_id >= BLACK_HOLE_BORDER_SECTOR) continue;  // swallowed or destroyed
            if (u.player_id == a) {
                if (sector_controlled_by(state, b, u.sector_id) ||
                    sector_has_opponent_ship(state, b, u.sector_id)) {
                    return true;
                }
            }
            if (u.player_id == b) {
                if (sector_controlled_by(state, a, u.sector_id) ||
                    sector_has_opponent_ship(state, a, u.sector_id)) {
                    return true;
                }
            }
        }
        return false;
    }

    bool can_propose_diplomacy(const ::State& state, uint8_t proposer, uint8_t partner) {
        if (proposer >= state.players.size() || partner >= state.players.size()) return false;
        if (proposer == partner) return false;
        const ::Player& p = state.players[proposer];
        const ::Player& q = state.players[partner];
        if (p.eliminated || q.eliminated) return false;
        if (state.players.size() < 4) return false;
        if (p.traitor_held || q.traitor_held) return false;
        if (!has_freeable_ambassador_slot(p)) return false;
        if (!has_freeable_ambassador_slot(q)) return false;
        // Both sides place a Population Cube on their new Ambassador tile, and
        // these fields count cubes REMAINING on each track, so all three at
        // zero means every cube is already on the board and the player has
        // none to give. can_form_minor_species already guards its PLACE_POP_CUBE
        // ability this way; diplomacy did not, and the choose_pop_track phase
        // then offered no legal action at all. It takes a very developed player
        // to empty all three tracks, which is why only trained self-play found
        // it and 9.9M uniform-random playout steps did not.
        if (!has_placeable_pop_cube(p)) return false;
        if (!has_placeable_pop_cube(q)) return false;
        for (size_t i = 0; i < p.reputation_track.size(); ++i) {
            if (p.reputation_track[i].holds_ambassador &&
                p.reputation_track[i].ambassador_from == partner) {
                return false;
            }
        }
        for (size_t i = 0; i < q.reputation_track.size(); ++i) {
            if (q.reputation_track[i].holds_ambassador &&
                q.reputation_track[i].ambassador_from == proposer) {
                return false;
            }
        }
        if (!has_diplomacy_wormhole_connection(state, proposer, partner)) return false;
        // Fix #5: scan ALL sectors for co-located ships (rulebook p.14).
        if (sector_has_co_located_players(state, proposer, partner)) return false;
        // A decline changes nothing else, so without this the proposer could
        // re-propose to the same partner forever without ever taking a main
        // Action; see diplomacy_declined_this_turn_mask (state.h).
        const uint64_t bit = uint64_t{1} << (proposer * MAX_PLAYERS + partner);
        if ((state.diplomacy_declined_this_turn_mask & bit) != 0) return false;
        return true;
    }

    // ── Fix #1: partner accept/decline ────────────────────────────────────────
    // Rulebook p.14: "If either player declines the proposed Diplomatic
    // Relations, the current player simply continues their Action."

    bool begin_diplomacy(::State& state, uint8_t proposer, uint8_t partner) {
        if (!can_propose_diplomacy(state, proposer, partner)) return false;

        state.diplomacy_state = DiplomacyState{};
        state.diplomacy_state.player_id = proposer;
        state.diplomacy_state.partner_id = partner;
        state.diplomacy_state.phase = DiplomacyState::Phase::choose_accept;
        return true;
    }

    bool execute_diplomacy_accept(::State& state) {
        DiplomacyState& ds = state.diplomacy_state;
        if (ds.phase != DiplomacyState::Phase::choose_accept) return false;
        if (ds.player_id >= state.players.size() || ds.partner_id >= state.players.size()) {
            ds = DiplomacyState{};
            return false;
        }

        // Move to formation. Both sides make room for the incoming Ambassador
        // automatically; see auto_free_ambassador_slot. If either genuinely
        // cannot, the relation simply does not form -- rulebook p.14: "If
        // either player declines the proposed Diplomatic Relations, the current
        // player simply continues their Action." Declining also sets the
        // declined-this-turn mask, which stops the proposer retrying forever.
        if (!auto_free_ambassador_slot(state, ds.player_id) ||
            !auto_free_ambassador_slot(state, ds.partner_id)) {
            execute_diplomacy_decline(state);
            return false;
        }
        ds.phase = DiplomacyState::Phase::choose_pop_track;
        ds.pop_track_side = 0;
        return true;
    }

    void execute_diplomacy_decline(::State& state) {
        const DiplomacyState& ds = state.diplomacy_state;
        if (ds.player_id < MAX_PLAYERS && ds.partner_id < MAX_PLAYERS) {
            state.diplomacy_declined_this_turn_mask |=
                uint64_t{1} << (ds.player_id * MAX_PLAYERS + ds.partner_id);
        }
        state.diplomacy_state = DiplomacyState{};
    }

    bool execute_return_rep_to_bag(::State& state, uint8_t player_id, uint8_t slot_idx) {
        DiplomacyState& ds = state.diplomacy_state;
        if (ds.phase != DiplomacyState::Phase::choose_rearrange) return false;
        const uint8_t expected = (ds.rearrange_side == 0) ? ds.player_id : ds.partner_id;
        if (player_id != expected) return false;
        if (player_id >= state.players.size()) return false;
        ::Player& player = state.players[player_id];
        if (slot_idx >= player.reputation_track.size()) return false;

        ReputationSlot& slot = player.reputation_track[slot_idx];
        if (!slot_is_returnable(slot)) return false;

        state.reputation_tiles.push_back(slot.rep_value);
        slot.rep_value = ReputationTiles::NONE;
        slot.holds_ambassador = false;
        slot.ambassador_from = NO_PLAYER;
        slot.pending_track_choice = false;

        if (has_free_ambassador_slot(state.players[ds.player_id]) &&
            has_free_ambassador_slot(state.players[ds.partner_id])) {
            ds.phase = DiplomacyState::Phase::choose_pop_track;
            ds.pop_track_side = 0;
            ds.rearrange_side = NO_PLAYER;
        } else {
            ds.rearrange_side = 1 - ds.rearrange_side;
            if (!has_freeable_ambassador_slot(state.players[ds.player_id]) &&
                !has_freeable_ambassador_slot(state.players[ds.partner_id])) {
                ds = DiplomacyState{};
                return false;
            }
        }
        return true;
    }

    bool execute_swap_rep_slots(::State& state, uint8_t player_id,
                                uint8_t from_slot, uint8_t to_slot) {
        DiplomacyState& ds = state.diplomacy_state;
        if (ds.phase != DiplomacyState::Phase::choose_rearrange) return false;
        const uint8_t expected = (ds.rearrange_side == 0) ? ds.player_id : ds.partner_id;
        if (player_id != expected) return false;
        if (player_id >= state.players.size()) return false;
        ::Player& player = state.players[player_id];
        if (from_slot >= player.reputation_track.size()) return false;
        if (to_slot >= player.reputation_track.size()) return false;
        if (from_slot == to_slot) return false;

        ReputationSlot& from = player.reputation_track[from_slot];
        ReputationSlot& to = player.reputation_track[to_slot];

        if (from.holds_ambassador || to.holds_ambassador) return false;
        if (from.kind != ReputationSlotKind::AMBASSADOR_OR_REP) return false;
        if (to.kind != ReputationSlotKind::REP_ONLY) return false;

        std::swap(from.rep_value, to.rep_value);

        if (has_free_ambassador_slot(state.players[ds.player_id]) &&
            has_free_ambassador_slot(state.players[ds.partner_id])) {
            ds.phase = DiplomacyState::Phase::choose_pop_track;
            ds.pop_track_side = 0;
            ds.rearrange_side = NO_PLAYER;
        } else {
            ds.rearrange_side = 1 - ds.rearrange_side;
        }
        return true;
    }

    bool execute_diplomacy_pick_track(::State& state, uint8_t player_id, PopTrack track) {
        DiplomacyState& ds = state.diplomacy_state;
        if (ds.phase != DiplomacyState::Phase::choose_pop_track) return false;
        const uint8_t expected = (ds.pop_track_side == 0) ? ds.player_id : ds.partner_id;
        if (player_id != expected) return false;
        if (player_id >= state.players.size()) return false;
        ::Player& player = state.players[player_id];
        if (track == PopTrack::MONEY && player.resources.gold_prod == 0) return false;
        if (track == PopTrack::SCIENCE && player.resources.science_prod == 0) return false;
        if (track == PopTrack::MATERIALS && player.resources.materials_prod == 0) return false;

        if (track == PopTrack::MONEY) --player.resources.gold_prod;
        else if (track == PopTrack::SCIENCE) --player.resources.science_prod;
        else if (track == PopTrack::MATERIALS) --player.resources.materials_prod;

        if (ds.pop_track_side == 0) {
            ds.pop_track_side = 1;
            return true;
        }
        return commit_diplomacy_formation(state);
    }

    bool commit_diplomacy_formation(::State& state) {
        DiplomacyState& ds = state.diplomacy_state;
        if (ds.phase != DiplomacyState::Phase::choose_pop_track) return false;
        if (ds.player_id >= state.players.size() || ds.partner_id >= state.players.size()) return false;

        const uint8_t proposer_slot = find_free_ambassador_slot(state.players[ds.player_id]);
        const uint8_t partner_slot = find_free_ambassador_slot(state.players[ds.partner_id]);
        if (proposer_slot == NO_SLOT || partner_slot == NO_SLOT) {
            ::Player& p = state.players[ds.player_id];
            ::Player& q = state.players[ds.partner_id];
            if (p.resources.gold_prod < kPopTrackMax) ++p.resources.gold_prod;
            else if (p.resources.science_prod < kPopTrackMax) ++p.resources.science_prod;
            else if (p.resources.materials_prod < kPopTrackMax) ++p.resources.materials_prod;
            if (q.resources.gold_prod < kPopTrackMax) ++q.resources.gold_prod;
            else if (q.resources.science_prod < kPopTrackMax) ++q.resources.science_prod;
            else if (q.resources.materials_prod < kPopTrackMax) ++q.resources.materials_prod;
            ds = DiplomacyState{};
            return false;
        }

        // Write Ambassador Tiles. Slot kind is never mutated (per rulebook p.14).
        ReputationSlot& ps = state.players[ds.player_id].reputation_track[proposer_slot];
        ps.holds_ambassador = true;
        ps.ambassador_from = ds.partner_id;
        ps.rep_value = ReputationTiles::NONE;
        ps.pending_track_choice = false;

        ReputationSlot& qs = state.players[ds.partner_id].reputation_track[partner_slot];
        qs.holds_ambassador = true;
        qs.ambassador_from = ds.player_id;
        qs.rep_value = ReputationTiles::NONE;
        qs.pending_track_choice = false;

        if (state.players[ds.player_id].ambassador_tiles_held < 255) {
            ++state.players[ds.player_id].ambassador_tiles_held;
        }
        if (state.players[ds.partner_id].ambassador_tiles_held < 255) {
            ++state.players[ds.partner_id].ambassador_tiles_held;
        }

        ds = DiplomacyState{};
        return true;
    }

    // ── Fix #2, #3, #4: Traitor Tile transfer, full ship scan, multi-partner ──
    namespace {
        // As the bot (breakRelationsBetween): an Ambassador in a mixed slot then
        // moves into the Ambassador-only slot that the broken one leaves.
        void remove_ambassador(::Player& player, uint8_t from) {
            for (ReputationSlot& slot : player.reputation_track) {
                if (!slot.holds_ambassador || slot.ambassador_from != from) continue;
                slot.holds_ambassador = false;
                slot.ambassador_from = NO_PLAYER;
                slot.rep_value = ReputationTiles::NONE;
                slot.pending_track_choice = true;
                if (player.ambassador_tiles_held > 0) --player.ambassador_tiles_held;
                if (player.ambassador_tiles_pending_return < 255) ++player.ambassador_tiles_pending_return;
                if (slot.kind != ReputationSlotKind::AMBASSADOR_ONLY) return;
                for (ReputationSlot& other : player.reputation_track) {
                    if (other.holds_ambassador && other.kind == ReputationSlotKind::AMBASSADOR_OR_REP) {
                        std::swap(slot.holds_ambassador, other.holds_ambassador);
                        std::swap(slot.ambassador_from, other.ambassador_from);
                        std::swap(slot.pending_track_choice, other.pending_track_choice);
                        return;
                    }
                }
                return;
            }
        }
    }  // namespace

    bool break_all_diplomacy_for(::State& state, uint8_t aggressor) {
        if (aggressor >= state.players.size()) return false;
        ::Player& agg = state.players[aggressor];
        if (agg.eliminated) return false;

        // Fix #3: Scan ALL of the aggressor's ships (rulebook p.14: "at the
        // end of your Action") for co-location with any diplomatic partner.
        std::array<bool, MAX_PLAYERS> partners_to_break{};
        for (uint8_t p = 0; p < state.players.size(); ++p) {
            if (p == aggressor) continue;
            if (state.players[p].eliminated) continue;
            if (!has_ambassador_from(agg, p)) continue;

            bool co_located = false;
            for (const Unit& u : state.unit_registry) {
                if (u.player_id != aggressor) continue;
                if (u.sector_id == 0) continue;
                if (sector_controlled_by(state, p, u.sector_id) ||
                    sector_has_opponent_ship(state, p, u.sector_id)) {
                    co_located = true;
                    break;
                }
            }
            if (co_located) partners_to_break[p] = true;
        }

        bool any_broken = false;
        for (uint8_t p = 0; p < state.players.size(); ++p) {
            if (!partners_to_break[p]) continue;

            remove_ambassador(agg, p);
            remove_ambassador(state.players[p], aggressor);

            any_broken = true;
        }

        if (any_broken) {
            // Fix #2: clear previous holder before assigning (rulebook p.15:
            // "receives the Traitor Tile from its previous holder or the supply").
            for (auto& player : state.players) {
                if (player.id != aggressor) {
                    player.traitor_held = false;
                }
            }
            agg.traitor_held = true;

            // Fix #4: enqueue ALL pending returns. Find the first player
            // (aggressor or partner) with a pending_track_choice.
            state.diplomacy_state = DiplomacyState{};
            state.diplomacy_state.phase = DiplomacyState::Phase::choose_return_track;
            // Scan all players for the first pending return. Set return_side=0
            // for the owner of the first pending slot.
            uint8_t first_pending = NO_PLAYER;
            for (uint8_t p = 0; p < state.players.size(); ++p) {
                for (const auto& slot : state.players[p].reputation_track) {
                    if (slot.pending_track_choice) {
                        first_pending = p;
                        break;
                    }
                }
                if (first_pending != NO_PLAYER) break;
            }
            if (first_pending != NO_PLAYER) {
                state.diplomacy_state.player_id = first_pending;
                state.diplomacy_state.return_side = 0;
                // partner_id is unused in the multi-partner model; we scan
                // globally on every resolve.
                state.diplomacy_state.partner_id = NO_PLAYER;
            } else {
                state.diplomacy_state = DiplomacyState{};
            }
        }
        return any_broken;
    }

    // ── Fix #4: multi-partner aware return-track resolution ───────────────────
    bool execute_choose_return_track(::State& state, uint8_t player_id, PopTrack track) {
        DiplomacyState& ds = state.diplomacy_state;
        if (ds.phase != DiplomacyState::Phase::choose_return_track) return false;
        if (player_id >= state.players.size()) return false;
        ::Player& player = state.players[player_id];

        int pending_idx = -1;
        for (size_t i = 0; i < player.reputation_track.size(); ++i) {
            if (player.reputation_track[i].pending_track_choice) {
                pending_idx = static_cast<int>(i);
                break;
            }
        }
        if (pending_idx < 0) {
            ds = DiplomacyState{};
            return false;
        }

        if (!increment_track(player, track)) return false;
        ReputationSlot& slot = player.reputation_track[pending_idx];
        slot.pending_track_choice = false;
        if (player.ambassador_tiles_pending_return > 0) {
            --player.ambassador_tiles_pending_return;
        }

        // Scan all players for remaining pending slots to decide next actor.
        uint8_t next_pending = NO_PLAYER;
        for (uint8_t p = 0; p < state.players.size(); ++p) {
            for (const auto& s : state.players[p].reputation_track) {
                if (s.pending_track_choice) {
                    next_pending = p;
                    break;
                }
            }
            if (next_pending != NO_PLAYER) break;
        }

        if (next_pending != NO_PLAYER) {
            ds.player_id = next_pending;
            ds.return_side = 0;
            ds.partner_id = NO_PLAYER;
        } else {
            ds = DiplomacyState{};
        }
        return true;
    }

    uint8_t pending_return_track_player(const ::State& state) {
        if (state.diplomacy_state.phase != DiplomacyState::Phase::choose_return_track) {
            return NO_PLAYER;
        }
        return state.diplomacy_state.player_id;
    }
}  // namespace open_spiel::eclipse
