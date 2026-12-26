//
// Created by Mihai on 25/05/2026.
//

#ifndef ECLIPSE_SPECIES_H
#define ECLIPSE_SPECIES_H
#include "resources.h"
#include "actions.h"
#include "tech.h"
#include "types.h"

struct SpeciesReputationTrack {
    uint8_t count = 0;
    open_spiel::eclipse::ReputationSlotKind slots[5] = {
        open_spiel::eclipse::ReputationSlotKind::AMBASSADOR_OR_REP,
        open_spiel::eclipse::ReputationSlotKind::AMBASSADOR_OR_REP,
        open_spiel::eclipse::ReputationSlotKind::AMBASSADOR_OR_REP,
        open_spiel::eclipse::ReputationSlotKind::AMBASSADOR_OR_REP,
        open_spiel::eclipse::ReputationSlotKind::AMBASSADOR_OR_REP
    };
};

struct SpeciesData {
    const char* name;
    Resources starting_resources;
    ActionActivations activations;
    int starting_sector;
    int starting_disk_penalty; // Eridani specific
    uint64_t starting_techs;   // Use your TechBit enum
    int trade_rate;            // Standard is 3, Hegemony is 4
    uint8_t starting_colony_ships;
    SpeciesReputationTrack reputation_track;
    // Double-sided Species Board: two factions on one board never share a game.
    uint8_t board;
};

// Values follow the bot's data/factions.json. Indexed by Species.
inline constexpr auto kRepMixed = open_spiel::eclipse::ReputationSlotKind::AMBASSADOR_OR_REP;
inline constexpr auto kRepAmb = open_spiel::eclipse::ReputationSlotKind::AMBASSADOR_ONLY;
inline constexpr auto kRepOnly = open_spiel::eclipse::ReputationSlotKind::REP_ONLY;

// {name, {money, science, materials}, {explore, research, upgrade, build, move,
//  influence}, home sector, disc penalty, techs, trade rate, colony ships,
//  reputation track, board}
static const SpeciesData SPECIES_TABLE[] = {
    {"Eridani Empire", {26, 2, 4}, {1, 1, 2, 2, 2, 2}, 222, 2,
     static_cast<uint64_t>(TechBit::GAUSS_SHIELD) | static_cast<uint64_t>(TechBit::FUSION_DRIVE) | static_cast<uint64_t>(TechBit::PLASMA_CANNON),
     3, 3, {4, {kRepMixed, kRepMixed, kRepMixed, kRepMixed}}, 1},
    {"Hydran Progress", {2, 6, 2}, {1, 2, 2, 2, 2, 2}, 224, 0,
     static_cast<uint64_t>(TechBit::ADVANCED_LABS),
     3, 3, {4, {kRepAmb, kRepMixed, kRepMixed, kRepMixed}}, 0},
    {"Planta", {2, 3, 4}, {2, 1, 2, 2, 2, 2}, 226, 0,
     static_cast<uint64_t>(TechBit::STARBASE),
     3, 4, {4, {kRepAmb, kRepMixed, kRepMixed, kRepMixed}}, 5},
    {"Descendants of Draco", {2, 4, 3}, {1, 1, 2, 2, 2, 2}, 228, 0,
     static_cast<uint64_t>(TechBit::FUSION_DRIVE),
     3, 3, {4, {kRepMixed, kRepMixed, kRepMixed, kRepMixed}}, 3},
    {"Mechanema", {3, 3, 4}, {1, 1, 3, 3, 2, 2}, 230, 0,
     static_cast<uint64_t>(TechBit::POSITRON_COMPUTER),
     3, 3, {4, {kRepMixed, kRepMixed, kRepMixed, kRepMixed}}, 4},
    {"Orion Hegemony", {3, 3, 4}, {1, 1, 2, 2, 2, 2}, 232, 0,
     static_cast<uint64_t>(TechBit::NEUTRON_BOMBS) | static_cast<uint64_t>(TechBit::GAUSS_SHIELD),
     4, 3, {5, {kRepMixed, kRepMixed, kRepMixed, kRepMixed, kRepMixed}}, 2},
    {"Terran Factions", {3, 3, 4}, {1, 1, 2, 2, 3, 2}, 221, 0,
     static_cast<uint64_t>(TechBit::STARBASE),
     2, 3, {5, {kRepAmb, kRepMixed, kRepMixed, kRepMixed, kRepMixed}}, 1},
    {"Terran Alliance", {3, 3, 4}, {1, 1, 2, 2, 3, 2}, 231, 0,
     static_cast<uint64_t>(TechBit::STARBASE),
     2, 3, {5, {kRepAmb, kRepMixed, kRepMixed, kRepMixed, kRepMixed}}, 2},
    {"Terran Conglomerate", {3, 3, 4}, {1, 1, 2, 2, 3, 2}, 229, 0,
     static_cast<uint64_t>(TechBit::STARBASE),
     2, 3, {5, {kRepAmb, kRepMixed, kRepMixed, kRepMixed, kRepMixed}}, 4},
    {"Terran Federation", {3, 3, 4}, {1, 1, 2, 2, 3, 2}, 223, 0,
     static_cast<uint64_t>(TechBit::STARBASE),
     2, 3, {5, {kRepAmb, kRepMixed, kRepMixed, kRepMixed, kRepMixed}}, 0},
    {"Terran Republic", {3, 3, 4}, {1, 1, 2, 2, 3, 2}, 227, 0,
     static_cast<uint64_t>(TechBit::STARBASE),
     2, 3, {5, {kRepAmb, kRepMixed, kRepMixed, kRepMixed, kRepMixed}}, 3},
    {"Terran Union", {3, 3, 4}, {1, 1, 2, 2, 3, 2}, 225, 0,
     static_cast<uint64_t>(TechBit::STARBASE),
     2, 3, {5, {kRepAmb, kRepMixed, kRepMixed, kRepMixed, kRepMixed}}, 5},
    {"Wardens of Magellan", {2, 2, 3}, {1, 1, 2, 2, 2, 2}, 233, 0,
     static_cast<uint64_t>(TechBit::FUSION_SOURCE),
     3, 3, {4, {kRepMixed, kRepMixed, kRepMixed, kRepMixed}}, 6},
    {"Enlightened of Lyra", {2, 4, 3}, {1, 1, 2, 2, 2, 2}, 238, 0,
     static_cast<uint64_t>(TechBit::FUSION_SOURCE),
     3, 3, {4, {kRepMixed, kRepMixed, kRepMixed, kRepMixed}}, 7},
    {"The Exiles", {3, 2, 4}, {1, 1, 2, 2, 2, 2}, 234, 0,
     static_cast<uint64_t>(TechBit::CLOAKING_DEVICE) | static_cast<uint64_t>(TechBit::ORBITAL),
     3, 4, {4, {kRepMixed, kRepMixed, kRepMixed, kRepMixed}}, 8},
    {"Rho Indi Syndicate", {2, 3, 3}, {1, 1, 2, 2, 4, 2}, 236, 0,
     static_cast<uint64_t>(TechBit::STARBASE) | static_cast<uint64_t>(TechBit::GAUSS_SHIELD),
     3, 2, {5, {kRepMixed, kRepMixed, kRepOnly, kRepOnly, kRepOnly}}, 9},
};

#endif //ECLIPSE_SPECIES_H
