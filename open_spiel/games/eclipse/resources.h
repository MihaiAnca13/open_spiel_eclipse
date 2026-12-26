//
// Created by Mihai on 28/05/2026.
//

#ifndef ECLIPSE_RESOURCES_H
#define ECLIPSE_RESOURCES_H

#include <array>
#include <cstdint>
#include <nlohmann/json.hpp>

struct Resources {
    uint8_t gold, science, materials;
    uint8_t gold_prod, science_prod, materials_prod;
};

NLOHMANN_DEFINE_TYPE_NON_INTRUSIVE(Resources, gold, science, materials, gold_prod, science_prod, materials_prod);

enum class Species : uint8_t {
    ERIDANI_EMPIRE = 0,
    HYDRAN_PROGRESS = 1,
    PLANTA = 2,
    DESCENDANTS_OF_DRACO = 3,
    MECHANEMA = 4,
    ORION_HEGEMONY = 5,
    TERRAN_FACTIONS = 6,  // Terran Directorate
    TERRAN_ALLIANCE = 7,
    TERRAN_CONGLOMERATE = 8,
    TERRAN_FEDERATION = 9,
    TERRAN_REPUBLIC = 10,
    TERRAN_UNION = 11,
    MAGELLAN = 12,
    LYRA = 13,
    EXILES = 14,
    RHO_INDI = 15
};

NLOHMANN_JSON_SERIALIZE_ENUM(Species, {
    {Species::ERIDANI_EMPIRE, "Eridani Empire"},
    {Species::HYDRAN_PROGRESS, "Hydran Progress"},
    {Species::PLANTA, "Planta"},
    {Species::DESCENDANTS_OF_DRACO, "Descendants of Draco"},
    {Species::MECHANEMA, "Mechanema"},
    {Species::ORION_HEGEMONY, "Orion Hegemony"},
    {Species::TERRAN_FACTIONS, "Terran Factions"},
    {Species::TERRAN_ALLIANCE, "Terran Alliance"},
    {Species::TERRAN_CONGLOMERATE, "Terran Conglomerate"},
    {Species::TERRAN_FEDERATION, "Terran Federation"},
    {Species::TERRAN_REPUBLIC, "Terran Republic"},
    {Species::TERRAN_UNION, "Terran Union"},
    {Species::MAGELLAN, "Wardens of Magellan"},
    {Species::LYRA, "Enlightened of Lyra"},
    {Species::EXILES, "The Exiles"},
    {Species::RHO_INDI, "Rho Indi Syndicate"}
});

inline constexpr std::array<Species, 16> ALL_SPECIES = {
    Species::ERIDANI_EMPIRE, Species::HYDRAN_PROGRESS, Species::PLANTA,
    Species::DESCENDANTS_OF_DRACO, Species::MECHANEMA,
    Species::ORION_HEGEMONY, Species::TERRAN_FACTIONS,
    Species::TERRAN_ALLIANCE, Species::TERRAN_CONGLOMERATE,
    Species::TERRAN_FEDERATION, Species::TERRAN_REPUBLIC,
    Species::TERRAN_UNION, Species::MAGELLAN, Species::LYRA, Species::EXILES,
    Species::RHO_INDI
};

#endif //ECLIPSE_RESOURCES_H
