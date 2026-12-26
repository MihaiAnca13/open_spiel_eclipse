// Position -> tokens, pairs and move descriptions. Reads nothing `viewer` cannot
// know: no face-down discovery identities, bag order, rival reputation values or
// drawn tiles, or which outer tiles were removed at setup.
#include "az/encode.h"

#include <algorithm>
#include <cstring>
#include <string>

#include "open_spiel/games/eclipse/action_ids.h"
#include "open_spiel/games/eclipse/species.h"
#include "open_spiel/games/eclipse/systems/actions/bonus.h"
#include "open_spiel/games/eclipse/systems/actions/build.h"
#include "open_spiel/games/eclipse/systems/actions/diplomacy.h"
#include "open_spiel/games/eclipse/systems/actions/explore.h"
#include "open_spiel/games/eclipse/systems/actions/research.h"
#include "open_spiel/games/eclipse/systems/scoring.h"
#include "open_spiel/games/eclipse/systems/upkeep.h"
#include "open_spiel/games/eclipse/warped_universe/adjacency.h"
#include "open_spiel/spiel_utils.h"

namespace eclipse_az {

const int kTokenWidth[kTokenTypes] = {kGlobalW, kPlayerW, kHexW, kShipsW, kBlueprintW, kTechW};
const int kMoveKinds = kMoveKindCount;
const int kMoveWidth = kMoveW;

}  // namespace eclipse_az
namespace open_spiel::eclipse {
int ReputationValueFor(ShipType t);  // combat.cpp, no header
}
namespace eclipse_az {
namespace {

using namespace open_spiel::eclipse;

constexpr int kNpc = kPlayers;        // owner slot of NPC ships
constexpr int kOwners = kPlayers + 1;
constexpr uint8_t kNone = 255;
constexpr int kSectorIds = 512;
constexpr int kTechs = TECH_TOTAL;
constexpr int kParts = sizeof(SHIP_PART_TABLE) / sizeof(SHIP_PART_TABLE[0]);
constexpr int kSpeciesCount = sizeof(SPECIES_TABLE) / sizeof(SPECIES_TABLE[0]);
static_assert(kParts < kPartIdW && kSpeciesCount <= kSpeciesW && kTechs <= kTechIdW);
static_assert(MINOR_SPECIES_COUNT <= kMinorW && kShipTypeW >= 7);

inline void Put(float* f, int i, float x, float unit = 1.0f) {
  f[i] = std::min(4.0f, std::max(-4.0f, x / unit));
}
inline void Hot(float* f, int base, int i, int n) {
  if (i >= 0 && i < n) f[base + i] = 1.0f;
}

void PutStats(float* f, const ShipStats& s) {
  Put(f, kStInit, s.initiative, 8);
  Put(f, kStComputer, s.computer, 8);
  Put(f, kStShield, s.shield, 8);
  Put(f, kStHull, s.hull, 8);
  Put(f, kStDrive, s.movement, 8);
  Put(f, kStEnergy, s.energy_net, 16);
  for (int c = 0; c < kColors; ++c) {
    Put(f, kStCannon + c, s.cannons[c], 8);
    Put(f, kStMissile + c, s.missiles[c], 8);
  }
}

const ShipPart* PartOf(ShipPartId id) {
  const int i = static_cast<int>(id) - 1;
  return i >= 0 && i < kParts ? &SHIP_PART_TABLE[i] : nullptr;
}

// Constant facts about tiles, parts and techs, computed once.
struct Tables {
  float tile[kSectorIds][kTileW] = {};  // edges are written per rotation
  float part[kPartIdW][kPartW] = {};
  float tech[kTechs][kTechW] = {};
  uint16_t ring[3][32] = {};            // sector ids in bag-bit order
  int ring_size[3] = {};

  Tables() {
    for (const SectorDefinition& d : SECTOR_TABLE) {
      float* f = tile[d.sector_id];
      for (const PlanetSlot& s : d.slots) f[kTlPlanets + static_cast<int>(s.type)] += 0.25f;
      Put(f, kTlPoints, d.points, 4);
      f[kTlArtifact] = d.has_artifact;
      Put(f, kTlAncients, d.starting_ancients, 2);
      f[kTlGuardian] = d.has_guardian;
      f[kTlGcds] = d.is_gcds;
      f[kTlPortal] = d.has_warp_portal;
      f[kTlDiscovery] = d.start_with_discovery;
      Hot(f, kTlType, static_cast<int>(d.type), 7);
      f[kTlPulsar] = d.feature == SectorFeature::PULSAR;
      f[kTlBlackHole] = d.feature == SectorFeature::BLACK_HOLE;
      f[kTlBlackHole + 1] = d.feature == SectorFeature::BLACK_HOLE_BORDER;
      f[kTlSupernova] = d.feature == SectorFeature::SUPERNOVA;
      f[kTlExploded] = d.feature == SectorFeature::EXPLODED;
      f[kTlNebula] = d.feature == SectorFeature::NEBULA;
    }
    for (int r = 0; r < 3; ++r) {
      const SectorType type = r == 0 ? SectorType::INNER : r == 1 ? SectorType::MIDDLE : SectorType::OUTER;
      while (uint16_t id = ring_bit_to_sector_id(type, ring_size[r])) {
        SPIEL_CHECK_LT(ring_size[r], r == 0 ? 16 : 32);
        ring[r][ring_size[r]++] = id;
      }
    }
    for (const ShipPart& p : SHIP_PART_TABLE) {
      ShipStats s;
      s.initiative = p.net_initiative;
      s.computer = p.added_computer;
      s.shield = p.added_shield;
      s.hull = p.added_hull;
      s.movement = p.added_movement;
      s.energy_net = p.net_energy;
      const int c = static_cast<int>(p.die_color);
      if (c < kColors) (p.is_missile ? s.missiles : s.cannons)[c] = p.die_amount;
      float* f = part[static_cast<int>(p.id)];
      PutStats(f, s);
      f[kPtPresent] = 1;
      f[kPtDiscovery] = p.is_discovery;
      f[kPtJump] = p.id == ShipPartId::JUMP_DRIVE;
      f[kPtMorph] = p.id == ShipPartId::MORPH_SHIELD;
    }
    for (int i = 0; i < kTechs; ++i) {
      const TechDefinition& d = TECH_TABLE[i];
      float* f = tech[i];
      f[kTId + i] = 1;
      f[kTTrack + static_cast<int>(d.category)] = 1;
      Put(f, kTBaseCost, d.base_cost, 16);
      Put(f, kTMinCost, d.min_cost, 16);
      Put(f, kTCopies, d.copies, 5);
      for (const ShipPart& p : SHIP_PART_TABLE) {
        if (!p.is_discovery && p.required_tech.tech == d.bit) {
          std::memcpy(f + kTPart, part[static_cast<int>(p.id)], sizeof(part[0]));
        }
      }
      const TechBit unlocks[8] = {TechBit::STARBASE, TechBit::ORBITAL, TechBit::MONOLITH,
                                  TechBit::ADVANCED_ECONOMY, TechBit::ADVANCED_LABS,
                                  TechBit::ADVANCED_MINING, TechBit::WARP_PORTAL,
                                  TechBit::WORMHOLE_GENERATOR};
      for (int u = 0; u < 8; ++u) f[kTUnlocks + u] = d.bit == unlocks[u];
    }
  }
};
const Tables& T() {
  static const Tables t;
  return t;
}

// The community modules change two parts' initiative, as Blueprint::recompute does.
void PutPart(float* f, ShipPartId id, bool community) {
  std::memcpy(f, T().part[static_cast<int>(id)], sizeof(T().part[0]));
  if (!community) return;
  if (id == ShipPartId::IMPROVED_HULL) f[kStInit] -= 0.125f;
  if (id == ShipPartId::PHASE_SHIELD) f[kStInit] += 0.125f;
}
void PutTile(float* f, uint16_t sector_id, int rotation) {
  if (sector_id == 0 || sector_id >= kSectorIds) return;
  std::memcpy(f, T().tile[sector_id], sizeof(T().tile[0]));
  const SectorDefinition* def = get_sector_definition(sector_id);
  const uint8_t edges = rotate_edge_mask(def->wormholes_mask, rotation);
  for (int d = 0; d < 6; ++d) f[kTlEdges + d] = has_edge(edges, d);
}

int Production(int cubes) { return POPULATION_PRODUCTION_TABLE[std::clamp(cubes, 0, 12)]; }
int Upkeep(int discs_out) { return INFLUENCE_UPKEEP_TABLE[std::clamp(discs_out, 0, total_influence_discs)]; }
int DiscsOut(const ::Player& p) {
  return p.disks_on_actions + p.disks_on_reactions + p.disks_on_sectors +
         SPECIES_TABLE[static_cast<int>(p.species_id)].starting_disk_penalty - p.extra_influence_discs;
}
int TrackVp(int tiles) { return tiles >= 7 ? 5 : tiles == 6 ? 3 : tiles == 5 ? 2 : tiles == 4; }
int RepTileCount(const ::Player& p) {
  int n = 0;
  for (const auto& s : p.reputation_track) n += !s.holds_ambassador && s.rep_value != ReputationTiles::NONE;
  return n;
}

struct Hex {
  const Sector* sector;          // null for an empty, explorable hex
  const SectorDefinition* def;
  uint8_t cell, edges;
  bool portal;
  int16_t nb[6];                 // GetAdjacency neighbour's hex index or -1
  uint8_t opp[6];                // the neighbour's edge that faces back
  uint8_t ships[kOwners], movers[kOwners];  // movers: all but the GCDS, i.e. ships that pin
  uint8_t ancients, can_leave;   // can_leave: bit per player
  bool gcds, contested, frontier;
  uint32_t first[kOwners];       // earliest ship's arrival; matters again if control is given up
  uint32_t entry[kOwners];       // fight order: NPC 0, controller 1, else 2 + earliest ship
  uint8_t pinned[kOwners];       // opponent ships counting against this owner
};

bool OffBoard(const Unit& u) {
  return u.sector_id == BLACK_HOLE_SECTOR || u.sector_id == BLACK_HOLE_BORDER_SECTOR;
}

// ResolveSupernova's rule: two dice (1s and 6s miss) plus the owner's best tech
// track must reach the round number.
float ExplodeOdds(const ::State& s, const Sector& sec) {
  int tech = 0;
  if (sec.owner_id < kPlayers) {
    const ::Player& p = s.players[sec.owner_id];
    tech = std::max({__builtin_popcountll(p.researched_techs_military),
                     __builtin_popcountll(p.researched_techs_grid),
                     __builtin_popcountll(p.researched_techs_nano)});
  }
  static constexpr int kFace[6] = {0, 2, 3, 4, 5, 0};
  int explode = 0;
  for (int a : kFace) {
    for (int b : kFace) explode += a + b + tech < s.current_round;
  }
  return explode / 36.0f;
}

struct Group {
  uint16_t sector;
  uint8_t owner, type, damage, flags, hex, count, unit;
  uint16_t retreat_to;
};
enum { kActive = 1, kWarping = 2, kRetreats = 4, kSwallowed = 8 };

// Everything derived from the board that several writers need.
struct Position {
  const ::State& s;
  const EclipseState& state;
  const int viewer;
  int nhex = 0, ngroup = 0, nbp = 0, ntech = 0;
  Hex hex[GALAXY_CELL_COUNT];
  int16_t hex_of_cell[GALAXY_CELL_COUNT];
  int16_t hex_of_sector[kSectorIds];
  uint8_t can_explore[GALAXY_CELL_COUNT] = {};
  uint8_t can_explore_gen[GALAXY_CELL_COUNT] = {};  // as if every seat had the Generator
  uint32_t unseen_tiles[3] = {};  // per ring: not yet seen by anyone, as bits of T().ring
  uint8_t tiles_left[3];
  Group group[128];
  uint8_t group_of_unit[128];
  uint8_t npc_bp[3] = {kNone, kNone, kNone};  // token offset among blueprints
  uint8_t tech[kTechs];
  uint8_t tech_token[kTechs];
  uint8_t units[kOwners][7] = {};  // ships on the board per owner and type
  uint8_t unseen[kTechs] = {};     // copies in the tech bag
  int offset[kTokenTypes];

  int Rel(int id) const {  // 0..3 seat, 4 NPC, 5 none
    if (id == NPC_PLAYER_ID) return kNpc;
    return id >= 0 && id < kPlayers ? (id - viewer + kPlayers) % kPlayers : kNpc + 1;
  }
  int Abs(int rel) const { return (viewer + rel) % kPlayers; }
  uint8_t PlayerToken(int id) const {
    return id >= 0 && id < kPlayers ? offset[kPlayer] + Rel(id) : kNone;
  }
  uint8_t HexToken(int cell) const {
    return cell >= 0 && cell < GALAXY_CELL_COUNT && hex_of_cell[cell] >= 0
               ? offset[kHex] + hex_of_cell[cell] : kNone;
  }
  int HexOfSector(uint16_t id) const { return id && id < kSectorIds ? hex_of_sector[id] : -1; }
  uint8_t SectorToken(uint16_t id) const {
    const int h = HexOfSector(id);
    return h >= 0 ? offset[kHex] + h : kNone;
  }
  // Where the unit's owner stands in its hex's entry order without this ship
  // (1 = entered first, 0 = none left): what tells identical ships apart.
  int EntryRankWithout(int unit) const {
    const Unit& u = s.unit_registry[unit];
    const int owner = u.player_id == NPC_PLAYER_ID ? kNpc : u.player_id;
    uint32_t mine = UINT32_MAX;
    for (size_t i = 0; i < s.unit_registry.size(); ++i) {
      const Unit& v = s.unit_registry[i];
      if (i != static_cast<size_t>(unit) && v.player_id == u.player_id && v.sector_id == u.sector_id) {
        mine = std::min(mine, v.arrival_order);
      }
    }
    if (mine == UINT32_MAX) return 0;
    const Hex& h = hex[HexOfSector(u.sector_id)];
    int rank = 1;
    for (int o = 0; o < kOwners; ++o) rank += o != owner && h.ships[o] && h.first[o] < mine;
    return rank;
  }
  uint8_t GroupToken(int unit) const { return offset[kShips] + group_of_unit[unit]; }
  uint8_t BlueprintToken(int owner, int type) const {
    if (type < 4) return offset[kBlueprint] + Rel(owner) * 4 + type;
    return offset[kBlueprint] + npc_bp[type - 4];
  }

  Position(const EclipseState& st, int v) : s(st.RawState()), state(st), viewer(v) {
    BuildBoard();
    BuildShips();
    FindUnseenTiles();
    for (TechBit t : s.tech_bag) ++unseen[__builtin_ctzll(static_cast<uint64_t>(t)) - 1];
    for (int i = 0; i < kTechs; ++i) {
      if (s.tech_tray[i]) {
        tech_token[i] = ntech;
        tech[ntech++] = i;
      }
    }
    const int count[kTokenTypes] = {1, kPlayers, nhex, ngroup, nbp, ntech};
    int at = 0;
    for (int t = 0; t < kTokenTypes; ++t) {
      offset[t] = at;
      at += count[t];
    }
    SPIEL_CHECK_LE(at, kMaxTokens);
  }

  void BuildBoard() {
    // Occupied cells first, so ships and pins are known before explore zones.
    Hex placed[64];
    int nplaced = 0;
    std::memset(hex_of_sector, -1, sizeof(hex_of_sector));
    int16_t placed_of_cell[GALAXY_CELL_COUNT];
    for (int cell = 0; cell < GALAXY_CELL_COUNT; ++cell) {
      placed_of_cell[cell] = -1;
      const HexCoord c = index_to_hex(cell);
      const Sector& sec = s.galaxy.at(c.q, c.r);
      if (sec.sector_id == 0) continue;
      SPIEL_CHECK_LT(nplaced, 64);
      Hex& h = placed[nplaced] = Hex{};
      h.sector = &sec;
      h.def = get_sector_definition(sec.sector_id);
      SPIEL_CHECK_TRUE(h.def != nullptr);
      h.cell = cell;
      h.edges = rotate_edge_mask(h.def->wormholes_mask, sec.rotation);
      h.portal = h.def->has_warp_portal || sec.player_warp_portal_vp > 0;
      placed_of_cell[cell] = nplaced;
      hex_of_sector[sec.sector_id] = nplaced++;
    }
    for (const Unit& u : s.unit_registry) {
      const int i = HexOfSector(u.sector_id);
      if (i < 0) continue;  // destroyed or in a Black Hole
      Hex& h = placed[i];
      const int o = u.player_id == NPC_PLAYER_ID ? kNpc : u.player_id;
      ++h.ships[o];
      const uint32_t entry = o == kNpc ? 0 : o == h.sector->owner_id ? 1 : 2 + u.arrival_order;
      if (h.ships[o] == 1 || entry < h.entry[o]) h.entry[o] = entry;
      if (h.ships[o] == 1 || u.arrival_order < h.first[o]) h.first[o] = u.arrival_order;
      if (u.type == ShipType::GCDS) h.gcds = true;
      else ++h.movers[o];
      if (u.type == ShipType::ANCIENT) ++h.ancients;
    }
    bool draco[kPlayers], cloak[kPlayers], generator[kPlayers];
    for (int p = 0; p < kPlayers; ++p) {
      const ::Player& pl = s.players[p];
      draco[p] = pl.species_id == Species::DESCENDANTS_OF_DRACO;
      cloak[p] = pl.has_tech(TechBit::CLOAKING_DEVICE);
      generator[p] = pl.has_wormhole_generator();
    }
    for (int i = 0; i < nplaced; ++i) {
      Hex& h = placed[i];
      int total = 0, present = 0;
      for (int o = 0; o < kOwners; ++o) {
        total += h.movers[o];
        present += h.ships[o] > 0;
      }
      // Ancients and the Descendants of Draco coexist.
      if (h.ancients && h.ancients == h.ships[kNpc]) {
        bool fought = false;
        for (int p = 0; p < kPlayers; ++p) fought |= h.ships[p] && !draco[p];
        if (!fought) --present;
      }
      h.contested = present > 1;
      for (int p = 0; p < kPlayers; ++p) {
        int opp = total - h.movers[p];
        if (draco[p]) opp -= h.ancients;
        h.pinned[p] = cloak[p] ? opp / 2 : opp;
        if (!h.gcds && h.movers[p] > h.pinned[p]) h.can_leave |= 1 << p;
      }
    }
    // Explore zones: the same rule as legal_explore_zones, without allocating.
    const bool ring_open[3] = {ring_bag_value(s, SectorType::INNER) != 0,
                               ring_bag_value(s, SectorType::MIDDLE) != 0,
                               ring_bag_value(s, SectorType::OUTER) != 0};
    for (int i = 0; i < nplaced; ++i) {
      Hex& h = placed[i];
      AdjacencyResult adj[6];
      for (int d = 0; d < 6; ++d) {
        adj[d] = GetAdjacency(s, index_to_hex(h.cell), d);
        h.frontier |= has_edge(h.edges, d) && IsExplorableSlot(s, adj[d].to.q, adj[d].to.r);
      }
      for (int p = 0; p < kPlayers; ++p) {
        if (s.players[p].eliminated) continue;
        if (h.sector->owner_id != p && !(h.can_leave >> p & 1)) continue;
        for (int d = 0; d < 6; ++d) {
          const int q = adj[d].to.q, r = adj[d].to.r;
          if (!IsExplorableSlot(s, q, r)) continue;
          const int cell = hex_to_index(q, r);
          const int ring = std::min(std::max(hex_distance(0, 0, q, r) - 1, 0), 2);
          if (!ring_open[ring]) continue;
          can_explore_gen[cell] |= 1 << p;
          if (generator[p] || has_edge(h.edges, d)) can_explore[cell] |= 1 << p;
        }
      }
    }
    const ExploreState& es = s.explore_state;
    const int zone = es.phase != ExplorePhase::inactive && es.phase != ExplorePhase::choose_zone
                         ? hex_to_index(es.zone_q, es.zone_r) : -1;
    for (int cell = 0; cell < GALAXY_CELL_COUNT; ++cell) {
      hex_of_cell[cell] = -1;
      const int i = placed_of_cell[cell];
      if (i >= 0) {
        hex_of_sector[placed[i].sector->sector_id] = nhex;
        hex[nhex] = placed[i];
      } else if (can_explore_gen[cell] || cell == zone) {
        hex[nhex] = Hex{};
        hex[nhex].cell = cell;
      } else {
        continue;
      }
      hex_of_cell[cell] = nhex++;
    }
    for (int i = 0; i < nhex; ++i) {
      const HexCoord c = index_to_hex(hex[i].cell);
      for (int d = 0; d < 6; ++d) {
        const AdjacencyResult adj = GetAdjacency(s, c, d);
        hex[i].nb[d] = in_galaxy_bounds(adj.to.q, adj.to.r) ? hex_of_cell[hex_to_index(adj.to.q, adj.to.r)] : -1;
        hex[i].opp[d] = adj.opposite_edge;
      }
    }
  }

  // Middle and outer bags are never read beyond their height.
  void FindUnseenTiles() {
    const ExploreState& es = s.explore_state;
    // Exploded Supernovas are public. With one of two exploded and both gone the
    // engine does not say which, so both stay "unseen".
    int exploded = 0, gone = 0;
    for (int i = 0; i < nhex; ++i) exploded += hex[i].sector && hex[i].sector->sector_id == 390;
    for (uint16_t id : {397, 398}) gone += HexOfSector(id) < 0;
    for (int ring = 1; ring < 3; ++ring) {
      const uint32_t discard = ring == 1 ? s.sector_discard_middle : s.sector_discard_outer;
      for (int b = 0; b < T().ring_size[ring]; ++b) {
        const uint16_t id = T().ring[ring][b];
        bool seen = discard >> b & 1 || HexOfSector(id) >= 0;
        for (int i = 0; i < es.drawn_count; ++i) seen |= es.drawn_sector_ids[i] == id;
        if (es.phase != ExplorePhase::inactive) seen |= es.selected_sector_id == id;
        const SectorFeature feature = get_sector_definition(id)->feature;
        seen |= feature != SectorFeature::NONE && !s.options.galactic_events;  // not in this game
        seen |= feature == SectorFeature::SUPERNOVA && exploded == gone;
        unseen_tiles[ring] |= static_cast<uint32_t>(!seen) << b;
      }
    }
    // An empty bag is refilled from the (public) discards.
    tiles_left[0] = __builtin_popcount(ring_bag_value(s, SectorType::INNER));
    tiles_left[1] = __builtin_popcount(s.sector_bag_middle ? unseen_tiles[1] : ring_bag_value(s, SectorType::MIDDLE));
    tiles_left[2] = __builtin_popcount(s.sector_bag_outer ? unseen_tiles[2] : ring_bag_value(s, SectorType::OUTER));
  }

  // Sectors wormholed to hex `i` with `edges`, split by rival and own.
  void Links(int i, uint8_t edges, int me, int* rival, int* own) const {
    *rival = *own = 0;
    for (int d = 0; d < 6; ++d) {
      const int j = hex[i].nb[d];
      if (j < 0 || !hex[j].sector || !has_edge(edges, d) || !has_edge(hex[j].edges, hex[i].opp[d])) continue;
      const int owner = hex[j].sector->owner_id;
      *own += owner == me;
      *rival += owner != me && owner < kPlayers;
    }
  }

  void BuildShips() {
    const ::MoveState& ms = s.move_state;
    const CombatState& cs = s.combat_state;
    const bool moving = ms.phase != ::MoveState::Phase::inactive;
    bool npc_present[3] = {};
    for (size_t i = 0; i < s.unit_registry.size(); ++i) {
      const Unit& u = s.unit_registry[i];
      group_of_unit[i] = kNone;
      const int h = HexOfSector(u.sector_id);
      if (h < 0 && !OffBoard(u)) continue;  // destroyed, awaiting removal
      ++units[u.player_id == NPC_PLAYER_ID ? kNpc : u.player_id][static_cast<int>(u.type)];
      if (h < 0) continue;  // in a Black Hole: described on the player token
      Group g{u.sector_id, u.player_id, static_cast<uint8_t>(u.type), u.damage, 0,
              static_cast<uint8_t>(h), 0, static_cast<uint8_t>(i), 0};
      if (moving && i == ms.active_unit_idx) g.flags |= kActive;
      if (moving && i == ms.warp_unit_idx) g.flags |= kWarping;
      if (i == s.black_hole_unit) g.flags |= kSwallowed;
      if (cs.phase != CombatState::Phase::inactive && u.sector_id == cs.active_sector_id) {
        for (int k = 0; k < cs.retreating_group_count; ++k) {
          if (cs.retreating_players[k] == u.player_id && cs.retreating_types[k] == u.type) {
            g.flags |= kRetreats;
            g.retreat_to = cs.retreating_destinations[k];
          }
        }
      }
      int k = 0;
      while (k < ngroup && !(group[k].sector == g.sector && group[k].owner == g.owner &&
                             group[k].type == g.type && group[k].damage == g.damage &&
                             group[k].flags == g.flags)) {
        ++k;
      }
      if (k == ngroup) group[ngroup++] = g;
      ++group[k].count;
      group_of_unit[i] = k;
      if (g.type >= 4) npc_present[g.type - 4] = true;
    }
    nbp = kPlayers * 4;
    for (int t = 0; t < 3; ++t) {
      if (npc_present[t]) npc_bp[t] = nbp++;
    }
  }
};

void WriteGlobal(const Position& P, float* f) {
  const ::State& s = P.s;
  Put(f, kGRound, s.current_round, 8);
  Hot(f, kGRoundHot, s.current_round, 10);
  Hot(f, kGPhase, static_cast<int>(s.current_phase), 4);
  Hot(f, kGActor, P.Rel(P.state.CurrentPlayer()), kRelW);
  const NPCDifficulty difficulty[3] = {s.gcds_difficulty, s.guardian_difficulty, s.ancient_difficulty};
  for (int i = 0; i < 3; ++i) Hot(f, kGNpcAiType + 3 * i, static_cast<int>(difficulty[i]), 3);

  const GameOptions& o = s.options;
  f[kGHyperlanes] = o.hyperlanes;
  f[kGRiftCannonRule] = o.rift_cannon;
  f[kGCommunityParts] = o.community_parts;
  f[kGCommunityRepMod] = o.community_rep_mod;
  f[kGGalacticEvents] = o.galactic_events;
  f[kGPassTurnOrder] = o.pass_turn_order;
  const auto pending = P.state.pending_random_event();
  f[kGPendingRoll] = pending == EclipseState::PendingRandomEvent::black_hole_roll;
  f[kGPendingRoll + 1] = pending == EclipseState::PendingRandomEvent::supernova_roll;
  if (s.black_hole_unit != 255) {
    const Unit& u = s.unit_registry[s.black_hole_unit];
    Hot(f, kGBlackHoleShip, static_cast<int>(u.type), 4);
    const int h = P.HexOfSector(u.sector_id);
    f[kGBlackHoleBorder] = u.sector_id == BLACK_HOLE_BORDER_SECTOR ||
                           (h >= 0 && P.hex[h].def->feature == SectorFeature::BLACK_HOLE_BORDER);
  }

  // The inner bag is exact public knowledge. For the other rings only "not seen
  // yet" is, so their bags are never read beyond their height.
  const ExploreState& es = s.explore_state;
  for (int b = 0; b < 16; ++b) {
    f[kGInnerBag + b] = s.sector_bag_inner >> b & 1;
    f[kGInnerDiscard + b] = s.sector_discard_inner >> b & 1;
  }
  for (int r = 0; r < 3; ++r) Put(f, kGTilesLeft + r, P.tiles_left[r], 16);
  for (int ring = 1; ring < 3; ++ring) {
    const int unseen_at = ring == 1 ? kGMiddleBag : kGOuterUnseen;
    const int discard_at = ring == 1 ? kGMiddleDiscard : kGOuterDiscard;
    const uint32_t discard = ring == 1 ? s.sector_discard_middle : s.sector_discard_outer;
    for (int b = 0; b < T().ring_size[ring]; ++b) {
      f[unseen_at + b] = P.unseen_tiles[ring] >> b & 1;
      f[discard_at + b] = discard >> b & 1;
    }
  }
  Put(f, kGOuterStack, __builtin_popcount(s.sector_bag_outer), 20);
  Put(f, kGTechBag, s.tech_bag.size(), 100);
  Put(f, kGDiscoveryBag, s.discovery_bag.size(), 40);
  Put(f, kGRepBag, s.reputation_tiles.size(), 33);
  for (int i = 0; i < kTechs; ++i) Put(f, kGTechUnseen + i, P.unseen[i], 5);
  for (uint8_t m : s.minor_species_pool) Hot(f, kGMinorPool, m, kMinorW);
  Put(f, kGPassed, s.pass_order.size(), 4);
  for (int i = 0; i < 30; ++i) Put(f, kGRevealedCounts + i, s.revealed_discovery_counts[i], 3);
  uint64_t shown = static_cast<uint64_t>(s.current_revealed_discovery);
  // The viewer's own Starting Sector (or Black Hole) tile awaiting its choice.
  const auto& owed = s.players[P.viewer].pending_discoveries;
  if (!owed.empty()) shown = static_cast<uint64_t>(owed[0]);
  Hot(f, kGRevealed, shown ? __builtin_ctzll(shown) : -1, 31);
  for (int a = 0; a < kPlayers; ++a) {
    for (int b = 0; b < kPlayers; ++b) {
      if (s.diplomacy_declined_this_turn_mask >> (P.Abs(a) * MAX_PLAYERS + P.Abs(b)) & 1) {
        f[kGDeclined + a * kPlayers + b] = 1;
      }
    }
  }
  if (s.minor_species_pending_track != 255) Hot(f, kGMinorPending, P.Rel(s.minor_species_pending_track), kRelW);

  f[kGShrinePlaced] = s.research_state.phase != ::ResearchState::Phase::inactive && s.research_state.shrine_placed;
  if (es.phase != ExplorePhase::inactive) {
    Hot(f, kGExPhase, static_cast<int>(es.phase), 10);
    Hot(f, kGExPlayer, P.Rel(es.player_id), kRelW);
    Put(f, kGExLeft, es.activations_remaining, 4);
    if (es.drawn_count > 0) PutTile(f + kGExDrawn0, es.drawn_sector_ids[0], 0);
    if (es.drawn_count > 1) PutTile(f + kGExDrawn1, es.drawn_sector_ids[1], 0);
    PutTile(f + kGExSelected, es.selected_sector_id, es.chosen_rotation);
    if (es.phase == ExplorePhase::discovery_upgrade) PutPart(f + kGExPart, static_cast<ShipPartId>(es.discovered_part), o.community_parts);
  }

  const auto activation = [&](int i, bool active, int left, int owner) {
    if (!active) return;
    Put(f, kGActivations + i, left, 4);
    Hot(f, kGActiveOwner, P.Rel(owner), kRelW);
  };
  const auto& rs = s.research_state;
  const auto& bs = s.build_state;
  const auto& us = s.upgrade_state;
  const auto& is = s.influence_state;
  const auto& ms = s.move_state;
  activation(0, rs.phase != ::ResearchState::Phase::inactive, rs.activations_remaining, rs.player_id);
  activation(1, bs.phase != ::BuildState::Phase::inactive, bs.activations_remaining, bs.player_id);
  activation(2, us.phase != ::UpgradeState::Phase::inactive, us.activations_remaining, us.player_id);
  activation(3, is.phase != ::InfluenceState::Phase::inactive, is.activations_remaining, is.player_id);
  if (ms.phase != ::MoveState::Phase::inactive) {
    // +1 keeps "in flight, no activations left" (a ship still stepping) visible.
    activation(4, true, ms.activations_remaining + 1, ms.player_id);
    Put(f, kGMoveSteps, ms.steps_remaining, 6);
    f[kGMoveWarp] = ms.phase == ::MoveState::Phase::choose_warp_destination;
  }
  for (const auto* queue : {&is.pending_returns, &s.upkeep_state.pending_returns}) {
    for (const PendingReturn& r : *queue) {
      f[kGReturnPlanets + static_cast<int>(r.type)] += 0.25f;
      f[kGReturnOrbitals] += r.is_orbital * 0.5f;
    }
  }
  const DiplomacyState& ds = s.diplomacy_state;
  if (ds.phase != DiplomacyState::Phase::inactive) {
    Hot(f, kGDipPhase, static_cast<int>(ds.phase), 6);
    Hot(f, kGDipProposer, P.Rel(ds.player_id), kRelW);
    Hot(f, kGDipPartner, P.Rel(ds.partner_id), kRelW);
    f[kGDipSides] = ds.rearrange_side == 1;
    f[kGDipSides + 1] = ds.pop_track_side == 1;
    f[kGDipSides + 2] = ds.return_side == 1;
  }
  if (s.upkeep_state.step != UpkeepState::Step::inactive) {
    Hot(f, kGUpkeepStep, static_cast<int>(s.upkeep_state.step), 5);
    Hot(f, kGUpkeepPlayer, P.Rel(s.upkeep_state.player_id), kRelW);
  }

  const CombatState& cs = s.combat_state;
  if (cs.phase == CombatState::Phase::inactive) return;
  const auto rel = [&](int base, int id) { if (id != kNoPlayer) Hot(f, base, P.Rel(id), kRelW); };
  Hot(f, kGCbPhase, static_cast<int>(cs.phase), 11);
  Put(f, kGCbRound, cs.engagement_round, 8);
  rel(kGCbAttacker, cs.current_attacker_id);
  rel(kGCbDefender, cs.current_defender_id);
  rel(kGCbPending, cs.pending_player);
  Hot(f, kGCbShipType, static_cast<int>(cs.active_ship_type), kShipTypeW);
  if (cs.pending_target_group_player != kNoPlayer) {
    for (int i = cs.pending_die_index; i < cs.pending_die_count; ++i) {
      f[kGCbDice + cs.pending_die_colors[i] * 7 + cs.pending_die_values[i]] += 0.125f;
    }
    if (cs.pending_die_index < cs.pending_die_count) {
      Hot(f, kGCbDieColor, cs.pending_die_colors[cs.pending_die_index], kColors);
      Hot(f, kGCbDieValue, cs.pending_die_values[cs.pending_die_index], 7);
    }
    Put(f, kGCbDieIndex, cs.pending_die_index, 16);
    Put(f, kGCbDieCount, cs.pending_die_count, 16);
    Put(f, kGCbSplitLeft, cs.pending_split_damage, 4);
    f[kGCbMissiles] = cs.pending_dice_are_missiles;
    f[kGCbPopAttack] = cs.pending_dice_pop_attack;
  }
  Put(f, kGCbPopDamage, cs.pop_attack_damage_remaining, 8);
  rel(kGCbRepPlayer, cs.tile_select_player);
  if (cs.tile_select_player != kNoPlayer) {
    Put(f, kGCbRepTarget, cs.rep_draw_target, 5);
    Put(f, kGCbRepEarned, cs.reputation_earned, 10);
    if (cs.tile_select_player == P.viewer) {
      for (int i = 0; i < cs.drawn_tiles_size; ++i) {
        if (cs.drawn_tiles[i] != ReputationTiles::NONE) f[kGCbRepDrawn + cs.drawn_tiles[i]] += 0.2f;
      }
    }
  }
  Put(f, kGCbBattles, cs.battle_queue_size, 8);
  Put(f, kGCbBattleIdx, cs.current_battle_idx, 8);
  for (int i = cs.ship_order_idx; i < cs.ship_order_size; ++i) {
    Put(f, kGCbShipOrder + static_cast<int>(cs.ship_order_queue[i]), i - cs.ship_order_idx + 1, 4);
  }
  rel(kGCbInfluencePlayer, cs.influence_decision_player);
  rel(kGCbDiscoveryPlayer, cs.discovery_decision_player);
}

// has_diplomacy_wormhole_connection on the hex graph.
bool Connected(const Position& P, int a, int b) {
  bool portal_a = false, portal_b = false;
  for (int i = 0; i < P.nhex; ++i) {
    const Hex& h = P.hex[i];
    if (!h.sector) continue;
    portal_a |= h.portal && h.sector->owner_id == a;
    portal_b |= h.portal && (h.sector->owner_id == b || h.ships[b]);
    if (h.sector->owner_id != a || h.ships[b]) continue;
    for (int d = 0; d < 6; ++d) {
      const int j = h.nb[d];
      if (j >= 0 && P.hex[j].sector && P.hex[j].sector->owner_id == b && !P.hex[j].ships[a] &&
          has_edge(h.edges, d) && has_edge(P.hex[j].edges, h.opp[d])) {
        return true;
      }
    }
  }
  return portal_a && portal_b;
}

int DiplomacyWhy(const Position& P, int a, int b) {
  const ::State& s = P.s;
  const ::Player& p = s.players[a];
  const ::Player& q = s.players[b];
  if (a == b || p.eliminated || q.eliminated) return kDipSelfOrOut;
  if (p.traitor_held || q.traitor_held) return kDipTraitor;
  if (!has_freeable_ambassador_slot(p) || !has_freeable_ambassador_slot(q)) return kDipNoSlot;
  if (!has_placeable_pop_cube(p) || !has_placeable_pop_cube(q)) return kDipNoCube;
  for (const auto& slot : p.reputation_track) {
    if (slot.holds_ambassador && slot.ambassador_from == b) return kDipHasAmbassador;
  }
  for (const auto& slot : q.reputation_track) {
    if (slot.holds_ambassador && slot.ambassador_from == a) return kDipHasAmbassador;
  }
  if (!Connected(P, a, b)) return kDipNoWormhole;
  for (int i = 0; i < P.nhex; ++i) {
    const Hex& h = P.hex[i];
    if (!h.sector) continue;
    const int owner = h.sector->owner_id;
    if ((h.ships[a] && (owner == b || h.ships[b])) || (h.ships[b] && owner == a)) return kDipShipsMet;
  }
  if (s.diplomacy_declined_this_turn_mask >> (a * MAX_PLAYERS + b) & 1) return kDipDeclined;
  return kDipPossible;
}

void WritePlayers(const Position& P, float* f) {
  const ::State& s = P.s;
  const auto scores = compute_all_player_scores(s);
  const int actor = P.state.CurrentPlayer();
  for (int rel = 0; rel < kPlayers; ++rel, f += kPlayerW) {
    const int id = P.Abs(rel);
    const ::Player& p = s.players[id];
    const SpeciesData& sp = SPECIES_TABLE[static_cast<int>(p.species_id)];
    Hot(f, kPSpecies, static_cast<int>(p.species_id), kSpeciesW);
    const uint8_t act[6] = {sp.activations.explore, sp.activations.research, sp.activations.upgrade,
                            sp.activations.build, sp.activations.move, sp.activations.influence};
    for (int i = 0; i < 6; ++i) Put(f, kPActivations + i, act[i], 3);
    Put(f, kPTradeRate, p.trade_rate, 4);
    Put(f, kPDiscPenalty, sp.starting_disk_penalty, 2);
    Put(f, kPColonyTotal, p.colony_ships_total, 4);
    Put(f, kPColonyReady, p.colony_ships_available, 4);
    for (const auto& slot : p.reputation_track) f[kPRepSlots + static_cast<int>(slot.kind)] += 0.2f;
    f[kPViewer] = rel == 0;
    f[kPActor] = id == actor;
    f[kPPassed] = p.has_passed;
    f[kPEliminated] = p.eliminated;
    f[kPPassWouldStart] = !p.has_passed && s.pass_order.empty();
    for (int i = 0; i < kPlayers; ++i) {
      if (s.turn_order[i] == id) f[kPTurnPos + i] = 1;
    }
    for (size_t i = 0; i < s.pass_order.size() && i < kPlayers; ++i) {
      if (s.pass_order[i] == id) f[kPPassPos + i] = 1;
    }
    Put(f, kPDiscsSectors, p.disks_on_sectors, 8);
    Put(f, kPDiscsActions, p.disks_on_actions, 8);
    Put(f, kPDiscsReactions, p.disks_on_reactions, 4);
    Put(f, kPDiscsFree, p.available_influence_discs(), 12);
    Put(f, kPDiscsExtra, p.extra_influence_discs, 4);
    Put(f, kPMoney, p.resources.gold, 32);
    Put(f, kPScience, p.resources.science, 32);
    Put(f, kPMaterials, p.resources.materials, 32);
    Put(f, kPStored, p.resources.gold + p.resources.science + p.resources.materials, 64);
    const int income = PlayerIncome(p), upkeep = PlayerUpkeepCost(p), next = Upkeep(DiscsOut(p) + 1);
    Put(f, kPIncome, income, 28);
    Put(f, kPUpkeep, upkeep, 30);
    Put(f, kPNet, income - upkeep, 28);
    Put(f, kPUpkeepNext, next, 30);
    Put(f, kPNetNext, income - next, 28);
    const int cubes[3] = {p.resources.gold_prod, p.resources.science_prod, p.resources.materials_prod};
    for (int t = 0; t < kTracks; ++t) {
      Put(f, kPProd + t, Production(cubes[t]), 28);
      Put(f, kPProdNext + t, Production(cubes[t] - 1), 28);
      Put(f, kPCubes + t, cubes[t], 12);
      Put(f, kPGraveyard + t, p.graveyard_counts[t], 4);
      Put(f, kPTechCount + t, get_track_tile_count(p, static_cast<TechCategory>(t)), kTechTrackSlots);
    }
    const uint64_t owned = p.researched_techs_military | p.researched_techs_grid | p.researched_techs_nano;
    for (int i = 0; i < kTechs; ++i) f[kPTechs + i] = owned >> (i + 1) & 1;

    const PlayerScoreBreakdown& v = scores[id];
    // The bonus tile scores a third of the Reputation VP, so it is hidden too.
    const int bonus = rel != 0 && (p.bonus_tiles & kBonusRepTile) ? v.reputation_vp / 3 : 0;
    const int hidden = rel == 0 ? 0 : v.reputation_vp;
    const int vp[10] = {v.reputation_vp - hidden, v.ambassador_vp, v.sector_vp, v.monolith_vp,
                        v.discovery_vp - bonus, v.tech_track_vp, v.traitor_vp, v.species_vp,
                        v.minor_species_vp, v.total_vp - hidden - bonus};
    for (int i = 0; i < 9; ++i) Put(f, kPVp + i, vp[i], 10);
    Put(f, kPVp + 9, vp[9], 40);

    Put(f, kPRepTiles, RepTileCount(p), 5);
    int ambassadors = 0, pending = 0;
    for (const auto& slot : p.reputation_track) {
      pending += slot.pending_track_choice;
      if (slot.holds_ambassador) {
        ++ambassadors;
        const int from = P.Rel(slot.ambassador_from);
        if (from < kPlayers) f[kPAmbassadorFrom + from] = 1;
      } else if (rel == 0 && slot.rep_value != ReputationTiles::NONE) {
        f[kPRepValues + slot.rep_value] += 0.25f;
      }
    }
    Put(f, kPAmbassadorsHeld, ambassadors, 4);
    Put(f, kPAmbassadorsPending, pending + p.ambassador_tiles_pending_return, 4);
    f[kPTraitor] = p.traitor_held;
    Put(f, kPDiscoveryVpTiles, p.discovery_vp_tiles_kept, 4);
    Put(f, kPArtifactChunks, p.pending_artifact_key_chunks, 4);
    f[kPWarpEligible] = p.warp_portal_eligible;
    Put(f, kPOrbitals, p.orbitals, 4);
    Put(f, kPMonoliths, p.monoliths, 4);
    for (int type = 0; type < 4; ++type) Put(f, kPUnits + type, P.units[id][type], 8);
    for (int b = 0; b < BUILD_TYPE_COUNT; ++b) {
      Put(f, kPBuildCost + b, calculate_build_cost(p, static_cast<BuildType>(b)), 10);
    }
    for (ShipPartId part : p.parts_inventory) f[kPInventory + static_cast<int>(part)] += 0.5f;
    for (uint8_t m : p.owned_minor_species) Hot(f, kPMinor, m, kMinorW);
    Hot(f, kPDiplomacy, DiplomacyWhy(P, P.viewer, id), 9);
    f[kPBonusTiles] = (p.bonus_tiles & kBonusRepTile) != 0;
    f[kPBonusTiles + 1] = (p.bonus_tiles & kBonusArtifactTile) != 0;
    Put(f, kPPendingWild, p.pending_wild, 2);
    Put(f, kPPartsUsed, p.discovery_parts_used, 4);
    f[kPMagellanDiscUsed] = p.mag_disc_used;
    for (int i = 0; i < kShrineSpaces; ++i) f[kPShrines + i] = p.shrines_placed >> i & 1;
    Put(f, kPPendingDiscoveries, p.pending_discoveries.size(), 2);
    f[kPOrbitalPending] = p.orbital_pending;
    int adds = 0;
    for (int i = 0; i < P.nhex; ++i) {
      const int cell = P.hex[i].cell;
      adds += (P.can_explore_gen[cell] & ~P.can_explore[cell]) >> id & 1;
    }
    Put(f, kPWormGenAdds, adds, 4);
    for (const Unit& u : s.unit_registry) {
      if (u.player_id != id || !OffBoard(u)) continue;
      const int wait = std::clamp(u.return_round - s.current_round, 0, 2);
      f[kPLimbo + ((u.sector_id == BLACK_HOLE_BORDER_SECTOR) * 3 + wait) * 4 + static_cast<int>(u.type)] += 0.25f;
    }
  }
}

// The placed sectors as bit masks, shared by every seat's travel search.
struct Graph {
  uint64_t both[64], either[64], portals = 0;  // neighbours: matching edges, any adjacency
  uint64_t half[64];                           // neighbours with at least one edge
  int placed[64], n = 0;
  int8_t bit_of[GALAXY_CELL_COUNT];

  explicit Graph(const Position& P) {
    for (int i = 0; i < P.nhex; ++i) {
      if (!P.hex[i].sector) continue;
      bit_of[i] = n;
      placed[n++] = i;
    }
    for (int b = 0; b < n; ++b) {
      const Hex& h = P.hex[placed[b]];
      both[b] = either[b] = half[b] = 0;
      for (int d = 0; d < 6; ++d) {
        const int j = h.nb[d];
        if (j < 0 || !P.hex[j].sector) continue;
        const uint64_t to = 1ull << bit_of[j];
        const bool mine = has_edge(h.edges, d), theirs = has_edge(P.hex[j].edges, h.opp[d]);
        either[b] |= to;
        if (mine || theirs) half[b] |= to;
        if (mine && theirs) both[b] |= to;
      }
      if (h.portal) portals |= 1ull << b;
    }
  }
};

// Where one seat's ships may step, and where they are held.
struct Mover {
  const uint64_t* edge;
  uint64_t blocked = 0;
};
Mover MoverOf(const Position& P, const Graph& g, int p) {
  Mover m{P.s.players[p].has_wormhole_generator() ? g.half : g.both};
  for (int b = 0; b < g.n; ++b) {
    const Hex& h = P.hex[g.placed[b]];
    const bool swallows = h.def->feature == SectorFeature::BLACK_HOLE ||
                          h.def->feature == SectorFeature::BLACK_HOLE_BORDER;
    if (swallows || h.gcds || (h.pinned[p] && h.movers[p] + 1 <= h.pinned[p])) m.blocked |= 1ull << b;
  }
  return m;
}

bool HasJumpDrive(const Blueprint& bp) {
  bool jump = false;
  for (int i = 0; i < bp.capacity; ++i) jump |= bp.slots[i] == ShipPartId::JUMP_DRIVE;
  return jump;
}

// Breadth-first from `frontier`; `visit` gets each new set of sectors and its
// distance in steps, and returns false to stop. Ignores ships changing the pins.
template <typename Visit>
void Search(const Graph& g, const Mover& mover, bool jump, uint64_t frontier, Visit visit) {
  uint64_t seen = frontier;
  for (int step = 0; frontier && visit(frontier, step); ++step) {
    uint64_t next = 0;
    for (uint64_t m = step ? frontier & ~mover.blocked : frontier; m; m &= m - 1) {
      const int b = __builtin_ctzll(m);
      next |= jump ? g.either[b] : mover.edge[b];
      if (g.portals >> b & 1) next |= g.portals;
    }
    frontier = next & ~seen;
    seen |= next;
  }
}

// Fewest Move activations to bring a ship of player `p` into each placed hex.
void Travel(const Position& P, const Graph& g, const Mover& mover, int p, uint8_t* best) {
  for (int type = 0; type < 3; ++type) {
    const Blueprint& bp = P.s.players[p].blueprints[type];
    const int drive = bp.total_stats.movement;
    if (drive == 0) continue;
    uint64_t from = 0;
    for (const Unit& u : P.s.unit_registry) {
      const int h = P.HexOfSector(u.sector_id);
      if (u.player_id == p && static_cast<int>(u.type) == type && h >= 0 && (P.hex[h].can_leave >> p & 1)) {
        from |= 1ull << g.bit_of[h];
      }
    }
    Search(g, mover, HasJumpDrive(bp), from, [&](uint64_t at, int step) {
      const uint8_t activations = (step + drive - 1) / drive;
      for (; at; at &= at - 1) {
        uint8_t& b = best[g.placed[__builtin_ctzll(at)]];
        b = std::min(b, activations);
      }
      return true;
    });
  }
  // A ship that cannot leave is still where it is.
  for (const Unit& u : P.s.unit_registry) {
    const int h = P.HexOfSector(u.sector_id);
    if (u.player_id == p && static_cast<int>(u.type) < 3 && h >= 0) best[h] = 0;
  }
}

void WriteHexes(const Position& P, const Graph& graph, const Mover* movers, float* f) {
  const ::State& s = P.s;
  const CombatState& cs = s.combat_state;
  const bool combat = cs.phase != CombatState::Phase::inactive;
  uint8_t travel[kPlayers][GALAXY_CELL_COUNT];
  for (int p = 0; p < kPlayers; ++p) {
    std::memset(travel[p], 255, P.nhex);
    if (!s.players[p].eliminated) Travel(P, graph, movers[p], p, travel[p]);
  }
  for (int i = 0; i < P.nhex; ++i, f += kHexW) {
    const Hex& h = P.hex[i];
    HexCoord c = index_to_hex(h.cell);
    // Nebula Subsectors b and c live in grid corners: place them at their parent.
    const uint16_t here = h.sector ? h.sector->sector_id : 0;
    const bool sub = here == 296 || here == 297 || here == 391 || here == 392;
    if (sub) c = index_to_hex(P.hex[P.HexOfSector(here < 300 ? 295 : 395)].cell);
    Put(f, kHQ, c.q, 4);
    Put(f, kHR, c.r, 4);
    Put(f, kHDistance, hex_distance(0, 0, c.q, c.r), 4);
    if (!h.sector) {
      const int dist = hex_distance(0, 0, c.q, c.r);
      const int ring = s.options.hyperlanes
                           ? static_cast<int>(s.layout_kinds[h.cell]) - static_cast<int>(SectorType::INNER)
                           : std::clamp(dist - 1, 0, 2);
      Put(f, kHTilesLeft, P.tiles_left[std::clamp(ring, 0, 2)], 16);
    }
    for (int rel = 0; rel < kPlayers; ++rel) {
      const int p = P.Abs(rel);
      f[kHExploreGen + rel] = P.can_explore_gen[h.cell] >> p & 1;
      f[kHExplore + rel] = P.can_explore[h.cell] >> p & 1;
      f[kHHome + rel] = h.sector && s.players[p].home_sector == h.sector->sector_id;
      f[kHPinned + rel] = h.ships[p] && !(h.can_leave >> p & 1);
      f[kHReachable + rel] = travel[p][i] != 255;
      Put(f, kHTravel + rel, travel[p][i] == 255 ? 4 : std::min<int>(travel[p][i], 4), 4);
    }
    const ExploreState& es = s.explore_state;
    f[kHExploreZone] = es.phase != ExplorePhase::inactive && es.phase != ExplorePhase::choose_zone &&
                       hex_to_index(es.zone_q, es.zone_r) == h.cell;
    if (!h.sector) continue;
    const Sector& sec = *h.sector;
    f[kHPlaced] = 1;
    PutTile(f + kHTile, sec.sector_id, sec.rotation);
    f[kHTile + kTlPortal] = h.portal;
    Hot(f, kHOwner, P.Rel(sec.owner_id), kRelW);
    for (size_t k = 0; k < h.def->slots.size(); ++k) {
      const int type = static_cast<int>(h.def->slots[k].type);
      f[(sec.occupied_slots_mask >> k & 1 ? kHOccupied : kHFree) + type] += 0.25f;
    }
    f[kHDiscovery] = sec.discovery_tile_present;
    f[kHOrbital] = sec.orbital_built;
    f[kHMonolith] = sec.monolith_built;
    f[kHOrbitalFull] = sec.occupied_slots_mask >> h.def->slots.size() & 1;
    f[kHFrontier] = h.frontier;
    const SectorFeature feature = h.def->feature;
    if (feature == SectorFeature::NEBULA) {
      Hot(f, kHNebulaPart, sub ? (sec.sector_id == 297 || sec.sector_id == 392) + 1 : 0, 3);
    }
    if (feature == SectorFeature::SUPERNOVA) {
      const int k = sec.sector_id - 397;
      const bool checked = s.supernova_checked >> k & 1;
      if (!checked) Put(f, kHExplodeOdds, ExplodeOdds(s, sec));
      // Rolled one at a time, 397 first.
      f[kHRollPending] = !checked && (k == 0 || (s.supernova_checked & 1) || P.HexOfSector(397) < 0) &&
                         P.state.pending_random_event() == EclipseState::PendingRandomEvent::supernova_roll;
    }
    if (s.black_hole_unit != 255 && s.unit_registry[s.black_hole_unit].sector_id == sec.sector_id) {
      f[kHRollPending] = 1;
    }
    if (feature == SectorFeature::PULSAR) {
      const int k = sec.sector_id - 393;
      f[kHPulsarLast + s.pulsar_action[k]] = 1;
      for (int rel = 0; rel < kPlayers; ++rel) {
        f[kHPulsarUser + rel] = s.pulsar_user[k] == P.Abs(rel);
        f[kHPulsarUsed + rel] = s.pulsar_used[k] >> P.Abs(rel) & 1;
      }
    }
    Put(f, kHWarpVp, sec.player_warp_portal_vp, 2);
    for (int k = 0; k < 4; ++k) f[kHShrines + k] = sec.shrines >> k & 1;
    int others = 0;
    for (int o = 0; o < kOwners; ++o) others += o == P.viewer ? 0 : h.ships[o];
    if (others) {  // 1 for taking part, plus each destroyed ship's value; capped as in combat
      int draws = 1;
      for (const Unit& u : s.unit_registry) {
        if (u.sector_id == sec.sector_id && u.player_id != P.viewer) draws += ReputationValueFor(u.type);
      }
      Put(f, kHRepDraw, std::min<int>({draws, kMaxReputationDraw, static_cast<int>(s.reputation_tiles.size())}), 5);
    }
    if (sec.owner_id == P.viewer && s.players[P.viewer].colony_ships_available) {
      int free = 0;
      for (size_t slot = 0; slot <= h.def->slots.size(); ++slot) {
        for (int t = 0; t < kTracks; ++t) {
          if (can_use_colony_ship(s, P.viewer, h.cell, slot, static_cast<PopTrack>(t))) {
            ++free;
            break;
          }
        }
      }
      Put(f, kHPopulate, free, 4);
    }
    if (h.contested) {  // 1 = fought first (highest sector number)
      int before = 0;
      for (int j = 0; j < P.nhex; ++j) {
        before += P.hex[j].contested && P.hex[j].sector->sector_id > sec.sector_id;
      }
      f[kHBattle] = 1;
      Put(f, kHBattleOrder, before + 1, 4);
    }
    if (!combat) continue;
    const uint16_t id = sec.sector_id;
    f[kHActiveBattle] = id == cs.active_sector_id;
    for (int k = 0; k < cs.retreat_destinations_size; ++k) {
      if (cs.pending_player != kNoPlayer && cs.retreat_destinations[k] == id) f[kHRetreatOption] = 1;
    }
    f[kHPopAttack] = cs.pop_attack_damage_remaining && id == cs.pop_attack_sector_id;
    f[kHInfluenceChoice] = id == cs.influence_decision_sector;
    f[kHDiscoveryChoice] = id == cs.discovery_decision_sector;
    for (int k = cs.influence_scan_index; k < cs.influence_uncontrolled_size; ++k) {
      if (cs.influence_uncontrolled_sectors[k] == id) f[kHUncontrolled] = 1;
    }
  }
}

// Activations from a ship's hex to the Galactic Center and to the nearest rival Sector.
void WriteShipTravel(const Position& P, const Graph& g, const Mover& mover, const Group& group, float* f) {
  const Blueprint& bp = P.s.players[group.owner].blueprints[group.type];
  const int drive = bp.total_stats.movement;
  uint64_t centre = 0, rivals = 0;
  for (int b = 0; b < g.n; ++b) {
    const Sector& sec = *P.hex[g.placed[b]].sector;
    if (sec.sector_id == 1) centre |= 1ull << b;
    if (sec.owner_id < kPlayers && sec.owner_id != group.owner) rivals |= 1ull << b;
  }
  const bool can_go = drive && (P.hex[group.hex].can_leave >> group.owner & 1);
  Search(g, mover, HasJumpDrive(bp), 1ull << g.bit_of[group.hex], [&](uint64_t at, int step) {
    const int activations = step ? (step + drive - 1) / drive : 0;
    if (at & centre) {
      Put(f, kSCentre, activations, 4);
      f[kSCentreReach] = 1;
      centre = 0;
    }
    if (at & rivals) {
      Put(f, kSRival, activations, 4);
      f[kSRivalReach] = 1;
      rivals = 0;
    }
    return can_go && (centre | rivals);
  });
}

void WriteShips(const Position& P, const Graph& graph, const Mover* movers, float* f) {
  const ::State& s = P.s;
  const CombatState& cs = s.combat_state;
  const bool combat = cs.phase != CombatState::Phase::inactive;
  for (int i = 0; i < P.ngroup; ++i, f += kShipsW) {
    const Group& g = P.group[i];
    const Hex& h = P.hex[g.hex];
    const int owner = g.owner == NPC_PLAYER_ID ? kNpc : g.owner;
    int hull = 0, initiative = 0, drive = 0;
    if (owner != kNpc) {
      const ShipStats& st = s.players[owner].blueprints[g.type].total_stats;
      hull = st.hull;
      initiative = st.initiative;
      drive = st.movement;
    } else {
      for (const NPC& npc : NPC_TABLE) {
        const NPCDifficulty d = npc.type == NPCType::GCDS ? s.gcds_difficulty
                                : npc.type == NPCType::GUARDIAN ? s.guardian_difficulty
                                                                : s.ancient_difficulty;
        const ShipType type = npc.type == NPCType::GCDS ? ShipType::GCDS
                              : npc.type == NPCType::GUARDIAN ? ShipType::GUARDIAN : ShipType::ANCIENT;
        if (npc.difficulty == d && static_cast<int>(type) == g.type) {
          hull = npc.hull;
          initiative = npc.initiative;
        }
      }
    }
    if (owner != kNpc && g.type < 3) WriteShipTravel(P, graph, movers[owner], g, f);
    Hot(f, kSOwner, P.Rel(g.owner), kRelW);
    Hot(f, kSType, g.type, kShipTypeW);
    Put(f, kSCount, g.count, 8);
    Put(f, kSDamage, g.damage, 8);
    Put(f, kSHpLeft, hull + 1 - g.damage, 8);
    Put(f, kSInitiative, initiative, 8);
    Put(f, kSDrive, drive, 8);
    f[kSCanLeave] = owner != kNpc && (h.can_leave >> owner & 1);
    f[kSActive] = (g.flags & kActive) != 0;
    if (g.flags & kActive) Put(f, kSSteps, s.move_state.steps_remaining, 6);
    f[kSWarping] = (g.flags & kWarping) != 0;
    f[kSAwaitRoll] = s.black_hole_unit == g.unit && P.state.pending_random_event() == EclipseState::PendingRandomEvent::black_hole_roll;
    f[kSRetreating] = (g.flags & kRetreats) != 0;
    if (h.contested) {  // fight order: the two latest entrants meet first, the earlier one defending
      int rank = 0, latest = -1, second = -1;
      for (int o = 0; o < kOwners; ++o) {
        if (!h.ships[o]) continue;
        rank += h.first[o] < h.first[owner];
        if (latest < 0 || h.entry[o] > h.entry[latest]) {
          second = latest;
          latest = o;
        } else if (second < 0 || h.entry[o] > h.entry[second]) {
          second = o;
        }
      }
      Put(f, kSArrival, rank + 1, 4);
      f[kSDefender] = owner == second;
    }
    if (combat && g.sector == cs.active_sector_id) {
      for (int k = 0; k < cs.initiative_size; ++k) {
        const InitiativeGroup& ig = cs.initiative_timeline[k];
        if (ig.player_id != g.owner || static_cast<int>(ig.type) != g.type) continue;
        Put(f, kSTimeline, k + 1, 8);
        f[kSFiring] = k == cs.initiative_idx;
      }
    }
  }
}

float HitChance(int computer, int shield) {
  return (std::clamp(computer - shield, 0, 4) + 1) / 6.0f;  // a 6 always hits, a 1 never
}

void WriteBlueprints(const Position& P, float* f) {
  const ::State& s = P.s;
  // The shield the viewer typically fields: mean over its ships.
  const ::Player& me = s.players[P.viewer];
  int shields = 0, ships = 0;
  for (const Unit& u : s.unit_registry) {
    if (u.player_id == P.viewer && static_cast<int>(u.type) < 4) {
      shields += me.blueprints[static_cast<int>(u.type)].total_stats.shield;
      ++ships;
    }
  }
  const int shield = ships ? (shields + ships / 2) / ships : me.blueprints[0].total_stats.shield;
  const auto common = [&](float* row, int owner, int type, const ShipStats& st) {
    Hot(row, kBOwner, P.Rel(owner), kRelW);
    Hot(row, kBType, type, kShipTypeW);
    PutStats(row + kBStats, st);
    row[kBHitNoShield] = HitChance(st.computer, 0);
    row[kBHitViewer] = HitChance(st.computer, shield);
    Put(row, kBOnBoard, P.units[owner == NPC_PLAYER_ID ? kNpc : owner][type], 8);
  };
  for (int rel = 0; rel < kPlayers; ++rel) {
    const int id = P.Abs(rel);
    const ::Player& p = s.players[id];
    for (int type = 0; type < 4; ++type, f += kBlueprintW) {
      const Blueprint& bp = p.blueprints[type];
      common(f, id, type, bp.total_stats);
      int empty = 0;
      for (int k = 0; k < bp.capacity; ++k) {
        const ShipPartId part = bp.slots[k];
        if (part == ShipPartId::NONE) ++empty;
        else f[kBParts + static_cast<int>(part)] += 0.25f;
        f[kBJump] += part == ShipPartId::JUMP_DRIVE;
        f[kBMorph] += part == ShipPartId::MORPH_SHIELD;
      }
      f[kBMuon] = bp.muon;
      f[kBCommunity] = bp.community;
      Put(f, kBCapacity, bp.capacity, 8);
      Put(f, kBEmpty, empty, 4);
      Put(f, kBCost, calculate_build_cost(p, static_cast<BuildType>(type)), 10);
    }
  }
  for (int t = 0; t < 3; ++t) {
    if (P.npc_bp[t] == kNone) continue;
    const ShipType type = static_cast<ShipType>(4 + t);
    const NPCType npc_type = type == ShipType::ANCIENT ? NPCType::ANCIENT
                             : type == ShipType::GUARDIAN ? NPCType::GUARDIAN : NPCType::GCDS;
    const NPCDifficulty d = type == ShipType::ANCIENT ? s.ancient_difficulty
                            : type == ShipType::GUARDIAN ? s.guardian_difficulty : s.gcds_difficulty;
    for (const NPC& npc : NPC_TABLE) {
      if (npc.type != npc_type || npc.difficulty != d) continue;
      ShipStats st;
      st.initiative = npc.initiative;
      st.computer = npc.computer;
      st.shield = npc.shield;
      st.hull = npc.hull;
      if (static_cast<int>(npc.cannon) < kColors) st.cannons[static_cast<int>(npc.cannon)] = npc.cannon_amount;
      if (static_cast<int>(npc.missile) < kColors) st.missiles[static_cast<int>(npc.missile)] = npc.missile_amount;
      common(f, NPC_PLAYER_ID, 4 + t, st);
    }
    f += kBlueprintW;
  }
}

void WriteTechs(const Position& P, float* f) {
  const ::State& s = P.s;
  // Science discount per seat and track, -1 when the track is full. Read off the
  // engine's own cost rule with a tech too dear for any minimum to apply.
  const TechDefinition probe{TechBit::NONE, "", TechCategory::RARE, 100, 0, 0};
  int discount[kPlayers][kTracks];
  uint64_t owned[kPlayers];
  for (int rel = 0; rel < kPlayers; ++rel) {
    const ::Player& p = s.players[P.Abs(rel)];
    owned[rel] = p.researched_techs_military | p.researched_techs_grid | p.researched_techs_nano;
    for (int t = 0; t < kTracks; ++t) {
      const TechCategory c = static_cast<TechCategory>(t);
      discount[rel][t] = get_track_tile_count(p, c) < kTechTrackSlots
                             ? 100 - calculate_research_cost(p, probe, c) : -1;
    }
  }
  for (int n = 0; n < P.ntech; ++n, f += kTechW) {
    const int i = P.tech[n];
    const TechDefinition& def = TECH_TABLE[i];
    std::memcpy(f, T().tech[i], sizeof(T().tech[0]));
    if (s.options.community_parts) {
      if (def.bit == TechBit::IMPROVED_HULL) f[kTPart + kStInit] -= 0.125f;
      if (def.bit == TechBit::PHASE_SHIELD) f[kTPart + kStInit] += 0.125f;
    }
    Put(f, kTOffered, s.tech_tray[i], 5);
    Put(f, kTUnseen, P.unseen[i], 5);
    for (int rel = 0; rel < kPlayers; ++rel) {
      if (owned[rel] & static_cast<uint64_t>(def.bit)) {
        f[kTOwned + rel] = 1;
        continue;
      }
      int most = -1;
      for (int t = 0; t < kTracks; ++t) {
        if (def.category == TechCategory::RARE || static_cast<int>(def.category) == t) {
          most = std::max(most, discount[rel][t]);
        }
      }
      if (most < 0) continue;
      const int price = std::max<int>(def.min_cost, def.base_cost - most);
      Put(f, kTPrice + rel, price, 16);
      f[kTBuyable + rel] = s.players[P.Abs(rel)].resources.science >= price;
    }
  }
}

void WritePairs(const Position& P, std::vector<Pair>* pairs) {
  const auto add = [&](int a, int b, Relation r) {
    pairs->push_back({static_cast<uint8_t>(a), static_cast<uint8_t>(b), r});
  };
  const auto both = [&](int a, int b, Relation ab, Relation ba) {
    add(a, b, ab);
    add(b, a, ba);
  };
  const int h0 = P.offset[kHex];
  for (int i = 0; i < P.nhex; ++i) {
    const Hex& h = P.hex[i];
    for (int d = 0; d < 6; ++d) {
      const int j = h.nb[d];
      if (j < 0) continue;
      const bool mine = has_edge(h.edges, d), theirs = has_edge(P.hex[j].edges, h.opp[d]);
      add(h0 + i, h0 + j, mine && theirs ? kFullWormhole : mine || theirs ? kHalfWormhole : kBlockedEdge);
    }
    if (h.portal) {
      for (int j = 0; j < P.nhex; ++j) {
        if (j != i && P.hex[j].portal) add(h0 + i, h0 + j, kWarp);
      }
    }
    if (h.sector && h.sector->owner_id < kPlayers) {
      both(P.PlayerToken(h.sector->owner_id), h0 + i, kOwns, kOwnedBy);
    }
  }
  for (int i = 0; i < P.ngroup; ++i) {
    const Group& g = P.group[i];
    const int t = P.offset[kShips] + i;
    both(t, h0 + g.hex, kShipsAt, kHolds);
    both(t, P.BlueprintToken(g.owner, g.type), kUsesBlueprint, kBlueprintOf);
    if (g.owner < kPlayers) both(P.PlayerToken(g.owner), t, kOwns, kOwnedBy);
  }
  for (int id = 0; id < kPlayers; ++id) {
    for (int type = 0; type < 4; ++type) {
      both(P.PlayerToken(id), P.BlueprintToken(id, type), kOwns, kOwnedBy);
    }
    for (const auto& slot : P.s.players[id].reputation_track) {
      if (slot.holds_ambassador && slot.ambassador_from < kPlayers) {
        add(P.PlayerToken(id), P.PlayerToken(slot.ambassador_from), kDiplomacy);
      }
    }
  }
}

void WriteMove(const Position& P, int actor, Action a, Move* m, float* f) {
  const ::State& s = P.s;
  const ::Player& p = s.players[actor];
  const ExploreState& es = s.explore_state;
  const CombatState& cs = s.combat_state;
  m->token[0] = m->token[1] = m->token[2] = kNone;
  const auto is = [&](Action begin, int size) { return a >= begin && a < begin + size; };
  const int cubes[3] = {p.resources.gold_prod, p.resources.science_prod, p.resources.materials_prod};
  const auto track = [&](int t) { f[kMTrack + t] = 1; };
  const auto sector_at = [&](int cell) -> const Sector& {
    const HexCoord c = index_to_hex(cell);
    return s.galaxy.at(c.q, c.r);
  };
  const auto disc = [&](int delta) {  // upkeep change from moving a disc out (+1) or back (-1)
    Put(f, kMUpkeepDelta, Upkeep(DiscsOut(p) + delta) - Upkeep(DiscsOut(p)), 8);
  };
  const auto zone = [&] { return P.HexToken(hex_to_index(es.zone_q, es.zone_r)); };
  const auto start = [&](MoveKind kind, int activations) {
    m->kind = kind;
    disc(1);
    Put(f, kMAmount, activations, 4);
  };
  const SpeciesData& sp = SPECIES_TABLE[static_cast<int>(p.species_id)];
  const auto simple = [&](MoveKind kind, uint8_t t0 = kNone) {
    m->kind = kind;
    m->token[0] = t0;
  };

  if (a == action_pass) {
    simple(kMvPass);
    if (s.current_phase == RoundPhase::ACTION && !p.has_passed && s.pass_order.empty()) {
      f[kMFlag] = 1;
      Put(f, kMGain, 2, 8);
    }
  } else if (a == action_research) {
    start(kMvResearchStart, sp.activations.research);
  } else if (a == action_research_stop) {
    simple(kMvResearchStop);
  } else if (is(action_research_standard_start, TECH_TABLE_SIZE) ||
             is(action_research_rare_start, TECH_RARE_COUNT * 3)) {
    const bool rare = a >= action_research_rare_start;
    const int i = rare ? TECH_TABLE_SIZE + (a - action_research_rare_start) / 3
                       : a - action_research_standard_start;
    const TechDefinition& def = TECH_TABLE[i];
    const int t = rare ? (a - action_research_rare_start) % 3 : static_cast<int>(def.category);
    const TechCategory category = static_cast<TechCategory>(t);
    const int tiles = get_track_tile_count(p, category);
    simple(kMvResearch, P.offset[kTech] + P.tech_token[i]);
    m->token[1] = P.PlayerToken(actor);
    track(t);
    const int cost = calculate_research_cost(p, def, category);
    Put(f, kMCost + 1, cost, 16);
    Put(f, kMAmount, def.base_cost - cost, 8);  // discount
    Put(f, kMCountAfter, tiles + 1, 8);
    Put(f, kMVp, TrackVp(tiles + 1) - TrackVp(tiles), 4);
  } else if (a == action_build) {
    start(kMvBuildStart, sp.activations.build);
  } else if (a == action_build_stop) {
    simple(kMvBuildStop);
  } else if (is(action_build_choice_start, BUILD_TYPE_COUNT * GALAXY_CELL_COUNT)) {
    const int code = a - action_build_choice_start;
    const int type = code / GALAXY_CELL_COUNT;
    simple(kMvBuild, P.HexToken(code % GALAXY_CELL_COUNT));
    f[kMBuild + type] = 1;
    Put(f, kMCost + 2, calculate_build_cost(p, static_cast<BuildType>(type)), 10);
    if (type < 4) {
      m->token[1] = P.BlueprintToken(actor, type);
      Put(f, kMCountAfter, P.units[actor][type] + 1, 8);
    } else if (type == static_cast<int>(BuildType::MONOLITH)) {
      Put(f, kMVp, 3, 4);
    }
  } else if (a == action_explore) {
    start(kMvExploreStart, sp.activations.explore);
  } else if (is(explore_zone_start, GALAXY_CELL_COUNT)) {
    simple(kMvExploreZone, P.HexToken(a - explore_zone_start));
  } else if (a == explore_place || a == explore_discard) {
    simple(a == explore_place ? kMvExplorePlace : kMvExploreDiscard, zone());
    PutTile(f + kMTile, es.selected_sector_id, 0);
  } else if (is(explore_rotation_start, 6)) {
    const int rotation = a - explore_rotation_start;
    simple(kMvExploreRotate, zone());
    f[kMRotation + rotation] = 1;
    const SectorDefinition* def = get_sector_definition(es.selected_sector_id);
    const uint8_t edges = rotate_edge_mask(def->wormholes_mask, rotation);
    for (int d = 0; d < 6; ++d) f[kMEdges + d] = has_edge(edges, d);
    const int h = P.hex_of_cell[hex_to_index(es.zone_q, es.zone_r)];
    int links = 0;
    for (int d = 0; d < 6; ++d) {
      const int j = P.hex[h].nb[d];
      links += j >= 0 && P.hex[j].sector && has_edge(edges, d) && has_edge(P.hex[j].edges, P.hex[h].opp[d]);
    }
    Put(f, kMLinks, links, 4);
    int rival, own;
    P.Links(h, edges, actor, &rival, &own);
    f[kMRivalLink] = rival > 0;
  } else if (a == explore_claim_yes || a == explore_claim_no) {
    simple(a == explore_claim_yes ? kMvClaimYes : kMvClaimNo, zone());
    if (a == explore_claim_yes) {
      const int h = P.hex_of_cell[hex_to_index(es.zone_q, es.zone_r)];
      int rival, own;
      P.Links(h, P.hex[h].edges, actor, &rival, &own);
      f[kMRivalLink] = rival > 0;
      disc(1);
      Put(f, kMVp, get_sector_definition(es.selected_sector_id)->points, 4);
    }
  } else if (a == explore_discovery_reward || a == action_combat_discovery_reward ||
             a == explore_discovery_vp || a == action_combat_discovery_vp) {
    const bool vp = a == explore_discovery_vp || a == action_combat_discovery_vp;
    const bool fight = a == action_combat_discovery_reward || a == action_combat_discovery_vp;
    simple(vp ? kMvDiscoveryVp : kMvDiscoveryReward,
           fight ? P.SectorToken(cs.discovery_decision_sector)
           : !p.pending_discoveries.empty() ? P.SectorToken(p.home_sector) : zone());
    if (vp) Put(f, kMVp, 2, 4);
  } else if (is(explore_select_tile_start, 2)) {
    simple(kMvSelectTile, zone());
    PutTile(f + kMTile, es.drawn_sector_ids[a - explore_select_tile_start], 0);
  } else if (a == explore_draw_again) {
    simple(kMvDrawAgain, zone());
  } else if (a == explore_skip_second) {
    simple(kMvSkipSecond, zone());
  } else if (a == explore_stop) {
    simple(kMvExploreStop);
  } else if (is(action_trade_start, TRADE_CONVERSION_COUNT)) {
    const int c = a - action_trade_start;
    static constexpr int kTo[6] = {1, 2, 0, 2, 0, 1};
    simple(kMvTrade);
    Put(f, kMCost + c / 2, p.trade_rate, 8);
    Put(f, kMGain + kTo[c], c < 2 && p.species_id == Species::RHO_INDI ? 2 : 1, 8);
  } else if (is(action_colony_ship_start, GALAXY_CELL_COUNT * COLONY_SHIP_CODES_PER_CELL)) {
    const int code = a - action_colony_ship_start;
    const int cell = code / COLONY_SHIP_CODES_PER_CELL;
    const int rest = code % COLONY_SHIP_CODES_PER_CELL;
    const int t = rest % COLONY_SHIP_TRACKS;
    const SectorDefinition* def = get_sector_definition(sector_at(cell).sector_id);
    simple(kMvColony, P.HexToken(cell));
    track(t);
    const size_t slot = rest / COLONY_SHIP_TRACKS;
    if (slot < def->slots.size()) f[kMPlanet + static_cast<int>(def->slots[slot].type)] = 1;
    else f[kMFlag] = 1;  // the Orbital
    Put(f, kMGain + t, Production(cubes[t] - 1) - Production(cubes[t]), 8);
  } else if (a == action_influence_start) {
    start(kMvInfluenceStart, sp.activations.influence);
  } else if (a == action_influence_stop) {
    simple(kMvInfluenceStop);
  } else if (is(action_influence_to_cell_start, GALAXY_CELL_COUNT) ||
             is(action_reclaim_from_cell_start, GALAXY_CELL_COUNT)) {
    const bool reclaim = a >= action_reclaim_from_cell_start;
    const int cell = a - (reclaim ? action_reclaim_from_cell_start : action_influence_to_cell_start);
    simple(reclaim ? kMvReclaim : kMvInfluenceTo, P.HexToken(cell));
    disc(reclaim ? -1 : 1);
    if (!reclaim) {
      const int h = P.hex_of_cell[cell];
      int rival, own;
      P.Links(h, P.hex[h].edges, actor, &rival, &own);
      f[kMRivalLink] = rival > 0;
    }
    Put(f, kMVp, (reclaim ? -1 : 1) * sector_at(cell).points, 4);
  } else if (is(action_choose_return_track_start, 3)) {
    const int t = a - action_choose_return_track_start;
    simple(kMvReturnTrack);
    track(t);
    Put(f, kMGain + t, Production(cubes[t] + 1) - Production(cubes[t]), 8);
  } else if (a == action_upgrade) {
    start(kMvUpgradeStart, sp.activations.upgrade);
  } else if (a == action_upgrade_stop) {
    simple(kMvUpgradeStop);
  } else if (is(action_upgrade_choice_start, action_upgrade_end - action_upgrade_choice_start)) {
    const int code = a - action_upgrade_choice_start;
    const int ship = code / (UPGRADE_SLOTS_PER_SHIP * UPGRADE_PART_COUNT);
    const int slot = code / UPGRADE_PART_COUNT % UPGRADE_SLOTS_PER_SHIP;
    const ShipPartId part = static_cast<ShipPartId>(code % UPGRADE_PART_COUNT);
    Blueprint bp = p.blueprints[ship];
    simple(kMvUpgrade, P.BlueprintToken(actor, ship));
    const ShipPartId placed = part == ShipPartId::NONE ? bp.printed[slot] : part;
    PutPart(f + kMPlaced, placed, bp.community);
    f[kMFlag] = part == ShipPartId::NONE;  // a removal, even if it uncovers the same part
    if (part == ShipPartId::MUON_SOURCE) {  // sits outside the grid, removes nothing
      bp.muon = true;
    } else {
      PutPart(f + kMRemoved, bp.slots[slot], bp.community);
      bp.slots[slot] = placed;
    }
    bp.recompute();
    PutStats(f + kMResult, bp.total_stats);
  } else if (a == action_move) {
    start(kMvMoveStart, sp.activations.move + p.has_tech(TechBit::IMPROVED_LOGISTICS));
  } else if (a == action_move_stop) {
    simple(kMvMoveStop);
  } else if (is(action_move_choice_start, MAX_MOVE_UNITS * MOVE_CODES_PER_UNIT)) {
    const int code = a - action_move_choice_start;
    const int unit = code / MOVE_CODES_PER_UNIT, dir = code % MOVE_CODES_PER_UNIT;
    const Unit& u = s.unit_registry[unit];
    const int from = P.HexOfSector(u.sector_id);
    const bool warp = dir == MOVE_WARP_DIRECTION;
    simple(warp ? kMvWarpEnter : kMvMoveStep, P.GroupToken(unit));
    m->token[1] = P.offset[kHex] + (warp ? from : P.hex[from].nb[dir]);
    m->token[2] = P.BlueprintToken(u.player_id, static_cast<int>(u.type));
    const ::MoveState& ms = s.move_state;
    const bool fresh = ms.active_unit_idx != unit || ms.steps_remaining == 0;
    const int steps = fresh ? p.blueprints[static_cast<int>(u.type)].total_stats.movement : ms.steps_remaining;
    Put(f, kMAmount, steps - 1, 6);
    Put(f, kMCountAfter, ms.activations_remaining - fresh, 4);
    Put(f, kMFlag, P.EntryRankWithout(unit), 4);
  } else if (is(action_move_warp_destination_start, GALAXY_CELL_COUNT)) {
    simple(kMvWarpTo, P.GroupToken(s.move_state.warp_unit_idx));
    m->token[1] = P.HexToken(a - action_move_warp_destination_start);
  } else if (a == action_upkeep_colony_done) {
    simple(kMvUpkeepColonyDone);
  } else if (a == action_upkeep_pay_done) {
    simple(kMvUpkeepPayDone);
    Put(f, kMGain, PlayerIncome(p) - PlayerUpkeepCost(p), 28);
    Put(f, kMGain + 1, PlayerScienceProduction(p), 28);
    Put(f, kMGain + 2, PlayerMaterialsProduction(p), 28);
  } else if (a == action_combat_continue) {
    simple(kMvCombatContinue);
  } else if (a == action_combat_attack) {
    simple(kMvAttack, P.SectorToken(cs.active_sector_id));
  } else if (is(action_combat_retreat_to_cell_start, GALAXY_CELL_COUNT)) {
    simple(kMvRetreat, P.HexToken(a - action_combat_retreat_to_cell_start));
    const InitiativeGroup& g = cs.initiative_timeline[cs.initiative_idx];
    m->token[1] = P.BlueprintToken(g.player_id, static_cast<int>(g.type));
  } else if (is(action_combat_dice_target_start, 128)) {
    const int unit = a - action_combat_dice_target_start;
    const Unit& u = s.unit_registry[unit];
    const int color = cs.pending_die_colors[cs.pending_die_index];
    const int value = cs.pending_die_values[cs.pending_die_index];
    // An Antimatter Splitter die is assigned one point per action.
    const int damage = cs.pending_split_damage ? 1
                       : color < 4 ? DIE_DAMAGE[color] : RIFT_CANNON_FACES[(value + 5) % 6].damage;
    simple(kMvDieTarget, P.GroupToken(unit));
    m->token[1] = P.BlueprintToken(u.player_id, static_cast<int>(u.type));
    Hot(f, kMDieColor, color, kColors);
    Put(f, kMDieValue, value, 6);
    Put(f, kMDieDamage, damage, 4);
    int hull = 0;
    if (u.player_id != NPC_PLAYER_ID) {
      hull = s.players[u.player_id].blueprints[static_cast<int>(u.type)].total_stats.hull;
    } else {
      const NPCType type = u.type == ShipType::ANCIENT ? NPCType::ANCIENT
                           : u.type == ShipType::GUARDIAN ? NPCType::GUARDIAN : NPCType::GCDS;
      const NPCDifficulty d = u.type == ShipType::ANCIENT ? s.ancient_difficulty
                              : u.type == ShipType::GUARDIAN ? s.guardian_difficulty : s.gcds_difficulty;
      for (const NPC& npc : NPC_TABLE) {
        if (npc.type == type && npc.difficulty == d) hull = npc.hull;
      }
    }
    f[kMDieKills] = u.damage + damage > hull;
    Put(f, kMFlag, P.EntryRankWithout(unit), 4);
  } else if (is(action_combat_rep_select_start, 5)) {
    simple(kMvRepSelect);
    if (cs.tile_select_player == P.viewer) {
      const ReputationTiles tile = cs.drawn_tiles[a - action_combat_rep_select_start];
      if (tile != ReputationTiles::NONE) {
        f[kMRepValue + tile] = 1;
        Put(f, kMVp, tile + 1, 4);
      }
    }
  } else if (a == action_combat_rep_skip) {
    simple(kMvRepSkip);
  } else if (is(action_combat_pop_target_start, 16)) {
    const int h = P.HexOfSector(cs.pop_attack_sector_id);
    simple(kMvPopTarget, P.offset[kHex] + h);
    const size_t slot = a - action_combat_pop_target_start;
    const auto& slots = P.hex[h].def->slots;
    if (slot < slots.size()) f[kMPlanet + static_cast<int>(slots[slot].type)] = 1;
    else f[kMFlag] = 1;  // the Orbital
  } else if (a == action_combat_influence_yes || a == action_combat_influence_no) {
    simple(a == action_combat_influence_yes ? kMvCombatInfluenceYes : kMvCombatInfluenceNo,
           P.SectorToken(cs.influence_decision_sector));
    if (a == action_combat_influence_yes) disc(1);
  } else if (is(action_combat_ship_order_start, 4)) {
    const int type = a - action_combat_ship_order_start;
    simple(kMvShipOrder, P.BlueprintToken(actor, type));
    f[kMBuild + type] = 1;
  } else if (is(action_diplomacy_propose_start, MAX_PLAYERS * MAX_PLAYERS)) {
    simple(kMvPropose, P.PlayerToken((a - action_diplomacy_propose_start) % MAX_PLAYERS));
  } else if (is(action_diplomacy_pick_track_start, 6)) {
    const int code = a - action_diplomacy_pick_track_start;
    const int t = code % 3;
    const DiplomacyState& ds = s.diplomacy_state;
    simple(kMvDiploTrack, P.PlayerToken(code < 3 ? ds.partner_id : ds.player_id));
    track(t);
    Put(f, kMGain + t, Production(cubes[t] - 1) - Production(cubes[t]), 8);
  } else if (is(action_diplomacy_return_start, 10) || is(action_diplomacy_swap_start, 40)) {
    const bool swap = a >= action_diplomacy_swap_start;
    const int code = a - (swap ? action_diplomacy_swap_start : action_diplomacy_return_start);
    const int per_side = swap ? 20 : 5;
    const DiplomacyState& ds = s.diplomacy_state;
    const int who = code / per_side == 0 ? ds.player_id : ds.partner_id;
    const int from = swap ? code % per_side / 5 : code % per_side;
    const auto& slots = s.players[who].reputation_track;
    simple(swap ? kMvDiploSwap : kMvDiploReturn, P.PlayerToken(who));
    f[kMSlotFrom + static_cast<int>(slots[from].kind)] = 1;
    if (swap) f[kMSlotTo + static_cast<int>(slots[code % 5].kind)] = 1;
    if (who == P.viewer && slots[from].rep_value != ReputationTiles::NONE) f[kMRepValue + slots[from].rep_value] = 1;
    if (swap && who == P.viewer && slots[code % 5].rep_value != ReputationTiles::NONE) {
      f[kMToValue + slots[code % 5].rep_value] = 1;
    }
  } else if (a == action_diplomacy_accept || a == action_diplomacy_decline) {
    simple(a == action_diplomacy_accept ? kMvDiploAccept : kMvDiploDecline,
           P.PlayerToken(s.diplomacy_state.player_id));
  } else if (is(action_minor_species_start, MINOR_SPECIES_COUNT)) {
    const int i = a - action_minor_species_start;
    simple(kMvMinor);
    f[kMMinor + i] = 1;
    Put(f, kMCost, MINOR_SPECIES_TABLE[i].cost, 10);
    Put(f, kMVp, MINOR_SPECIES_TABLE[i].end_vp, 4);
  } else if (is(action_minor_species_track_start, 3)) {
    const int t = a - action_minor_species_track_start;
    simple(kMvMinorTrack);
    track(t);
    Put(f, kMGain + t, Production(cubes[t] - 1) - Production(cubes[t]), 8);
  } else if (is(action_artifact_key_track_start, 3)) {
    const int t = a - action_artifact_key_track_start;
    simple(kMvArtifactTrack);
    track(t);
    Put(f, kMGain + t, 5, 8);
  } else if (a == action_reaction_upgrade) {
    start(kMvReactUpgrade, 1);
  } else if (a == action_reaction_build) {
    start(kMvReactBuild, 1);
  } else if (a == action_reaction_move) {
    start(kMvReactMove, 1);
  } else if (is(action_pulsar_start, action_black_hole_start - action_pulsar_start)) {
    const int i = a - action_pulsar_start;  // free: no disc
    simple(static_cast<MoveKind>(kMvPulsarBuild + i % 3), P.SectorToken(393 + i / 3));
    Put(f, kMAmount, 1, 4);
  } else if (is(action_black_hole_start, action_black_hole_end - action_black_hole_start)) {
    // The ship in the Black Hole, else the first one due back this Round.
    const Unit* ship = s.black_hole_unit != 255 ? &s.unit_registry[s.black_hole_unit] : nullptr;
    for (const Unit& u : s.unit_registry) {
      if (!ship && u.player_id == actor && u.return_round == s.current_round && OffBoard(u)) ship = &u;
    }
    SPIEL_CHECK_TRUE(ship != nullptr);
    simple(kMvBlackHoleReturn, P.HexToken(a - action_black_hole_start));
    m->token[1] = P.BlueprintToken(actor, static_cast<int>(ship->type));
    f[kMBuild + static_cast<int>(ship->type)] = 1;
    Put(f, kMAmount, ship->damage, 4);
  } else if (is(action_wild_start, POP_TRACK_COUNT) || is(action_colony_resource_start, POP_TRACK_COUNT)) {
    const bool colony = a >= action_colony_resource_start;
    const int t = a - (colony ? action_colony_resource_start : action_wild_start);
    simple(colony ? kMvColonyResource : kMvWild);
    track(t);
    Put(f, kMGain + t, colony ? 1 : 3, 8);
  } else if (a == action_combat_reroll || a == action_combat_keep_die) {
    simple(a == action_combat_reroll ? kMvReroll : kMvKeepDie, P.SectorToken(cs.active_sector_id));
    Hot(f, kMDieColor, cs.pending_die_colors[cs.pending_die_index], kColors);
    Put(f, kMDieValue, cs.pending_die_values[cs.pending_die_index], 6);
  } else if (is(action_shrine_start, action_shrine_end - action_shrine_start)) {
    // The Shrine Board, mirroring research.cpp (not exported by the engine).
    static constexpr uint8_t kColor[kShrineSpaces] = {1, 0, 2, 2, 1, 0, 0, 2, 1};
    static constexpr uint8_t kCost[kShrineSpaces] = {2, 3, 4, 3, 4, 5, 4, 5, 6};
    const int code = a - action_shrine_start;
    const int space = code / (2 * GALAXY_CELL_COUNT);
    simple(kMvShrine, P.HexToken(code % GALAXY_CELL_COUNT));
    track(kColor[space]);
    Put(f, kMCost + kColor[space], kCost[space], 8);
    Put(f, kMAmount, space / 3 + 1, 3);  // Board row
    Put(f, kMCountAfter, __builtin_popcount(p.shrines_placed >> (space / 3 * 3) & 7) + 1, 3);
    f[kMFlag] = code / GALAXY_CELL_COUNT % 2;  // next to a gray planet
    Put(f, kMVp, 1, 4);
  } else {
    open_spiel::SpielFatalError("Encode: unknown action id " + std::to_string(a));
  }
}

}  // namespace

void Encode(const EclipseState& state, int viewer, const std::vector<Action>& legal, Encoding* out) {
  SPIEL_CHECK_EQ(state.RawState().players.size(), kPlayers);
  const Position P(state, viewer);
  const int count[kTokenTypes] = {1, kPlayers, P.nhex, P.ngroup, P.nbp, P.ntech};
  float* row[kTokenTypes];
  for (int t = 0; t < kTokenTypes; ++t) {
    out->count[t] = count[t];
    out->token[t].assign(static_cast<size_t>(count[t]) * kTokenWidth[t], 0.0f);
    row[t] = out->token[t].data();
  }
  WriteGlobal(P, row[kGlobal]);
  WritePlayers(P, row[kPlayer]);
  const Graph graph(P);
  Mover movers[kPlayers];
  for (int p = 0; p < kPlayers; ++p) movers[p] = MoverOf(P, graph, p);
  WriteHexes(P, graph, movers, row[kHex]);
  WriteShips(P, graph, movers, row[kShips]);
  WriteBlueprints(P, row[kBlueprint]);
  WriteTechs(P, row[kTech]);
  out->pairs.clear();
  out->pairs.reserve(1024);
  WritePairs(P, &out->pairs);

  out->moves.resize(legal.size());
  out->move.assign(legal.size() * kMoveW, 0.0f);
  if (legal.empty()) return;
  SPIEL_CHECK_TRUE(state.pending_random_event() == EclipseState::PendingRandomEvent::none);
  const int actor = state.CurrentPlayer();
  for (size_t i = 0; i < legal.size(); ++i) {
    WriteMove(P, actor, legal[i], &out->moves[i], out->move.data() + i * kMoveW);
  }
}

}  // namespace eclipse_az
