#include "az/search.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <random>

#include "open_spiel/games/eclipse/action_ids.h"
#include "open_spiel/games/eclipse/systems/actions/explore.h"
#include "open_spiel/spiel_utils.h"

namespace eclipse_az {
namespace {

using Event = EclipseState::PendingRandomEvent;
using open_spiel::eclipse::ReputationTiles;
constexpr int kSeedSlots = 40 + 5 * kPlayers;

// Rolls the rest of the volley, equal dice in sorted order: the order of
// identical dice means nothing and would only split the tree.
void RollVolley(EclipseState* s, Rng* rng) {
  const auto& cs = s->RawState().combat_state;
  int n = 0;
  uint8_t faces[256];
  for (int i = 0; i < cs.pending_die_count; ++i) {
    if (cs.pending_die_values[i] != 0) continue;
    if (n > 0 && cs.pending_die_colors[i] != cs.pending_die_colors[i - 1]) break;
    faces[n++] = 1 + rng->below(6);
  }
  SPIEL_CHECK_GT(n, 0);
  std::sort(faces, faces + n, std::greater<uint8_t>());
  for (int i = 0; i < n; ++i) {
    SPIEL_CHECK_TRUE(s->pending_random_event() == Event::combat_roll);
    s->ApplyAction(faces[i]);
  }
}

void ResolveChance(EclipseState* s, Rng* rng) {
  if (s->pending_random_event() == Event::combat_roll) return RollVolley(s, rng);
  const auto outcomes = s->ChanceOutcomes();
  double u = rng->uniform();
  for (const auto& [action, p] : outcomes) {
    if ((u -= p) < 0) return s->ApplyAction(action);
  }
  s->ApplyAction(outcomes.back().first);
}

constexpr int kOuterTiles = 27, kPlainOuterTiles = 20;  // the rest are galactic events

int OuterBit(int sector_id) {
  static const auto ids = [] {
    std::array<int, kOuterTiles> a;
    for (int b = 0; b < kOuterTiles; ++b) a[b] = open_spiel::eclipse::ring_bit_to_sector_id(SectorType::OUTER, b);
    return a;
  }();
  return std::find(ids.begin(), ids.end(), sector_id) - ids.begin();  // kOuterTiles: not an outer tile
}

inline void Mix(uint64_t* h, uint64_t v) {
  *h = (*h ^ v) * 0x9E3779B97F4A7C15ull;
  *h ^= *h >> 32;
}

float Gamma(float alpha, Rng* rng) {
  if (alpha < 1) return Gamma(alpha + 1, rng) * std::pow(rng->uniform(), 1 / alpha);
  std::gamma_distribution<float> d(alpha);
  return d(*rng);
}

}  // namespace

void Advance(EclipseState* s, Rng* rng, std::vector<Action>* legal) {
  for (;;) {
    legal->clear();
    if (s->IsTerminal()) return;
    if (s->pending_random_event() != Event::none) {
      ResolveChance(s, rng);
      continue;
    }
    *legal = s->LegalActions();
    SPIEL_CHECK_FALSE(legal->empty());
    if (legal->size() > 1) PruneMoves(*s, legal);
    if (legal->size() > 1) return;
    s->ApplyAction((*legal)[0]);
  }
}

uint64_t OutcomeKey(const EclipseState& state, const std::vector<Action>& legal) {
  const ::State& s = state.RawState();
  uint64_t h = legal.size();
  for (Action a : legal) Mix(&h, a);
  Mix(&h, state.CurrentPlayer() + 8);
  Mix(&h, s.current_round * 4 + static_cast<int>(s.current_phase));
  for (uint8_t n : s.tech_tray) Mix(&h, n);
  Mix(&h, static_cast<uint64_t>(s.current_revealed_discovery));
  for (uint8_t n : s.revealed_discovery_counts) Mix(&h, n);
  for (int i = 0; i < s.explore_state.drawn_count; ++i) Mix(&h, s.explore_state.drawn_sector_ids[i]);
  for (const Unit& u : s.unit_registry) {
    Mix(&h, u.sector_id << 16 | u.damage << 8 | u.player_id << 4 ^ static_cast<int>(u.type));
  }
  const auto& cs = s.combat_state;
  Mix(&h, cs.active_sector_id << 16 | cs.engagement_round << 8 | cs.initiative_idx);
  for (int i = cs.pending_die_index; i < cs.pending_die_count; ++i) Mix(&h, cs.pending_die_values[i]);
  Mix(&h, cs.pop_attack_damage_remaining);
  Mix(&h, cs.pending_split_damage);
  for (int i = 0; i < cs.drawn_tiles_size; ++i) Mix(&h, cs.drawn_tiles[i]);
  return h;
}

void Redeal(EclipseState* state, int viewer, Rng* rng) {
  ::State& s = state->MutableRawState();
  // Rivals' reputation tiles go back into one pool with the bag.
  ReputationTiles pool[kSeedSlots];
  ReputationTiles* slot[kSeedSlots];
  int n = 0;
  auto add = [&](ReputationTiles& t) {
    if (t != ReputationTiles::NONE) { SPIEL_CHECK_LT(n, kSeedSlots); slot[n] = &t; pool[n++] = t; }
  };
  for (auto& t : s.reputation_tiles) add(t);
  for (::Player& p : s.players) {
    if (p.id == viewer) continue;
    for (auto& r : p.reputation_track) if (!r.holds_ambassador) add(r.rep_value);
  }
  auto& cs = s.combat_state;
  if (cs.tile_select_player != viewer) {
    for (int i = 0; i < cs.drawn_tiles_size; ++i) add(cs.drawn_tiles[i]);
  }
  std::shuffle(pool, pool + n, *rng);
  for (int i = 0; i < n; ++i) *slot[i] = pool[i];

  std::shuffle(s.tech_bag.begin(), s.tech_bag.end(), *rng);

  DiscoveryBit* face_down[GALAXY_CELL_COUNT];
  DiscoveryBit tiles[GALAXY_CELL_COUNT];
  int m = 0;
  for (auto& t : s.discovery_bag) { face_down[m] = &t; tiles[m++] = t; }
  uint32_t seen = s.sector_discard_outer;
  bool exploded = false;
  for (auto& column : s.galaxy.grid) {
    for (Sector& c : column) {
      // Turned over by the ship that entered a Black Hole, but not taken yet.
      const bool known = (c.sector_id == 396 || c.sector_id == 399) &&
          std::any_of(s.players.begin(), s.players.end(), [&](const ::Player& p) {
            return std::count(p.pending_discoveries.begin(), p.pending_discoveries.end(), c.discovery_tile) > 0;
          });
      if (c.discovery_tile != DiscoveryBit::NONE && !known) { face_down[m] = &c.discovery_tile; tiles[m++] = c.discovery_tile; }
      if (c.sector_id >= 301) seen |= 1u << OuterBit(c.sector_id);
      exploded |= c.sector_id == 390;
    }
  }
  std::shuffle(tiles, tiles + m, *rng);
  for (int i = 0; i < m; ++i) *face_down[i] = tiles[i];

  // shortcut: after the outer discard pile is reshuffled the deck is public, but
  // this still mixes in the tiles removed at setup; track it if outer decks run out often.
  for (int i = 0; i < s.explore_state.drawn_count; ++i) {
    if (s.explore_state.drawn_sector_ids[i] >= 301) seen |= 1u << OuterBit(s.explore_state.drawn_sector_ids[i]);
  }
  if (s.options.galactic_events) {
    // Only one of the two black holes is in a game; nobody knows which until it shows up.
    const uint32_t hole[2] = {1u << OuterBit(396), 1u << OuterBit(399)};
    seen |= seen & hole[0] ? hole[1] : seen & hole[1] ? hole[0] : hole[rng->below(2)];
    // An exploded tile no longer says which supernova it was, but everyone saw it.
    if (exploded) seen |= (1u << OuterBit(397) | 1u << OuterBit(398)) & ~s.sector_bag_outer;
  }
  uint8_t unseen[kOuterTiles];
  int k = 0;
  const int tiles_in_game = s.options.galactic_events ? kOuterTiles : kPlainOuterTiles;
  for (int b = 0; b < tiles_in_game; ++b) if (!(seen >> b & 1)) unseen[k++] = b;
  const int left = __builtin_popcount(s.sector_bag_outer);
  if (left <= k) {
    std::shuffle(unseen, unseen + k, *rng);
    s.sector_bag_outer = 0;
    for (int i = 0; i < left; ++i) s.sector_bag_outer |= 1u << unseen[i];
  }
}

Shares Outcome(const EclipseState& s) {
  const auto vp = s.Returns();  // the storage tie-break is already in the fraction
  const double best = *std::max_element(vp.begin(), vp.end());
  Shares out{};
  int winners = 0;
  for (double v : vp) winners += v == best;
  for (size_t i = 0; i < vp.size(); ++i) out[i] = vp[i] == best ? 1.f / winners : 0.f;
  return out;
}

Shares Playout(const EclipseState& from, Rng* rng) {
  EclipseState s(from);
  std::vector<Action> legal;
  for (Advance(&s, rng, &legal); !legal.empty(); Advance(&s, rng, &legal)) {
    s.ApplyAction(ScriptedMove(s, legal, &rng->s));
  }
  return Outcome(s);
}

int Search::NewNode(const EclipseState& s, const std::vector<Action>& legal, const Params& p, Shares* value) {
  const int player = s.CurrentPlayer();
  value->fill(0);
  float mix = 1;
  if (net_) {
    mix = p.rollout_mix;
    Encode(s, player, legal, &encoding_);
    float v[kPlayers];
    net_->Eval(encoding_, &priors_, v);
    const int seats = s.NumPlayers();
    for (int i = 0; i < seats; ++i) (*value)[(player + i) % seats] = (1 - mix) * v[i];
  } else {
    ScriptedPriors(s, legal, &priors_);
  }
  if (mix > 0) {
    const Shares r = Playout(s, &rng);
    for (int i = 0; i < kPlayers; ++i) (*value)[i] += mix * r[i];
  }
  const int first = edges_.size();
  for (size_t i = 0; i < legal.size(); ++i) edges_.push_back({legal[i], priors_[i], 0, {}, -1});
  nodes_.push_back({first, static_cast<int32_t>(legal.size()), 1, *value, static_cast<int8_t>(player)});
  return nodes_.size() - 1;
}

int Search::Select(const Node& n, const Params& p, bool noisy_root) const {
  const float scale = p.c_puct * std::sqrt(static_cast<float>(n.visits));
  const float fpu = std::max(0.f, n.value[n.player] / n.visits - (noisy_root ? 0.f : p.fpu_reduction));
  int best = n.first;
  float best_score = -1e9f;
  for (int i = n.first; i < n.first + n.count; ++i) {
    const Edge& e = edges_[i];
    const float q = e.visits ? e.value[n.player] / e.visits : fpu;
    const float score = q + scale * e.prior / (1 + e.visits);
    if (score > best_score) best_score = score, best = i;
  }
  return best;
}

int Search::Find(int edge, uint64_t key) const {
  for (int c = edges_[edge].outcome; c >= 0; c = children_[c].next) {
    if (children_[c].key == key) return children_[c].node;
  }
  return -1;
}

void Search::Simulate(const EclipseState& real, const Params& p, bool noise) {
  EclipseState s(real);
  if (!p.worlds) Redeal(&s, nodes_[root_].player, &rng);
  path_.clear();
  Shares value;
  for (int node = root_;;) {
    const int edge = Select(nodes_[node], p, noise && node == root_);
    path_.push_back({node, edge});
    s.ApplyAction(edges_[edge].action);
    Advance(&s, &rng, &legal_);
    if (legal_.empty()) {
      value = Outcome(s);
      break;
    }
    const uint64_t key = OutcomeKey(s, legal_);
    const int next = Find(edge, key);
    if (next < 0) {
      const int created = NewNode(s, legal_, p, &value);
      children_.push_back({key, created, edges_[edge].outcome});
      edges_[edge].outcome = children_.size() - 1;
      break;
    }
    node = next;
  }
  for (auto [node, edge] : path_) {
    ++nodes_[node].visits;
    ++edges_[edge].visits;
    for (int i = 0; i < kPlayers; ++i) {
      nodes_[node].value[i] += value[i];
      edges_[edge].value[i] += value[i];
    }
  }
}

void Search::AddNoise(const Params& p) {
  const Node& r = nodes_[root_];
  std::vector<float> eta(r.count);
  float sum = 1e-12f;
  for (float& x : eta) sum += x = Gamma(p.noise_total / r.count, &rng);
  for (int i = 0; i < r.count; ++i) {
    float& prior = edges_[r.first + i].prior;
    prior = (1 - p.noise_frac) * prior + p.noise_frac * eta[i] / sum;
  }
}

std::vector<uint32_t> Search::Decide(const EclipseState& real, const std::vector<Action>& legal, int sims,
                                     const Params& p, bool noise, Shares* value) {
  if (p.worlds) {
    std::vector<uint32_t> visits(legal.size());
    value->fill(0);
    for (int w = 0; w < p.worlds; ++w) {
      EclipseState world(real);
      Redeal(&world, real.CurrentPlayer(), &rng);
      Clear();
      Shares unused;
      root_ = NewNode(world, legal, p, &unused);
      if (noise) AddNoise(p);
      for (int i = sims / p.worlds + (w < sims % p.worlds); i > 0; --i) Simulate(world, p, noise);
      const Node& r = nodes_[root_];
      for (int i = 0; i < kPlayers; ++i) (*value)[i] += r.value[i] / r.visits / p.worlds;
      for (int i = 0; i < r.count; ++i) visits[i] += edges_[r.first + i].visits;
    }
    Forget();
    return visits;
  }
  if (root_ < 0) {
    Clear();
    Shares unused;
    root_ = NewNode(real, legal, p, &unused);
  }
  SPIEL_CHECK_EQ(nodes_[root_].count, legal.size());
  if (noise) AddNoise(p);
  // Visits kept from earlier in the turn count towards the budget.
  while (nodes_[root_].visits <= static_cast<uint32_t>(sims)) Simulate(real, p, noise);
  const Node& r = nodes_[root_];
  for (int i = 0; i < kPlayers; ++i) (*value)[i] = r.value[i] / r.visits;
  std::vector<uint32_t> visits(r.count);
  for (int i = 0; i < r.count; ++i) visits[i] = edges_[r.first + i].visits;
  return visits;
}

void Search::Played(int option, const EclipseState& after, const std::vector<Action>& legal) {
  if (root_ < 0) return;
  const int seat = nodes_[root_].player;
  const int edge = nodes_[root_].first + option;
  root_ = legal.empty() || after.CurrentPlayer() != seat ? -1 : Find(edge, OutcomeKey(after, legal));
}

}  // namespace eclipse_az
