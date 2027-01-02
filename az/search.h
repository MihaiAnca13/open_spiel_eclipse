// PUCT tree search for Eclipse: each seat maximises its own win share.
//
// One tree per seat's run of decisions. Every simulation re-deals what the root
// seat cannot see, and draws (dice, tiles, techs) are sampled when they happen:
// an edge leads to one child per distinct outcome, so the search never plans on
// luck it could not know.
#ifndef ECLIPSE_AZ_SEARCH_H_
#define ECLIPSE_AZ_SEARCH_H_

#include <array>
#include <cstdint>
#include <memory>
#include <vector>

#include "az/encoding.h"

namespace eclipse_az {

using Shares = std::array<float, kPlayers>;  // win share per absolute seat, 0 where nobody sits

struct Rng {
  uint64_t s;
  explicit Rng(uint64_t seed) : s(seed * 0x9E3779B97F4A7C15ull | 1) { for (int i = 0; i < 8; ++i) (*this)(); }
  using result_type = uint64_t;
  static constexpr uint64_t min() { return 0; }
  static constexpr uint64_t max() { return ~0ull; }
  uint64_t operator()() { s ^= s << 13; s ^= s >> 7; s ^= s << 17; return s; }
  uint32_t below(uint32_t n) { return ((*this)() >> 32) * n >> 32; }
  float uniform() { return (((*this)() >> 40) + 0.5f) / (1u << 24); }
};

struct Params {
  float c_puct = 1.5f;
  float noise_total = 10.f;    // Dirichlet alpha = noise_total / options
  float noise_frac = 0.25f;
  float fpu_reduction = 0.10f;
  int full_sims = 400, fast_sims = 80;
  float full_prob = 0.25f;     // chosen once per turn; only full turns are recorded
  int sample_moves = 60;       // decisions sampled by visits before playing the best move
  int worlds = 0;              // >0: PPF's way, one tree per fixed deal of the hidden tiles
  float rollout_mix = 0.f;     // share of a leaf's value from a scripted playout
};

// Plays chance events and single-option steps until a real decision or the end.
// `legal` is the pruned option list, empty when the game is over.
void Advance(EclipseState* s, Rng* rng, std::vector<Action>* legal);

// Everything the players can tell apart after a draw, plus the options on offer.
uint64_t OutcomeKey(const EclipseState& s, const std::vector<Action>& legal);

// Re-deals what `viewer` cannot see: rivals' reputation tiles, face-down
// discoveries, the order of the bags and which outer sectors were left out.
void Redeal(EclipseState* s, int viewer, Rng* rng);

Shares Outcome(const EclipseState& s);
Shares Playout(const EclipseState& s, Rng* rng);

class Search {
 public:
  Search(const Net* net, uint64_t seed) : rng(seed), net_(net) {}

  // `real` has a decision pending with these pruned options. Returns visits per
  // option and stores the root's win shares in `value`.
  std::vector<uint32_t> Decide(const EclipseState& real, const std::vector<Action>& legal,
                               int sims, const Params& p, bool noise, Shares* value);

  // Tell the search what was played and what came of it, so the subtree is kept
  // while the same seat decides. Its private view stays valid; other seats' does not.
  void Played(int option, const EclipseState& after, const std::vector<Action>& legal);
  void Forget() { root_ = -1; }

  Rng rng;

 private:
  void Clear() { nodes_.clear(), edges_.clear(), children_.clear(); }
  struct Edge { Action action; float prior; uint32_t visits; Shares value; int32_t outcome; };
  struct Child { uint64_t key; int32_t node, next; };
  struct Node { int32_t first, count; uint32_t visits; Shares value; int8_t player; };

  int NewNode(const EclipseState& s, const std::vector<Action>& legal, const Params& p, Shares* value);
  int Select(const Node& n, const Params& p, bool noisy_root) const;
  void Simulate(const EclipseState& real, const Params& p, bool noise);
  void AddNoise(const Params& p);
  int Find(int edge, uint64_t key) const;

  const Net* net_;
  int root_ = -1;
  std::vector<Node> nodes_;
  std::vector<Edge> edges_;
  std::vector<Child> children_;
  std::vector<std::pair<int, int>> path_;  // node, edge
  std::vector<Action> legal_;
  std::vector<float> priors_;
  Encoding encoding_;
};

}  // namespace eclipse_az
#endif  // ECLIPSE_AZ_SEARCH_H_
