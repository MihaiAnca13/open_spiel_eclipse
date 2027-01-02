// Contract between the engine, the network and the search: what the network sees.
// Tokens (typed rows) + map links + relations + legal moves. No fixed-size padding.
#ifndef ECLIPSE_AZ_ENCODING_H_
#define ECLIPSE_AZ_ENCODING_H_

#include <cstdint>
#include <vector>

#include "open_spiel/games/eclipse/eclipse.h"

namespace eclipse_az {

using open_spiel::Action;
using open_spiel::eclipse::EclipseState;

constexpr int kPlayers = 6;  // the most a game can have; smaller games leave the last seats empty

// Tokens are stored grouped by type in this order; players start with the viewer,
// then the other seats in seat order.
enum TokenType : uint8_t { kGlobal, kPlayer, kHex, kShips, kBlueprint, kTech, kTokenTypes };

// Pairwise relations, used as attention bias. Hex-to-hex links are direction-aware
// in `links`; everything else is listed once per ordered pair in `relations`.
enum Relation : uint8_t {
  kFullWormhole, kHalfWormhole, kWarp, kBlockedEdge,   // hex -> hex
  kShipsAt, kHolds,                                    // ships -> hex, hex -> ships
  kUsesBlueprint, kBlueprintOf,                        // ships -> blueprint, back
  kOwns, kOwnedBy,                                     // player -> hex/ships/blueprint, back
  kDiplomacy,                                          // player <-> player
  kRelations
};

struct Pair { uint8_t from, to, relation; };

// Up to three tokens a move touches; 255 = none.
struct Move {
  uint8_t kind;
  uint8_t token[3];
};

// Widths live in encode.h, next to the code that writes them, and are exported to
// Python by `selfplay --layout`.
extern const int kTokenWidth[kTokenTypes];
extern const int kMoveKinds;
extern const int kMoveWidth;

struct Encoding {
  std::vector<float> token[kTokenTypes];  // rows of kTokenWidth[t]
  int count[kTokenTypes];
  std::vector<Pair> pairs;                // token indices are global (all types concatenated)
  std::vector<Move> moves;                // same order as `legal`
  std::vector<float> move;                // rows of kMoveWidth
  int tokens() const { int n = 0; for (int c : count) n += c; return n; }
};

// Seen by `viewer`; never reads what that seat cannot know. Reuses `out`'s memory.
void Encode(const EclipseState& state, int viewer, const std::vector<Action>& legal, Encoding* out);

// priors: softmax over moves. value: win share per seat, viewer first, sums to 1.
class Net {
 public:
  static Net* Load(const char* path);     // nullptr if the file is missing or the layout differs
  void Eval(const Encoding& e, std::vector<float>* priors, float value[kPlayers]) const;  // thread-safe
  struct Impl;
  Impl* impl = nullptr;
};

// Picks one of `legal` for rollouts; fast (a few microseconds) and sensible.
Action ScriptedMove(const EclipseState& state, const std::vector<Action>& legal, uint64_t* rng);
// The old project's Greedy and Heuristic players, for matches only.
Action BaselineMove(const EclipseState& s, const std::vector<Action>& legal, bool heuristic, uint64_t* rng);

// The same preferences as a probability per option, all above zero.
void ScriptedPriors(const EclipseState& state, const std::vector<Action>& legal, std::vector<float>* priors);

// Drops useless or duplicate options, never returns an empty list. See moves.cc.
void PruneMoves(const EclipseState& state, std::vector<Action>* legal);

}  // namespace eclipse_az
#endif  // ECLIPSE_AZ_ENCODING_H_
