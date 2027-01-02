// Self-play and match runner. See Usage().
#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <immintrin.h>
#include <fstream>
#include <mutex>
#include <sstream>
#include <stdexcept>
#include <string>
#include <thread>

#include "az/search.h"
#include "open_spiel/spiel.h"

using namespace eclipse_az;

namespace {

void Usage() {
  fprintf(stderr,
          "selfplay [--net FILE] --games N --out FILE [--seed S] [--threads T] [--rollout-mix M] [--full N --fast N] [--players 4]\n"
          "    --players 2,3,4,5,6: player counts, taken in turn game by game\n"
          "    --teach: record the scripted player's games instead of searching\n"
          "selfplay --match A B --games DEALS --sims N [--seed S] [--threads T] [--players 4]\n"
          "    A and B are a net file, 'none' (search with scripted playouts), 'script', 'greedy', 'heuristic' or 'random'.\n"
          "    --worlds N: B searches N fixed deals of the hidden tiles instead of re-dealing one tree\n"
          "    Each deal is played with A in every seat against B in the others; A's fair share is 1 / players.\n"
          "selfplay --layout\n");
  exit(2);
}

std::unique_ptr<EclipseState> NewGame(uint64_t seed, int players) {
  auto game = open_spiel::LoadGame("eclipse", {{"rng_seed", open_spiel::GameParameter(static_cast<int>(seed & 0x7fffffff))},
                                               {"players", open_spiel::GameParameter(players)},
                                               {"randomize_races", open_spiel::GameParameter(true)},
                                               {"randomize_modules", open_spiel::GameParameter(true)}});
  return std::make_unique<EclipseState>(game);
}

// IEEE half, for compact sample files. Inputs are small, finite numbers.
uint16_t Half(float f) { return _cvtss_sh(f, 0); }

template <typename T>
void Append(std::string* b, const T* data, size_t n) { b->append(reinterpret_cast<const char*>(data), n * sizeof(T)); }

// Columns of the sample file; layout documented in model.py's load_samples.
struct Columns {
  int n = 0;
  std::string count, pairs, moves, token[kTokenTypes], pair, move, move_x, policy, value, vp;

  void Add(const Encoding& e, const std::vector<uint32_t>& visits) {
    ++n;
    for (int c : e.count) { uint8_t x = c; Append(&count, &x, 1); }
    uint16_t np = e.pairs.size(), nm = e.moves.size();
    Append(&pairs, &np, 1);
    Append(&moves, &nm, 1);
    for (int t = 0; t < kTokenTypes; ++t) AppendHalf(&token[t], e.token[t], e.count[t] * kTokenWidth[t]);
    Append(&pair, e.pairs.data(), np);
    Append(&move, e.moves.data(), nm);
    AppendHalf(&move_x, e.move, nm * kMoveWidth);
    float total = 0;
    for (uint32_t v : visits) total += v;
    for (uint32_t v : visits) { float x = v / total; Append(&policy, &x, 1); }
  }
  static void AppendHalf(std::string* b, const std::vector<float>& x, size_t n) {
    for (size_t i = 0; i < n; ++i) { uint16_t h = Half(x[i]); Append(b, &h, 1); }
  }
  void Take(const Columns& o) {
    n += o.n;
    count += o.count; pairs += o.pairs; moves += o.moves;
    for (int t = 0; t < kTokenTypes; ++t) token[t] += o.token[t];
    pair += o.pair; move += o.move; move_x += o.move_x; policy += o.policy; value += o.value; vp += o.vp;
  }
  void Write(const std::string& path) const {
    std::string head = "ECLZ";
    const int32_t version = 1, count_n = n;
    Append(&head, &version, 1);
    Append(&head, &count_n, 1);
    Append(&head, kTokenWidth, kTokenTypes);
    Append(&head, &kMoveWidth, 1);
    Append(&head, &kMoveKinds, 1);
    std::ofstream f(path + ".tmp", std::ios::binary);
    f << head << count << pairs << moves;
    for (const auto& t : token) f << t;
    f << pair << move << move_x << policy << value << vp;
    f.close();
    if (!f || rename((path + ".tmp").c_str(), path.c_str())) { perror(path.c_str()); exit(1); }
  }
};

struct Tally {
  long games = 0, seats = 0, unfinished = 0, steps = 0, searched = 0, eliminated = 0;
  double vp = 0;
};

int Pick(const std::vector<uint32_t>& visits, bool sample, Rng* rng) {
  if (!sample) return std::max_element(visits.begin(), visits.end()) - visits.begin();
  uint64_t total = 0;
  for (uint32_t v : visits) total += v;
  uint32_t r = rng->below(total);
  for (size_t i = 0; i < visits.size(); ++i) {
    if (r < visits[i]) return i;
    r -= visits[i];
  }
  return 0;
}

void CountEnd(const EclipseState& s, Tally* t) {
  ++t->games;
  t->seats += s.NumPlayers();
  t->steps += s.MoveNumber();
  t->unfinished += s.RawState().current_round <= 8;
  for (const auto& p : s.RawState().players) t->eliminated += p.eliminated;
  for (double v : s.Returns()) t->vp += std::floor(v);
}

// `teach`: no search; the scripted player plays and its preferences are the
// policy target. Every 8th decision is recorded, as positions in a game are alike.
void SelfPlay(const Net* net, uint64_t seed, int players, const Params& p, bool teach, Columns* out, Tally* tally) {
  auto s = NewGame(seed, players);
  Search search(net, seed ^ 0xA5A5);
  Rng luck(seed + 77);
  Encoding e;
  Columns game;
  std::vector<std::pair<int, Shares>> recorded;  // mover, search value
  std::vector<Action> legal;
  std::vector<float> priors;
  int seat = -1, decisions = 0;
  bool full = false;
  try {
    Advance(s.get(), &luck, &legal);
    while (!legal.empty()) {
      const int player = s->CurrentPlayer();
      Shares q{};
      std::vector<uint32_t> visits;
      if (teach) {
        full = search.rng.below(8) == 0;
        ScriptedPriors(*s, legal, &priors);
        for (float x : priors) visits.push_back(1 + 1e6f * x);
      } else {
        if (player != seat) full = search.rng.uniform() < p.full_prob;
        visits = search.Decide(*s, legal, full ? p.full_sims : p.fast_sims, p, full, &q);
      }
      seat = player;
      if (full) {
        Encode(*s, player, legal, &e);
        game.Add(e, visits);
        recorded.push_back({player, q});
      }
      const int pick = Pick(visits, teach || decisions < p.sample_moves, &search.rng);
      ++decisions;
      s->ApplyAction(legal[pick]);
      Advance(s.get(), &luck, &legal);
      search.Played(pick, *s, legal);
    }
  } catch (const std::exception& error) {  // the moves so far, to replay the game up to the error
    std::string moves;
    for (Action a : s->History()) moves += " " + std::to_string(a);
    throw std::runtime_error(std::string(error.what()) + "\n  moves:" + moves);
  }
  tally->searched += decisions;
  CountEnd(*s, tally);
  if (s->RawState().current_round <= 8) return;  // hit the move cap: a bug, not a result
  const Shares won = Outcome(*s);
  const auto vp = s->Returns();
  const float mix = teach ? 1.f : 0.5f;  // half result, half search estimate
  for (const auto& [mover, q] : recorded) {
    float value[kPlayers] = {}, points[kPlayers] = {};
    for (int i = 0; i < players; ++i) {
      const int seat_i = (mover + i) % players;
      value[i] = mix * won[seat_i] + (1 - mix) * q[seat_i];
      points[i] = std::floor(vp[seat_i]);
    }
    Append(&game.value, value, kPlayers);
    Append(&game.vp, points, kPlayers);
  }
  out->Take(game);
}

struct Bot {
  std::string name;
  std::unique_ptr<Net> net;
  explicit Bot(const std::string& n) : name(n) {
    if (n == "none" || !searches()) return;
    net.reset(Net::Load(n.c_str()));
    if (!net) exit(1);
  }
  bool searches() const { return name != "script" && name != "random" && name != "greedy" && name != "heuristic"; }
};

// One game; `a_seat` is played by A. Best moves only. Returns A's win share.
float Match(const Bot& a, const Bot& b, int a_seat, uint64_t seed, int players, const Params& p, Tally* tally, double* lead) {
  auto s = NewGame(seed, players);
  Search search[2] = {Search(a.net.get(), seed + 1), Search(b.net.get(), seed + 2)};
  Rng luck(seed + 77);
  std::vector<Action> legal;
  Advance(s.get(), &luck, &legal);
  while (!legal.empty()) {
    const int w = s->CurrentPlayer() == a_seat ? 0 : 1;
    const Bot& bot = w == 0 ? a : b;
    search[1 - w].Forget();
    int pick;
    if (bot.searches()) {
      Shares q;
      Params mine = p;
      if (w == 0) mine.worlds = 0;
      pick = Pick(search[w].Decide(*s, legal, p.full_sims, mine, false, &q), false, nullptr);
    } else if (bot.name == "random") {
      pick = luck.below(legal.size());
    } else {
      const Action a = bot.name == "script" ? ScriptedMove(*s, legal, &luck.s)
                                            : BaselineMove(*s, legal, bot.name == "heuristic", &luck.s);
      pick = std::find(legal.begin(), legal.end(), a) - legal.begin();
    }
    s->ApplyAction(legal[pick]);
    Advance(s.get(), &luck, &legal);
    if (bot.searches()) search[w].Played(pick, *s, legal);
  }
  CountEnd(*s, tally);
  const auto vp = s->Returns();
  double rest = 0;
  for (int i = 0; i < players; ++i) if (i != a_seat) rest += std::floor(vp[i]) / (players - 1);
  *lead = std::floor(vp[a_seat]) - rest;
  return Outcome(*s)[a_seat];
}

}  // namespace

int main(int argc, char** argv) {
  open_spiel::SetErrorHandler([](const std::string& error) { throw std::runtime_error(error); });
  std::string net_path, out, a, b;
  int games = 0, threads = std::max(1u, std::thread::hardware_concurrency());
  uint64_t seed = 1;
  std::vector<int> players;
  Params p;
  bool teach = false;
  for (int i = 1; i < argc; ++i) {
    const std::string k = argv[i];
    auto next = [&]() -> std::string { if (++i >= argc) Usage(); return argv[i]; };
    if (k == "--net") net_path = next();
    else if (k == "--out") out = next();
    else if (k == "--games") games = std::stoi(next());
    else if (k == "--seed") seed = std::stoull(next());
    else if (k == "--threads") threads = std::stoi(next());
    else if (k == "--rollout-mix") p.rollout_mix = std::stof(next());
    else if (k == "--full" || k == "--sims") p.full_sims = std::stoi(next());
    else if (k == "--fast") p.fast_sims = std::stoi(next());
    else if (k == "--players") {
      std::stringstream list(next());
      for (std::string n; std::getline(list, n, ',');) players.push_back(std::stoi(n));
    }
    else if (k == "--teach") teach = true;
    else if (k == "--worlds") p.worlds = std::stoi(next());
    else if (k == "--match") { a = next(); b = next(); }
    else if (k == "--layout") {
      printf("{\"tokens\": [");
      for (int t = 0; t < kTokenTypes; ++t) printf("%s%d", t ? ", " : "", kTokenWidth[t]);
      printf("], \"move_kinds\": %d, \"move_width\": %d}\n", kMoveKinds, kMoveWidth);
      return 0;
    } else Usage();
  }
  if (players.empty()) players = {4};
  for (int n : players) if (n < 2 || n > kPlayers) Usage();
  if (games <= 0 || (a.empty() ? out.empty() : players.size() > 1)) Usage();
  const int seats = players[0];  // of a match

  const auto start = std::chrono::steady_clock::now();
  std::unique_ptr<Net> net;
  if (!net_path.empty() && !(net = std::unique_ptr<Net>(Net::Load(net_path.c_str())))) return 1;
  std::unique_ptr<Bot> bot_a, bot_b;
  if (!a.empty()) bot_a = std::make_unique<Bot>(a), bot_b = std::make_unique<Bot>(b);
  const int jobs = a.empty() ? games : games * seats;
  std::vector<float> share(jobs);
  std::vector<double> lead(jobs);
  // One slot per game, so the file does not depend on thread timing.
  std::vector<Columns> parts(a.empty() ? jobs : 0);
  Tally total;
  std::mutex mutex;
  std::atomic<int> job{0}, failed{0};
  std::vector<std::thread> pool;
  for (int t = 0; t < threads; ++t) {
    pool.emplace_back([&] {
      Tally tally;
      for (int i; (i = job++) < jobs;) {
        try {
          if (a.empty()) SelfPlay(net.get(), seed + i, players[i % players.size()], p, teach, &parts[i], &tally);
          else share[i] = Match(*bot_a, *bot_b, i % seats, seed + i / seats, seats, p, &tally, &lead[i]);
        } catch (const std::exception& error) {  // drop this game (of a match: its deal) and go on
          share[i] = NAN;
          ++failed;
          const bool match = !a.empty();
          fprintf(stderr, "GAME SKIPPED: seed %llu, %d players: %s\n", (unsigned long long)(match ? seed + i / seats : seed + i),
                  match ? seats : players[i % players.size()], error.what());
        }
      }
      std::lock_guard<std::mutex> lock(mutex);
      total.games += tally.games; total.seats += tally.seats; total.unfinished += tally.unfinished; total.steps += tally.steps;
      total.searched += tally.searched; total.eliminated += tally.eliminated; total.vp += tally.vp;
    });
  }
  for (auto& t : pool) t.join();
  const double seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
  if (!a.empty()) {
    double mean = 0, var = 0, ahead = 0;  // error over deals: the games of a deal are related
    std::vector<double> deal(games);
    for (int i = 0; i < jobs; ++i) deal[i / seats] += share[i] / seats;
    for (int i = 0; i < jobs; ++i) if (!std::isnan(deal[i / seats])) ahead += lead[i];
    deal.erase(std::remove_if(deal.begin(), deal.end(), [](double d) { return std::isnan(d); }), deal.end());
    games = deal.size();
    ahead /= std::max(1, games * seats);
    for (double d : deal) mean += d / games;
    for (double d : deal) var += (d - mean) * (d - mean);
    printf("{\"share\": %.4f, \"se\": %.4f, \"vp_lead\": %.2f, ", mean, games > 1 ? std::sqrt(var / (games - 1) / games) : 0, ahead);
  } else {
    Columns all;
    for (const Columns& c : parts) all.Take(c);
    all.Write(out);
    printf("{\"samples\": %d, \"decisions\": %.0f, ", all.n, double(total.searched) / total.games);
  }
  printf("\"skipped\": %d, \"games\": %ld, \"unfinished\": %ld, \"steps\": %.0f, \"vp\": %.1f, \"eliminated\": %.3f, \"seconds\": %.1f}\n", failed.load(), total.games,
         total.unfinished, double(total.steps) / total.games, total.vp / total.seats, double(total.eliminated) / total.seats, seconds);
}
