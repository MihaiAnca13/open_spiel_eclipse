// JSON-lines server around EclipseState for the Python bot bridge (ai/bridge.py).
// One request per stdin line, one reply per stdout line.
#include <algorithm>
#include <iostream>
#include <map>
#include <memory>
#include <string>
#include "az/search.h"
#include "open_spiel/games/eclipse/eclipse.h"
#include "open_spiel/games/eclipse/systems/scoring.h"
#include "open_spiel/json/include/nlohmann/json.hpp"
#include "open_spiel/spiel.h"
using nlohmann::json;

// The search's choice among `allow` (all legal actions when empty). It starts from a re-deal, so nothing
// the player cannot see reaches even the root's priors.
open_spiel::Action Choose(const open_spiel::eclipse::EclipseState& real, const json& req) {
  static std::map<std::string, std::unique_ptr<eclipse_az::Net>> nets;
  const std::string path = req.at("net");
  const eclipse_az::Net* net = nullptr;
  if (path != "none") {
    auto& loaded = nets[path];
    if (!loaded) loaded.reset(eclipse_az::Net::Load(path.c_str()));
    if (!loaded) throw std::runtime_error("cannot load net " + path);
    net = loaded.get();
  }
  std::vector<open_spiel::Action> legal = real.LegalActions();
  if (req.contains("allow")) {
    const std::vector<open_spiel::Action> allow = req.at("allow");
    legal.erase(std::remove_if(legal.begin(), legal.end(), [&](auto a) {
      return std::find(allow.begin(), allow.end(), a) == allow.end(); }), legal.end());
  }
  if (legal.empty()) throw std::runtime_error("no allowed legal action");
  if (legal.size() > 1) eclipse_az::PruneMoves(real, &legal);
  if (legal.size() == 1) return legal[0];
  eclipse_az::Search search(net, req.at("seed").get<uint64_t>());
  open_spiel::eclipse::EclipseState world(real);
  eclipse_az::Redeal(&world, real.CurrentPlayer(), &search.rng);
  eclipse_az::Shares value;
  const auto visits = search.Decide(world, legal, req.at("sims"), {}, /*noise=*/false, &value);
  return legal[std::max_element(visits.begin(), visits.end()) - visits.begin()];
}

int main() {
  auto game = open_spiel::LoadGame("eclipse");
  std::unique_ptr<open_spiel::State> s;
  for (std::string line; std::getline(std::cin, line);) {
    json reply = {{"ok", true}};
    try {
      const json req = json::parse(line);
      const std::string cmd = req.at("cmd");
      if (cmd == "load") {
        s = game->DeserializeState(req.at("state").dump());
      } else if (cmd == "new") {
        open_spiel::GameParameters params = {{"rng_seed", open_spiel::GameParameter(req.at("seed").get<int>())}};
        const int players = req.at("species").size();
        params["players"] = open_spiel::GameParameter(players);
        for (int i = 0; i < players; ++i) {
          params["species_p" + std::to_string(i)] = open_spiel::GameParameter(req.at("species").at(i).get<std::string>());
        }
        game = open_spiel::LoadGame("eclipse", params);
        s = game->NewInitialState();
        s->ApplyAction(0);  // the setup chance node
      } else if (!s) {
        throw std::runtime_error("no state loaded");
      } else if (cmd == "legal") {
        json actions = json::array();
        for (auto a : s->LegalActions()) actions.push_back({a, s->ActionToString(s->CurrentPlayer(), a)});
        reply = {{"actions", actions}, {"player", s->CurrentPlayer()}, {"chance", s->IsChanceNode()},
                 {"terminal", s->IsTerminal()}};
      } else if (cmd == "search") {
        reply = {{"action", Choose(*static_cast<open_spiel::eclipse::EclipseState*>(s.get()), req)}};
      } else if (cmd == "apply") {
        s->ApplyAction(req.at("id").get<open_spiel::Action>());
      } else if (cmd == "score") {
        const auto& state = static_cast<open_spiel::eclipse::EclipseState*>(s.get())->RawState();
        const auto scores = open_spiel::eclipse::compute_all_player_scores(state);
        reply = {{"scores", json::array()}};
        for (size_t i = 0; i < state.players.size(); ++i) reply["scores"].push_back(scores[i]);
      } else if (cmd == "dump") {
        std::cout << s->Serialize() << std::endl;  // already one line of JSON
        continue;
      } else {
        throw std::runtime_error("unknown cmd " + cmd);
      }
    } catch (const std::exception& e) {
      reply = {{"error", e.what()}};
    }
    std::cout << reply.dump() << std::endl;
  }
}
