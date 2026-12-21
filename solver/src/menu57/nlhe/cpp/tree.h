// Public betting tree built exactly per nlhe/SPEC.md.
#pragma once
#include <cstdint>
#include <map>
#include <string>
#include <utility>
#include <vector>

#include "cards.h"

namespace nlhe {

enum Street : int { kPreflop = 0, kFlop = 1, kTurn = 2, kRiver = 3 };
const char* street_name(int s);
int street_from_name(const std::string& s);
inline int board_size_for_street(int s) { return s == kPreflop ? 0 : s + 2; }

struct StreetAbstraction {
  std::vector<int> bet_sizes;    // integer pot percentages
  std::vector<int> raise_sizes;  // integer pot percentages
  bool allin = true;
  int max_raises = 3;
  int allin_threshold_pct = 0;
  int allin_max_pot_pct = 0;  // Zero preserves uncapped legacy research menus.
};

struct Abstraction {
  StreetAbstraction street[4];
};

struct State {
  int street = kRiver;
  std::vector<int> board;
  int pot_start = 0;
  int commit[2] = {0, 0};
  int stack[2] = {0, 0};
  int to_act = 0;
  int last_raise = 100;
  int num_raises = 0;
  int sb = 50, bb = 100;
  int pot() const { return pot_start + commit[0] + commit[1]; }
};

enum class NodeType : uint8_t { kDecision, kChance, kFold, kShowdown, kLeaf };

struct Node {
  NodeType type;
  int8_t player = -1;  // decision: actor; fold: the player who folded
  int8_t street = 0;   // street on which this node sits (chance: street dealt next)
  int8_t chance_depth = 0;  // chance levels between the root and this node
  int pot = 0;              // total pot at this node
  int added[2] = {0, 0};    // chips each player added since the subgame root
  int stack[2] = {0, 0};
  int commit[2] = {0, 0};  // current-street commitments (decision nodes)
  int last_raise = 0;
  int num_raises = 0;
  int first_child = -1;
  int num_children = 0;
  int parent = -1;
  // Edge into this node: token such as "x", "c", "f", "b300", or "/" for chance.
  std::string token;
  int storage = -1;  // decision nodes: index into solver storage tables
};

struct TreeOptions {
  // Last street whose betting is represented. A street end before a later
  // street becomes a kLeaf node (depth-limited solving). kRiver = full depth.
  int depth_limit_street = kRiver;
  // Root is the end of `root.street`: a chance node deals the next street
  // and player 0 acts first there. Used for boundary values (e.g. the
  // turn-end public state of TEH: all rivers solved in one tree).
  bool chance_root = false;
  // A-turn (branch aturn-prep, 2026-10-29; turn_expand.h): turn-end leaves to expand, each named by its history in the
  // depth-limited tree (Tree::history(node, {}), e.g. "x b300 c"). A listed street end is built as the full-depth tree
  // builds it (a chance node dealing the river, then the river's betting in this abstraction's river menu) instead of
  // a kLeaf node; every other street end stays a leaf. Empty (the default): the tree is built exactly as before, node
  // for node. Needs a turn root with depth_limit_street kTurn and no chance_root; every listed history must name a
  // depth-limit leaf, once (else the constructor throws). The depth-0 nodes keep the depth-limited tree's relative
  // order and histories (an expanded subtree is inserted where its leaf was built), so strategy_digest and an export's
  // turn keys mean the same nodes; with every leaf listed the tree is the full-depth tree (depth_limit_street kRiver)
  // node for node.
  // A1 (branch a1-prep, 2026-10-29; flop_expand.h): the same at a flop root with depth_limit_street kFlop. A listed
  // flop-end leaf is built one street deeper: a chance node dealing the turn, the turn's betting in this abstraction's
  // turn menu, and the turn's street ends as depth-limit leaves (kLeaf at chance depth 1; an all-in street end a
  // showdown, as everywhere). So the expanded subtrees end one street after depth_limit_street: with every leaf listed
  // the tree is the flop-through-turn tree (depth_limit_street kTurn) node for node, and the depth-0 nodes keep the
  // flop-limited tree's relative order and histories.
  std::vector<std::string> expand_leaves = {};
  // Continuation menu (probe-a25f, 2026-11-11; flop_expand.turn_menu; research only, off by default): with
  // expand_menu_on the betting BELOW an expanded leaf (every decision node at chance depth >= 1) is built with
  // expand_menu instead of this abstraction's menu of that street: the search's model of the next street may be
  // coarser than the game's. abstraction() stays the query's (the game the root street's strategy is exported for and
  // certified in), and the chance-depth-0 nodes are built exactly as before. Needs expand_leaves (the constructor
  // throws otherwise). Off: the tree is built as before, node for node.
  bool expand_menu_on = false;
  StreetAbstraction expand_menu = {};
  // An explicit UPI tree uses street-local bet-to amounts keyed by the public history.
  bool explicit_lines = false;
  bool split_later = false;
  bool wide_turn = false;
  std::map<std::string, std::vector<int>> bets;
  std::map<std::string, std::vector<std::string>> excluded_actions;
};

class Tree {
 public:
  Tree(const State& root, const Abstraction& abs, TreeOptions opt = {});
  // Same legal actions as construction, retaining just the current path and its siblings.
  struct RiverSize { size_t rows = 0, nodes = 0, estimate = 0; };
  static RiverSize river_size(const State& root, const Abstraction& abs);
  const State& root() const { return root_; }
  const Abstraction& abstraction() const { return abs_; }
  const std::vector<Node>& nodes() const { return nodes_; }
  const Node& node(int i) const { return nodes_[i]; }
  int num_decision_nodes() const { return num_decision_; }
  // Public state at a decision node, given the chance cards dealt after the
  // root (usable as the root of a new subgame).
  State state_at(int node, const std::vector<int>& dealt) const;
  // History string (SPEC key without board) for a node, with chance cards
  // supplied in order for each chance level passed on the path.
  std::string history(int node, const std::vector<int>& dealt) const;

 private:
  Tree(const State& root, const Abstraction& abs, TreeOptions opt, RiverSize* size);
  void build(int idx, const State& s, RiverSize* size = nullptr, size_t history_length = 0);
  std::vector<std::pair<std::string, State>> actions(const State& s, NodeType* end_type,
                                                     std::vector<int>* child_types) const;
  State root_;
  Abstraction abs_;
  TreeOptions opt_;
  std::vector<Node> nodes_;
  int num_decision_ = 0;
  // TreeOptions::expand_leaves while building: history -> leaves it matched (empty when nothing is expanded).
  std::vector<std::pair<std::string, int>> expand_hits_;
};

}  // namespace nlhe
