// River re-solving with an optional opponent range drawn from the start of the turn.
// The exported strategy is always evaluated at the actual river ranges.
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <numeric>
#include <stdexcept>
#include <vector>
#include "cli.h"
#include "config.h"
#include "sl.h"
#include "solver.h"

using namespace nlhe;
namespace {
using Vec = std::vector<float>;
using Reach = std::array<Vec, 2>;
constexpr double target = .19;  // maximum gain of either player in percent of the river pot

// One auxiliary game per defender. The usual opponent always plays. An
// additional copy of the opponent can choose, separately by private hand,
// to enter or take its original best response value. Both copies face the
// same defender. Their best continuation after entering is identical.
struct Entry {
    int opponent;
    Vec value, play_regret, exit_regret, outside, prob, reach;

    Entry(Solver& original, int p)
        : opponent(p), value(original.num_hands()), play_regret(value), exit_regret(value),
          outside(value), prob(value.size(), .5f), reach(value) {
        original.root_cfv(p, true, outside.data());
    }

    void step(Solver& s, const Reach& actual, const Reach& extra) {
        int t = s.iteration();
        for (size_t i = 0; i < reach.size(); ++i)
            reach[i] = actual[opponent][i] + double(extra[opponent][i]) * prob[i];
        s.set_root_reach(opponent == 0 ? reach.data() : actual[0].data(),
                         opponent == 1 ? reach.data() : actual[1].data());
        for (int p = 0; p < 2; ++p) {
            s.external_update(p, value.data());
            if (p != opponent) continue;
            // Same DCFR discounts as in the underlying alternating updates.
            double a = std::pow(t, 1.5), b = std::pow(t, .25);
            float positive = a / (1 + a), negative = b / (1 + b);
            for (size_t i = 0; i < reach.size(); ++i) {
                float delta = value[i] - outside[i], q = prob[i];
                float& u = play_regret[i];
                float& v = exit_regret[i];
                u = u * (u > 0 ? positive : negative) + (1 - q) * delta;
                v = v * (v > 0 ? positive : negative) - q * delta;
                float x = std::max(0.f, u), y = std::max(0.f, v);
                prob[i] = x + y > 0 ? x / (x + y) : .5f;
            }
        }
    }
};

double check(Solver& s, int count) {
    auto result = s.evaluate();
    double a = 100 * (result.br[0] - result.ev[0]) / result.pot;
    double b = 100 * (result.br[1] - result.ev[1]) / result.pot;
    std::printf("{\"check\":%d,\"gains\":[%.10f,%.10f]}\n", count, a, b);
    return std::max(a,b);
}

int run(const char* path) {
    const Json cfg = load_json_file(path);
    auto root = state_from_json(cfg.at("root"));
    auto abs = abstraction_from_json(cfg.at("abstraction"));
    if (root.street != kRiver) throw std::runtime_error("Expected a river query");
    SolverParams prm;
    prm.threads = 1;
    prm.beta = .25;
    prm.gamma = 4;
    const auto mask = card_mask(root.board);
    const auto ranges = parse_ranges(cfg, mask, prm.deck, false);
    const auto prior = parse_ranges(cfg.at("turn"), mask, prm.deck, false);
    Tree tree(root, abs);
    // Build with the turn supports to include hands whose own action on
    // the turn gave them zero posterior weight. Remove the river blockers.
    Solver result(tree, prior, prm);
    const auto ref = read_exchange_profile("old");
    if (ref.rows_renormalized || state_to_json(ref.root) != state_to_json(root) ||
        abstraction_to_json(ref.abs) != abstraction_to_json(abs))
        throw std::runtime_error("River input and inherited strategy disagree");
    import_profile(result, tree, ref, "", prm.deck);
    Reach post, extra;
    for (int p = 0; p < 2; ++p) {
        for (int h : result.hand_ids()) {
            if (ranges[p][h] > 0 && prior[p][h] <= 0)
                throw std::runtime_error("Posterior outside turn support");
            post[p].push_back(ranges[p][h]);
            extra[p].push_back(prior[p][h]);
        }
        double scale = std::accumulate(post[p].begin(),post[p].end(),0.) /
                       std::accumulate(extra[p].begin(),extra[p].end(),0.);
        for (float& w : extra[p]) w *= scale;
    }
    result.set_root_reach(post[0].data(), post[1].data());
    if (check(result, 0) < target) {
        // Caller returns the original bytes without a second normalization.
        std::puts("{\"route\":\"keep\",\"iterations\":0}");
        return 0;
    }
    Solver left(tree,prior,prm), right(tree,prior,prm);
    Entry vs_ip(result,1), vs_oop(result,0);
    for (int i = 1; i <= 1024; ++i) {
        vs_ip.step(left, post, extra);
        vs_oop.step(right, post, extra);
        if (i < 256 || i % 128) continue;
        for (int j = 0; j < int(tree.nodes().size()); ++j) {
            const auto& n = tree.node(j);
            if (n.type != NodeType::kDecision) continue;
            auto row = (n.player == 0 ? left : right).average_strategy(j,{});
            result.set_average_strategy(j,{},row.data());
        }
        if (check(result,i) < target) {
            result.export_profile("policy");
            std::printf("{\"route\":\"guard\",\"iterations\":%d}\n",i);
            return 0;
        }
    }
    // If protecting earlier hand values conflicts with accuracy at this
    // river, fall back to ordinary direct CFR at the two actual ranges.
    Solver fresh(tree,ranges,prm);
    do {
        fresh.run(64);
    } while (fresh.evaluate().expl_pct() >= target/2 && fresh.iteration() < 1024);
    check(fresh,fresh.iteration());
    fresh.export_profile("policy");
    std::printf("{\"route\":\"fresh\",\"iterations\":%d}\n",fresh.iteration());
    return 0;
}
}  // namespace

int main(int argc,char** argv) {
    return run_tool(argc,argv,1,"nlhe_protect solve.json",[&]{return run(argv[1]);});
}
