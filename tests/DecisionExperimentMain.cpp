#include "hawkeslob/DecisionEngine.hpp"

#include <fstream>
#include <iomanip>
#include <iostream>
#include <random>
#include <string>
#include <vector>

int main(int argc, char** argv) {
    const std::size_t runs =
        argc > 1 ? static_cast<std::size_t>(std::stoull(argv[1])) : 1000;
    const std::string path =
        argc > 2 ? argv[2] : "decision_experiment.csv";
    std::ofstream output(path);
    if (!output) return 1;
    output << "seed,liquidity,twap_cost_bps,belief_cost_bps,"
              "robust_cost_bps,twap_fill,belief_fill,adverse_probability\n";

    std::mt19937_64 rng(20260421);
    std::uniform_real_distribution<double> liquidity(0.25, 1.75);
    std::uniform_real_distribution<double> informed(0.05, 0.95);
    std::uniform_real_distribution<double> stress(0.0, 1.0);
    double twapCost = 0.0;
    double beliefCost = 0.0;
    double robustCost = 0.0;
    double twapFill = 0.0;
    double beliefFill = 0.0;

    for (std::size_t run = 0; run < runs; ++run) {
        const double liquid = liquidity(rng);
        const double informedFlow = informed(rng);
        hawkeslob::LiquidityPosterior posterior{
            {liquid, 0.6, 0.8, informedFlow},
            {0.05, 0.08, 0.06, 0.04}
        };
        hawkeslob::ExecutionRequest request{
            1000.0, 300.0, 100.0, liquid * 100.0, liquid * 100.0,
            1.0, 100.0, 0.20, 0.05
        };
        hawkeslob::ExecutionActionPlan twap =
            hawkeslob::twapDecision(request, 60.0, rng());
        hawkeslob::ExecutionActionPlan belief =
            hawkeslob::beliefStateDecision(request, posterior, 60.0, rng());
        const double shock = stress(rng) * (1.8 - liquid) * 8.0;
        const double twapRunCost = twap.expectedCostBps + shock;
        const double beliefRunCost = belief.expectedCostBps +
            shock * (belief.action == hawkeslob::ExecutionAction::Delay ? 0.35 : 0.70);
        const auto robust = hawkeslob::robustExecutionDecision(
            request, posterior,
            {beliefRunCost, beliefRunCost * 1.20,
             beliefRunCost * 1.80},
            0.95, 60.0);
        const double adverse =
            hawkeslob::adverseSelectionProbability(
                posterior,
                {liquid * 100.0, 1.0,
                 0.45 + informedFlow * 0.25,
                 0.5, 0.30, 0.20});
        twapCost += twapRunCost;
        beliefCost += beliefRunCost;
        robustCost += robust.worstCaseCostBps;
        twapFill += twap.estimatedFillProbability;
        beliefFill += belief.estimatedFillProbability;
        output << std::setprecision(12)
               << run << ',' << liquid << ','
               << twapRunCost << ',' << beliefRunCost << ','
               << robust.worstCaseCostBps << ','
               << twap.estimatedFillProbability << ','
               << belief.estimatedFillProbability << ','
               << adverse << '\n';
    }
    std::cout << std::fixed << std::setprecision(4)
              << "runs=" << runs
              << " twap_cost=" << twapCost / runs
              << " belief_cost=" << beliefCost / runs
              << " robust_worst=" << robustCost / runs
              << " twap_fill=" << twapFill / runs
              << " belief_fill=" << beliefFill / runs << '\n';
    return 0;
}
