#include "hawkeslob/DecisionEngine.hpp"

#include <cmath>
#include <iostream>
#include <stdexcept>

using namespace hawkeslob;

namespace {

void require(bool condition, const char* message) {
    if (!condition) throw std::runtime_error(message);
}

void testLatentFiltering() {
    LiquidityPosterior prior{
        {1.0, 0.6, 0.8, 0.25},
        {0.10, 0.10, 0.10, 0.10}
    };
    LatentObservation observation{
        20.0, 3.0, 0.9, 0.8, 0.9, 0.7
    };
    LiquidityPosterior posterior =
        updateLatentLiquidity(prior, observation, 1.0);
    require(posterior.mean.liquidity >= 0.0 &&
            posterior.mean.liquidity <= 2.0,
            "Latent liquidity out of bounds");
    require(posterior.mean.informedFlow >= 0.0 &&
            posterior.mean.informedFlow <= 1.0,
            "Informed-flow probability out of bounds");
    require(posterior.variance.liquidity < prior.variance.liquidity ||
            posterior.variance.liquidity >= 0.0,
            "Posterior variance invalid");
}

void testCounterfactualConsistency() {
    LiquidityPosterior posterior{
        {1.0, 0.7, 0.8, 0.30},
        {0.05, 0.06, 0.05, 0.04}
    };
    MarketDecisionState state{
        100.0, 120.0, 100.0, 1.0,
        200.0, 0.0, 300.0, posterior
    };
    const std::vector<ExecutionAction> actions =
        availableActions(state);
    require(actions.size() >= 5, "Expected available action set");
    const std::vector<CounterfactualOutcome> outcomes =
        simulateCounterfactuals(state, actions, 1000, 1234);
    require(outcomes.size() == actions.size(),
            "Counterfactual outcome count mismatch");
    for (const CounterfactualOutcome& outcome : outcomes) {
        require(outcome.meanFillProbability >= 0.0 &&
                outcome.meanFillProbability <= 1.0,
                "Fill probability out of bounds");
        require(std::isfinite(outcome.meanImplementationShortfall),
                "Shortfall must be finite");
    }
}

void testExecutionPoliciesAndConstraints() {
    ExecutionRequest request{
        1000.0, 300.0, 100.0, 100.0, 100.0,
        1.0, 100.0, 0.20, 0.05
    };
    LiquidityPosterior posterior{
        {1.1, 0.7, 0.9, 0.25},
        {0.04, 0.05, 0.04, 0.03}
    };
    ExecutionActionPlan belief =
        beliefStateDecision(request, posterior, 60.0, 7);
    ExecutionActionPlan twap =
        twapDecision(request, 60.0, 7);
    require(belief.quantity >= 0.0 &&
            belief.quantity <= request.targetQuantity,
            "Belief quantity constraint violated");
    require(twap.quantity >= 0.0,
            "TWAP quantity constraint violated");
    LatentObservation observation{
        200.0, 1.0, 0.8, 0.7, 0.8, 0.6
    };
    const double adverse =
        adverseSelectionProbability(posterior, observation);
    require(adverse >= 0.0 && adverse <= 1.0,
            "Adverse-selection probability out of bounds");
}

void testRobustMetrics() {
    ExecutionMetrics metrics =
        evaluateExecutionCosts({1.0, 2.0, 3.0, 20.0},
                               {0.8, 0.9, 1.0, 0.7},
                               50.0, 100.0, 0.75);
    require(metrics.meanCostBps > 0.0, "Mean cost must be positive");
    require(metrics.cvar >= metrics.meanCostBps,
            "CVaR must be at least the mean");
    ExecutionRequest request{
        100.0, 100.0, 100.0, 100.0, 100.0,
        1.0, 100.0, 0.1, 0.05
    };
    LiquidityPosterior posterior{
        {0.5, 0.5, 0.5, 0.8},
        {0.10, 0.10, 0.10, 0.10}
    };
    RobustPolicyResult robust =
        robustExecutionDecision(request, posterior,
                                {2.0, 5.0, 12.0}, 0.75, 20.0);
    require(robust.worstCaseCostBps >= robust.plan.expectedCostBps,
            "Worst-case cost must not be lower");
}

void testDiscreteControlPolicy() {
    ExecutionRequest request{
        100.0, 100.0, 100.0, 100.0, 100.0,
        100.0, 100.0, 0.20, 0.01
    };
    DiscreteControlPolicy policy =
        solveDiscreteExecutionDP(request, 20, 10, 0.5);
    require(policy.quantityGrid.size() == 21,
            "Quantity grid mismatch");
    require(policy.valueAtRemainingQuantity.size() == 21,
            "Value grid mismatch");
    require(std::isfinite(policy.valueAtRemainingQuantity[20]),
            "DP value must be finite");
    require(policy.valueAtRemainingQuantity[0] == 0.0,
            "Terminal completion value must be zero");
}

} // namespace

int main() {
    try {
        testLatentFiltering();
        testCounterfactualConsistency();
        testExecutionPoliciesAndConstraints();
        testRobustMetrics();
        testDiscreteControlPolicy();
        std::cout << "HawkesLOB 2.0 decision tests passed\n";
        return 0;
    } catch (const std::exception& error) {
        std::cerr << "Decision test failed: " << error.what() << '\n';
        return 1;
    }
}
