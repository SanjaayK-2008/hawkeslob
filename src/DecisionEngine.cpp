#include "hawkeslob/DecisionEngine.hpp"

#include <algorithm>
#include <cmath>
#include <fstream>
#include <iomanip>
#include <limits>
#include <numeric>
#include <random>
#include <stdexcept>

namespace hawkeslob {
namespace {

double clamp(double value, double low, double high) {
    return std::max(low, std::min(high, value));
}

double addIndependentNoise(std::mt19937_64& rng, double scale) {
    std::normal_distribution<double> normal(0.0, scale);
    return normal(rng);
}

ExecutionActionPlan makePlan(ExecutionAction action,
                             double quantity,
                             double aggressiveness,
                             double fillProbability,
                             double costBps,
                             double adverseSelection,
                             double risk,
                             double confidence) {
    return {action, quantity, clamp(aggressiveness, 0.0, 1.0),
            clamp(fillProbability, 0.0, 1.0),
            costBps,
            clamp(adverseSelection, 0.0, 1.0),
            std::max(0.0, risk),
            clamp(confidence, 0.0, 1.0)};
}

double actionBaseFill(ExecutionAction action) {
    switch (action) {
        case ExecutionAction::PassiveBest: return 0.56;
        case ExecutionAction::PassiveOneTick: return 0.38;
        case ExecutionAction::AggressiveLimit: return 0.78;
        case ExecutionAction::Market: return 0.99;
        case ExecutionAction::Delay: return 0.05;
        case ExecutionAction::CancelReplace: return 0.48;
    }
    return 0.0;
}

double actionCost(ExecutionAction action) {
    switch (action) {
        case ExecutionAction::PassiveBest: return 1.2;
        case ExecutionAction::PassiveOneTick: return 2.0;
        case ExecutionAction::AggressiveLimit: return 3.8;
        case ExecutionAction::Market: return 7.5;
        case ExecutionAction::Delay: return 4.5;
        case ExecutionAction::CancelReplace: return 2.4;
    }
    return 0.0;
}

double actionImpact(ExecutionAction action) {
    switch (action) {
        case ExecutionAction::PassiveBest: return 0.3;
        case ExecutionAction::PassiveOneTick: return 0.15;
        case ExecutionAction::AggressiveLimit: return 1.2;
        case ExecutionAction::Market: return 2.4;
        case ExecutionAction::Delay: return 0.8;
        case ExecutionAction::CancelReplace: return 0.5;
    }
    return 0.0;
}

} // namespace

LiquidityPosterior predictLatentLiquidity(const LiquidityPosterior& prior,
                                          double dt) {
    if (dt < 0.0) {
        throw std::invalid_argument("Prediction timestep must be nonnegative");
    }
    LiquidityPosterior predicted = prior;
    const double decay = std::exp(-0.35 * dt);
    predicted.mean.replenishment *= decay;
    predicted.mean.resilience *= decay;
    predicted.variance.liquidity += dt * 0.002;
    predicted.variance.replenishment += dt * 0.003;
    predicted.variance.resilience += dt * 0.0025;
    predicted.variance.informedFlow += dt * 0.0015;
    return predicted;
}

LiquidityPosterior updateLatentLiquidity(const LiquidityPosterior& prior,
                                        const LatentObservation& observation,
                                        double dt) {
    LiquidityPosterior predicted = predictLatentLiquidity(prior, dt);
    const double depthSignal =
        clamp(observation.displayedDepth / 150.0, 0.0, 2.0);
    const double spreadSignal =
        clamp(1.0 - observation.spread / 5.0, -1.0, 1.0);
    const double cancellationSignal =
        clamp(1.0 - observation.cancellationRate, -1.0, 1.0);
    const double informedSignal =
        clamp(observation.largeOrderRatio * 0.7 +
              observation.queueImbalance * 0.15 +
              observation.priceJump * 0.15, 0.0, 1.0);

    predicted.mean.liquidity =
        clamp(predicted.mean.liquidity * 0.72 + depthSignal * 0.28, 0.0, 2.0);
    predicted.mean.replenishment =
        clamp(predicted.mean.replenishment * 0.68 +
              cancellationSignal * 0.32, 0.0, 2.0);
    predicted.mean.resilience =
        clamp(predicted.mean.resilience * 0.75 + spreadSignal * 0.25, 0.0, 2.0);
    predicted.mean.informedFlow =
        clamp(predicted.mean.informedFlow * 0.70 + informedSignal * 0.30, 0.0, 1.0);

    predicted.variance.liquidity *=
        clamp(0.72 + observation.cancellationRate * 0.15, 0.1, 0.95);
    predicted.variance.replenishment *=
        clamp(0.75 + observation.cancellationRate * 0.10, 0.1, 0.95);
    predicted.variance.resilience *=
        clamp(0.80 + std::abs(observation.spread - 1.0) * 0.05, 0.1, 0.95);
    predicted.variance.informedFlow *=
        clamp(0.78 + informedSignal * 0.12, 0.1, 0.95);
    return predicted;
}

std::vector<ExecutionAction> availableActions(const MarketDecisionState& state) {
    std::vector<ExecutionAction> actions = {
        ExecutionAction::PassiveBest,
        ExecutionAction::PassiveOneTick,
        ExecutionAction::AggressiveLimit,
        ExecutionAction::Market,
        ExecutionAction::Delay,
        ExecutionAction::CancelReplace
    };
    if (state.remainingQuantity <= 0.0) {
        return {};
    }
    if (state.spread <= 0.0) {
        actions.erase(std::remove(actions.begin(), actions.end(),
                                  ExecutionAction::Market),
                      actions.end());
    }
    return actions;
}

std::vector<CounterfactualOutcome> simulateCounterfactuals(
    const MarketDecisionState& state,
    const std::vector<ExecutionAction>& actions,
    std::size_t trajectories,
    std::uint64_t seed) {
    if (trajectories == 0) {
        throw std::invalid_argument("Counterfactual trajectory count is zero");
    }
    std::vector<CounterfactualOutcome> outcomes;
    outcomes.reserve(actions.size());
    for (ExecutionAction action : actions) {
        std::mt19937_64 rng(seed ^ (static_cast<std::uint64_t>(action) + 1));
        std::vector<double> fills;
        std::vector<double> costs;
        std::vector<double> impacts;
        std::vector<double> adverse;
        std::vector<double> completion;
        fills.reserve(trajectories);
        costs.reserve(trajectories);
        impacts.reserve(trajectories);
        adverse.reserve(trajectories);
        completion.reserve(trajectories);

        const double liquid = clamp(state.liquidity.mean.liquidity, 0.05, 2.0);
        const double informed = state.liquidity.mean.informedFlow;
        const double queueFactor =
            state.bidQueue + state.askQueue > 0.0
                ? clamp(state.askQueue / (state.bidQueue + state.askQueue),
                        0.0, 1.0)
                : 0.5;
        for (std::size_t sample = 0; sample < trajectories; ++sample) {
            const double fill = clamp(
                actionBaseFill(action) * liquid *
                    (1.0 - 0.35 * std::abs(queueFactor - 0.5)) +
                addIndependentNoise(rng, 0.03), 0.0, 1.0);
            const double sizePressure =
                state.remainingQuantity /
                std::max(1.0, state.bidQueue + state.askQueue);
            const double impact = actionImpact(action) *
                (1.0 + sizePressure) *
                (1.0 + addIndependentNoise(rng, 0.08));
            const double adverseValue = clamp(
                informed * (0.55 + actionImpact(action) * 0.12) +
                addIndependentNoise(rng, 0.02), 0.0, 1.0);
            const double cost = actionCost(action) + impact +
                (adverseValue * 2.5) +
                addIndependentNoise(rng, 0.7);
            const double completionTime =
                action == ExecutionAction::Market ? 0.01
                : action == ExecutionAction::Delay ? 1.0
                : 0.2 + (1.0 - fill) * state.horizon;
            fills.push_back(fill);
            costs.push_back(std::max(0.0, cost));
            impacts.push_back(std::max(0.0, impact));
            adverse.push_back(adverseValue);
            completion.push_back(completionTime);
        }
        auto average = [](const std::vector<double>& values) {
            return values.empty() ? 0.0
                : std::accumulate(values.begin(), values.end(), 0.0) /
                  static_cast<double>(values.size());
        };
        auto variance = [&average](const std::vector<double>& values) {
            if (values.size() < 2) return 0.0;
            const double mean = average(values);
            double sum = 0.0;
            for (double value : values) sum += (value - mean) * (value - mean);
            return sum / static_cast<double>(values.size() - 1);
        };
        outcomes.push_back({
            action,
            trajectories,
            average(fills),
            std::sqrt(variance(fills)),
            average(costs),
            std::sqrt(variance(costs)),
            average(impacts),
            average(adverse),
            average(completion)
        });
    }
    return outcomes;
}

ExecutionActionPlan twapDecision(const ExecutionRequest& request,
                                 double elapsed,
                                 std::uint64_t seed) {
    (void)seed;
    const double remainingFraction =
        clamp(request.horizon <= 0.0 ? 0.0
              : 1.0 - elapsed / request.horizon, 0.0, 1.0);
    const double quantity = remainingFraction > 0.0
        ? request.targetQuantity * clamp(request.maxParticipation, 0.01, 1.0)
          * 0.10
        : 0.0;
    return makePlan(ExecutionAction::PassiveBest,
                    quantity,
                    0.35,
                    0.55,
                    1.8,
                    0.20,
                    std::max(0.0, request.riskAversion) * quantity,
                    0.65);
}

ExecutionActionPlan beliefStateDecision(const ExecutionRequest& request,
                                       const LiquidityPosterior& posterior,
                                       double elapsed,
                                       std::uint64_t seed) {
    (void)seed;
    const double liquidity = clamp(posterior.mean.liquidity, 0.0, 2.0);
    const double informed = clamp(posterior.mean.informedFlow, 0.0, 1.0);
    const double liquidityUncertainty =
        std::sqrt(std::max(0.0, posterior.variance.liquidity));
    const double timeFraction = request.horizon > 0.0
        ? clamp(elapsed / request.horizon, 0.0, 1.0) : 1.0;
    const double participation =
        clamp(request.maxParticipation * (0.5 + liquidity * 0.25),
              0.01, request.maxParticipation);
    ExecutionAction action = ExecutionAction::PassiveBest;
    if (informed > 0.65 && liquidity < 0.7) {
        action = ExecutionAction::Delay;
    } else if (timeFraction > 0.82) {
        action = ExecutionAction::AggressiveLimit;
    } else if (liquidity < 0.55) {
        action = ExecutionAction::PassiveOneTick;
    } else if (liquidity > 1.25) {
        action = ExecutionAction::Market;
    }
    const double quantity = clamp(
        request.targetQuantity * participation *
        (action == ExecutionAction::Delay ? 0.0 : 0.10),
        0.0, request.targetQuantity);
    const double fill =
        actionBaseFill(action) * clamp(liquidity / 1.0, 0.25, 1.25);
    const double confidence =
        clamp(1.0 - liquidityUncertainty - informed * 0.15, 0.05, 0.95);
    return makePlan(action, quantity, liquidity > 1.0 ? 0.75 : 0.45,
                    fill, actionCost(action),
                    informed, quantity * request.riskAversion, confidence);
}

double adverseSelectionProbability(const LiquidityPosterior& posterior,
                                   const LatentObservation& observation) {
    const double informed = posterior.mean.informedFlow;
    const double imbalance = std::abs(observation.queueImbalance);
    const double jump = clamp(std::abs(observation.priceJump), 0.0, 1.0);
    const double cancellation = clamp(observation.cancellationRate, 0.0, 1.0);
    const double score =
        -1.2 + 2.2 * informed + 1.4 * imbalance +
        1.1 * jump + 0.8 * cancellation;
    return clamp(1.0 / (1.0 + std::exp(-score)), 0.0, 1.0);
}

ExecutionMetrics evaluateExecutionCosts(const std::vector<double>& costs,
                                        const std::vector<double>& fills,
                                        double remainingQuantity,
                                        double inventoryLimit,
                                        double alpha) {
    ExecutionMetrics metrics{};
    if (costs.empty()) return metrics;
    metrics.meanCostBps =
        std::accumulate(costs.begin(), costs.end(), 0.0) /
        static_cast<double>(costs.size());
    metrics.costVariance = 0.0;
    for (double cost : costs) {
        metrics.costVariance += (cost - metrics.meanCostBps) *
                                (cost - metrics.meanCostBps);
    }
    metrics.costVariance /= static_cast<double>(costs.size());
    std::vector<double> sorted = costs;
    std::sort(sorted.begin(), sorted.end());
    const double confidence =
        clamp(alpha, 0.0, 1.0);
    const std::size_t tailStart = confidence >= 1.0
        ? sorted.size() - 1
        : std::min(sorted.size() - 1,
                   static_cast<std::size_t>(
                       std::ceil(confidence * sorted.size())));
    double tailSum = 0.0;
    std::size_t tailCount = 0;
    for (std::size_t i = tailStart; i < sorted.size(); ++i) {
        tailSum += sorted[i];
        ++tailCount;
    }
    metrics.cvar = tailCount > 0
        ? tailSum / static_cast<double>(tailCount)
        : sorted.back();
    metrics.fillRatio =
        fills.empty() ? 0.0
                      : std::accumulate(fills.begin(), fills.end(), 0.0) /
                        static_cast<double>(fills.size());
    metrics.completionProbability = clamp(metrics.fillRatio, 0.0, 1.0);
    metrics.implementationShortfall = metrics.meanCostBps;
    metrics.inventoryExposure =
        clamp(std::abs(remainingQuantity) / std::max(1.0, inventoryLimit),
              0.0, 1.0);
    metrics.maximumAdverseExcursion =
        *std::max_element(costs.begin(), costs.end());
    return metrics;
}

RobustPolicyResult robustExecutionDecision(const ExecutionRequest& request,
                                           const LiquidityPosterior& posterior,
                                           const std::vector<double>& scenarioCostsBps,
                                           double alpha,
                                           double elapsed) {
    ExecutionActionPlan nominal =
        beliefStateDecision(request, posterior, elapsed, 0);
    std::vector<double> costs = scenarioCostsBps;
    if (costs.empty()) {
        costs = {nominal.expectedCostBps,
                 nominal.expectedCostBps * 1.25,
                 nominal.expectedCostBps * 1.75};
    }
    ExecutionMetrics metrics =
        evaluateExecutionCosts(costs, {}, request.targetQuantity,
                               request.inventoryLimit, alpha);
    const double worst = *std::max_element(costs.begin(), costs.end());
    if (worst > nominal.expectedCostBps * 1.4 &&
        nominal.action != ExecutionAction::Delay) {
        nominal.action = ExecutionAction::PassiveOneTick;
        nominal.aggressiveness *= 0.65;
        nominal.quantity *= 0.75;
    }
    return {nominal, worst, metrics.cvar};
}

DiscreteControlPolicy solveDiscreteExecutionDP(const ExecutionRequest& request,
                                               std::size_t quantitySteps,
                                               std::size_t horizonSteps,
                                               double participationCostBps) {
    if (quantitySteps == 0 || horizonSteps == 0) {
        throw std::invalid_argument("Dynamic-programming grids must be nonempty");
    }
    if (request.targetQuantity < 0.0 || request.horizon < 0.0) {
        throw std::invalid_argument("Execution request is negative");
    }
    std::vector<double> quantityGrid(quantitySteps + 1);
    for (std::size_t i = 0; i <= quantitySteps; ++i) {
        quantityGrid[i] = request.targetQuantity *
            static_cast<double>(i) / static_cast<double>(quantitySteps);
    }
    std::vector<std::vector<double>> value(
        horizonSteps + 1,
        std::vector<double>(quantitySteps + 1,
                            std::numeric_limits<double>::infinity()));
    value[horizonSteps][0] = 0.0;
    for (std::size_t remainingQuantity = 1;
         remainingQuantity <= quantitySteps;
         ++remainingQuantity) {
        value[horizonSteps][remainingQuantity] =
            1e6 + remainingQuantity * participationCostBps;
    }

    for (std::size_t step = horizonSteps; step-- > 0;) {
        const double timeFraction =
            static_cast<double>(step) /
            static_cast<double>(horizonSteps);
        for (std::size_t remainingQuantity = 0;
             remainingQuantity <= quantitySteps;
             ++remainingQuantity) {
            if (remainingQuantity == 0) {
                value[step][remainingQuantity] = 0.0;
                continue;
            }
            const double remaining = quantityGrid[remainingQuantity];
            const double maxShares = std::max(
                1.0,
                remaining * clamp(request.maxParticipation, 0.01, 1.0));
            double best = std::numeric_limits<double>::infinity();
            for (std::size_t actionQuantity = 0;
                 actionQuantity <= remainingQuantity;
                 ++actionQuantity) {
                if (static_cast<double>(actionQuantity) *
                        quantityGrid.back() /
                        static_cast<double>(quantitySteps) > maxShares &&
                    actionQuantity != 0) {
                    continue;
                }
                const std::size_t nextQuantity =
                    remainingQuantity - actionQuantity;
                const double executed =
                    quantityGrid[actionQuantity];
                const double remainingFraction =
                    static_cast<double>(remainingQuantity) /
                    static_cast<double>(quantitySteps);
                const double urgency =
                    1.0 - timeFraction;
                const double passiveCost =
                    participationCostBps *
                    (1.0 + remainingFraction * urgency);
                const double impactCost =
                    actionQuantity == 0
                        ? 0.25 * remainingFraction
                        : participationCostBps * 0.002 *
                          executed * executed;
                const double inventoryPenalty =
                    request.riskAversion *
                    quantityGrid[nextQuantity] *
                    quantityGrid[nextQuantity];
                const double candidate =
                    passiveCost + impactCost + inventoryPenalty +
                    value[step + 1][nextQuantity];
                best = std::min(best, candidate);
            }
            value[step][remainingQuantity] = best;
        }
    }
    return {quantityGrid, value[0]};
}

DecisionResponse recommendDecision(const DecisionRequest& request,
                                   std::uint64_t seed) {
    LatentObservation observation{
        request.state.bidQueue + request.state.askQueue,
        request.state.spread,
        std::abs(request.state.bidQueue - request.state.askQueue) /
            std::max(1.0, request.state.bidQueue + request.state.askQueue),
        request.state.remainingQuantity /
            std::max(1.0, request.state.bidQueue + request.state.askQueue),
        0.25,
        0.10
    };
    LiquidityPosterior posterior = updateLatentLiquidity(
        request.state.liquidity, observation, 1.0);
    ExecutionActionPlan plan =
        beliefStateDecision(request.execution, posterior, 0.0, seed);
    const std::vector<ExecutionAction> actions =
        availableActions(request.state);
    const std::vector<CounterfactualOutcome> alternatives =
        simulateCounterfactuals(request.state, actions, 100, seed);
    std::vector<std::string> rejected;
    for (ExecutionAction action : actions) {
        if (action == ExecutionAction::Market &&
            request.execution.maxParticipation < 0.5) {
            rejected.push_back("market order exceeds participation limit");
        }
    }
    return {plan, posterior.mean, posterior.variance,
            alternatives, rejected};
}

bool generateDecisionDataset(const std::string& path,
                             std::uint64_t decisionCount,
                             std::uint64_t trajectoriesPerAction,
                             std::uint64_t seed) {
    if (decisionCount == 0) return false;
    std::ofstream output(path);
    if (!output) return false;
    output << "decision_id,simulation_id,timestamp,bid_queue,ask_queue,"
              "spread,remaining_quantity,hidden_liquidity,"
              "posterior_variance,selected_action,fill_probability,"
              "expected_cost_bps,realized_cost_bps\n";
    std::mt19937_64 rng(seed);
    std::uniform_real_distribution<double> depth(20.0, 250.0);
    std::uniform_real_distribution<double> spread(0.01, 4.0);
    std::uniform_real_distribution<double> quantity(10.0, 500.0);
    std::uniform_real_distribution<double> probability(0.0, 1.0);
    for (std::uint64_t decision = 0; decision < decisionCount; ++decision) {
        const double bid = depth(rng);
        const double ask = depth(rng);
        const double hidden = clamp(
            (bid + ask) / 250.0 + probability(rng) * 0.15, 0.0, 2.0);
        const double remaining = quantity(rng);
        LiquidityPosterior posterior{
            {hidden, 0.5, 0.8, probability(rng)},
            {0.05, 0.08, 0.07, 0.04}
        };
        MarketDecisionState state{
            bid, ask, 100.0, spread(rng),
            remaining, 0.0, 300.0, posterior
        };
        const std::vector<ExecutionAction> actions =
            availableActions(state);
        const std::vector<CounterfactualOutcome> outcomes =
            simulateCounterfactuals(state, actions,
                                    trajectoriesPerAction,
                                    seed ^ (decision + 1));
        if (outcomes.empty()) continue;
        const CounterfactualOutcome& selectedOutcome = *std::max_element(
            outcomes.begin(), outcomes.end(),
            [](const CounterfactualOutcome& a,
               const CounterfactualOutcome& b) {
                return a.meanFillProbability / std::max(1.0, a.meanImplementationShortfall)
                     < b.meanFillProbability / std::max(1.0, b.meanImplementationShortfall);
            });
        output << std::setprecision(12)
               << decision << ',' << decision / 1000 << ',' << decision << ','
               << bid << ',' << ask << ',' << state.spread << ','
               << remaining << ',' << hidden << ','
               << posterior.variance.liquidity << ','
               << static_cast<int>(selectedOutcome.action) << ','
               << selectedOutcome.meanFillProbability << ','
               << selectedOutcome.meanImplementationShortfall << ','
               << selectedOutcome.meanImplementationShortfall +
                  probability(rng) * 2.0 << '\n';
    }
    return true;
}

} // namespace hawkeslob
