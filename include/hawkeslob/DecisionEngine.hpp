#pragma once

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace hawkeslob {

struct LatentLiquidityState {
    double liquidity;
    double replenishment;
    double resilience;
    double informedFlow;
};

struct LatentObservation {
    double displayedDepth;
    double spread;
    double queueImbalance;
    double largeOrderRatio;
    double cancellationRate;
    double priceJump;
};

struct LiquidityPosterior {
    LatentLiquidityState mean;
    LatentLiquidityState variance;
};

LiquidityPosterior predictLatentLiquidity(const LiquidityPosterior& prior,
                                          double dt);

LiquidityPosterior updateLatentLiquidity(const LiquidityPosterior& prior,
                                        const LatentObservation& observation,
                                        double dt);

enum class ExecutionAction {
    PassiveBest,
    PassiveOneTick,
    AggressiveLimit,
    Market,
    Delay,
    CancelReplace
};

struct MarketDecisionState {
    double bidQueue;
    double askQueue;
    double midPrice;
    double spread;
    double remainingQuantity;
    double inventory;
    double horizon;
    LiquidityPosterior liquidity;
};

struct CounterfactualOutcome {
    ExecutionAction action;
    std::uint64_t trajectoryCount;
    double meanFillProbability;
    double fillProbabilityStd;
    double meanImplementationShortfall;
    double shortfallStd;
    double meanMarketImpact;
    double meanAdverseSelection;
    double meanCompletionTime;
};

std::vector<ExecutionAction> availableActions(const MarketDecisionState& state);

std::vector<CounterfactualOutcome> simulateCounterfactuals(
    const MarketDecisionState& state,
    const std::vector<ExecutionAction>& actions,
    std::size_t trajectories,
    std::uint64_t seed);

struct ExecutionRequest {
    double targetQuantity;
    double horizon;
    double initialPrice;
    double bidQueue;
    double askQueue;
    double spread;
    double inventoryLimit;
    double maxParticipation;
    double riskAversion;
};

struct ExecutionActionPlan {
    ExecutionAction action;
    double quantity;
    double aggressiveness;
    double estimatedFillProbability;
    double expectedCostBps;
    double adverseSelectionProbability;
    double riskEstimate;
    double confidence;
};

ExecutionActionPlan twapDecision(const ExecutionRequest& request,
                                 double elapsed,
                                 std::uint64_t seed);

ExecutionActionPlan beliefStateDecision(const ExecutionRequest& request,
                                       const LiquidityPosterior& posterior,
                                       double elapsed,
                                       std::uint64_t seed);

double adverseSelectionProbability(const LiquidityPosterior& posterior,
                                   const LatentObservation& observation);

struct RobustPolicyResult {
    ExecutionActionPlan plan;
    double worstCaseCostBps;
    double conditionalValueAtRisk;
};

RobustPolicyResult robustExecutionDecision(const ExecutionRequest& request,
                                           const LiquidityPosterior& posterior,
                                           const std::vector<double>& scenarioCostsBps,
                                           double alpha,
                                           double elapsed);

struct DiscreteControlPolicy {
    std::vector<double> quantityGrid;
    std::vector<double> valueAtRemainingQuantity;
};

DiscreteControlPolicy solveDiscreteExecutionDP(const ExecutionRequest& request,
                                               std::size_t quantitySteps,
                                               std::size_t horizonSteps,
                                               double participationCostBps);

struct ExecutionMetrics {
    double implementationShortfall;
    double fillRatio;
    double completionProbability;
    double meanCostBps;
    double costVariance;
    double cvar;
    double inventoryExposure;
    double maximumAdverseExcursion;
};

ExecutionMetrics evaluateExecutionCosts(const std::vector<double>& costs,
                                       const std::vector<double>& fills,
                                       double remainingQuantity,
                                       double inventoryLimit,
                                       double alpha);

struct DecisionRequest {
    MarketDecisionState state;
    ExecutionRequest execution;
};

struct DecisionResponse {
    ExecutionActionPlan recommendation;
    LatentLiquidityState latentMean;
    LatentLiquidityState latentVariance;
    std::vector<CounterfactualOutcome> alternatives;
    std::vector<std::string> rejectedActions;
};

DecisionResponse recommendDecision(const DecisionRequest& request,
                                   std::uint64_t seed);

struct DatasetRow {
    std::uint64_t decisionId;
    std::uint64_t simulationId;
    double timestamp;
    double bidQueue;
    double askQueue;
    double spread;
    double remainingQuantity;
    double hiddenLiquidity;
    double posteriorVariance;
    double selectedAction;
    double fillProbability;
    double expectedCostBps;
    double realizedCostBps;
};

bool generateDecisionDataset(const std::string& path,
                             std::uint64_t decisionCount,
                             std::uint64_t trajectoriesPerAction,
                             std::uint64_t seed);

} // namespace hawkeslob
