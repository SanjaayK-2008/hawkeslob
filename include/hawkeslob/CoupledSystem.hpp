#pragma once

#include "hawkeslob/Hawkes.hpp"

#include <cstddef>
#include <cstdint>
#include <vector>

namespace hawkeslob {

struct MarkedEvent {
    double time;
    std::size_t channel;
    double mark;
};

struct MarkedHawkesModel {
    HawkesModel base;
    double markElasticity;

    explicit MarkedHawkesModel(std::size_t dimension);
};

double markedIntensity(const MarkedHawkesModel& model,
                       const std::vector<MarkedEvent>& history,
                       double time,
                       std::size_t channel);

struct CoupledState {
    double bidQueue;
    double askQueue;
    double midPrice;
};

double stateDependentIntensity(const HawkesModel& model,
                               const CoupledState& state,
                               const std::vector<MarkedEvent>& history,
                               double time,
                               std::size_t channel,
                               double queueScale = 0.05);

struct ImpactResult {
    double immediate;
    double transient;
    double permanent;
};

ImpactResult estimateImpact(const std::vector<double>& preEventPrices,
                            const std::vector<double>& postEventPrices,
                            double baseline);

struct CoupledEvent {
    MarkedEvent order;
    CoupledState state;
};

std::vector<CoupledEvent> simulateCoupledSystem(
    const HawkesModel& model,
    double horizon,
    std::uint64_t seed,
    double initialBidQueue,
    double initialAskQueue,
    double tick,
    double queueSensitivity,
    double priceImpact);

struct ExperimentSummary {
    double eventRate;
    double meanMidPrice;
    double realizedVariance;
    double meanBidQueue;
    double meanAskQueue;
    double meanSpread;
};

ExperimentSummary summarizeExperiment(
    const std::vector<CoupledEvent>& events,
    double horizon);

} // namespace hawkeslob
