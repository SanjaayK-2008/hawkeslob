#include "hawkeslob/CoupledSystem.hpp"

#include <algorithm>
#include <cmath>
#include <numeric>
#include <random>
#include <stdexcept>

namespace hawkeslob {

MarkedHawkesModel::MarkedHawkesModel(std::size_t dimension)
    : base(dimension), markElasticity(1.0) {}

double markedIntensity(const MarkedHawkesModel& model,
                       const std::vector<MarkedEvent>& history,
                       double time,
                       std::size_t channel) {
    if (channel >= model.base.dimension) {
        throw std::out_of_range("Channel index out of range");
    }
    double value = model.base.mu[channel];
    for (const MarkedEvent& event : history) {
        if (event.time > time) {
            break;
        }
        const double age = time - event.time;
        const double markFactor =
            1.0 + model.markElasticity * std::log1p(std::max(0.0, event.mark));
        for (const auto& term : model.base.exponential) {
            if (term.target == channel && term.source == event.channel) {
                value += markFactor * term.alpha *
                         std::exp(-term.beta * age);
            }
        }
    }
    return std::max(0.0, value);
}

double stateDependentIntensity(const HawkesModel& model,
                               const CoupledState& state,
                               const std::vector<MarkedEvent>& history,
                               double time,
                               std::size_t channel,
                               double queueScale) {
    std::vector<Event> unmarkedHistory;
    unmarkedHistory.reserve(history.size());
    for (const MarkedEvent& marked : history) {
        unmarkedHistory.push_back({marked.time, marked.channel});
    }
    double value = intensity(model, unmarkedHistory, time, channel);
    const double imbalance =
        (state.bidQueue + state.askQueue > 0.0)
            ? (state.bidQueue - state.askQueue) /
              (state.bidQueue + state.askQueue)
            : 0.0;
    if (channel == 0) {
        value *= 1.0 + queueScale * std::max(-imbalance, 0.0);
    } else if (channel == 1) {
        value *= 1.0 + queueScale * std::max(imbalance, 0.0);
    } else if (channel == 4) {
        value *= 1.0 + queueScale * std::max(-imbalance, 0.0);
    } else if (channel == 5) {
        value *= 1.0 + queueScale * std::max(imbalance, 0.0);
    }
    return std::max(0.0, value);
}

ImpactResult estimateImpact(const std::vector<double>& preEventPrices,
                            const std::vector<double>& postEventPrices,
                            double baseline) {
    if (preEventPrices.empty() || postEventPrices.empty()) {
        throw std::invalid_argument("Impact samples cannot be empty");
    }
    double preMean = 0.0;
    double postMean = 0.0;
    for (double value : preEventPrices) preMean += value;
    for (double value : postEventPrices) postMean += value;
    preMean /= preEventPrices.size();
    postMean /= postEventPrices.size();
    const std::size_t split = postEventPrices.size() / 2;
    double immediate = 0.0;
    double permanent = 0.0;
    for (std::size_t i = 0; i < split; ++i) {
        immediate += postEventPrices[i] - baseline;
    }
    immediate /= std::max<std::size_t>(1, split);
    for (std::size_t i = split; i < postEventPrices.size(); ++i) {
        permanent += postEventPrices[i] - baseline;
    }
    permanent /= std::max<std::size_t>(1, postEventPrices.size() - split);
    const double transient = postMean - preMean - permanent;
    return {immediate, transient, permanent};
}

std::vector<CoupledEvent> simulateCoupledSystem(
    const HawkesModel& model,
    double horizon,
    std::uint64_t seed,
    double initialBidQueue,
    double initialAskQueue,
    double tick,
    double queueSensitivity,
    double priceImpact) {
    if (horizon <= 0.0 || tick <= 0.0) {
        throw std::invalid_argument("Invalid coupled-system horizon or tick");
    }
    if (spectralRadius(integratedExcitationMatrix(model)) >= 1.0) {
        throw std::runtime_error("Coupled system requires subcritical Hawkes flow");
    }
    std::mt19937_64 rng(seed);
    std::vector<MarkedEvent> history;
    std::vector<CoupledEvent> result;
    CoupledState state{initialBidQueue, initialAskQueue, 100.0};
    double time = 0.0;
    std::uniform_real_distribution<double> uniform(0.0, 1.0);
    while (time < horizon) {
        std::vector<double> lambda(model.dimension, 0.0);
        for (std::size_t channel = 0; channel < model.dimension; ++channel) {
            lambda[channel] = stateDependentIntensity(
                model, state, history, time, channel, queueSensitivity);
        }
        const double total = std::accumulate(lambda.begin(), lambda.end(), 0.0);
        if (total <= 0.0) {
            break;
        }
        std::exponential_distribution<double> wait(total);
        time += wait(rng);
        if (time >= horizon) {
            break;
        }
        double choice = uniform(rng) * total;
        std::size_t channel = 0;
        for (; channel < model.dimension; ++channel) {
            if (choice <= lambda[channel]) {
                break;
            }
            choice -= lambda[channel];
        }
        channel = std::min(channel, model.dimension - 1);
        std::poisson_distribution<std::uint64_t> quantity(5);
        const double mark = std::max<std::uint64_t>(1, quantity(rng));
        MarkedEvent event{time, channel, mark};
        history.push_back(event);

        if (channel == 0) {
            state.askQueue = std::max(0.0, state.askQueue - mark);
            state.midPrice -= priceImpact * mark * tick;
        } else if (channel == 1) {
            state.bidQueue = std::max(0.0, state.bidQueue - mark);
            state.midPrice += priceImpact * mark * tick;
        } else if (channel == 2) {
            state.bidQueue += mark;
            state.midPrice += queueSensitivity * mark * tick;
        } else if (channel == 3) {
            state.askQueue += mark;
            state.midPrice -= queueSensitivity * mark * tick;
        } else if (channel == 4) {
            state.bidQueue = std::max(0.0, state.bidQueue - mark);
        } else if (channel == 5) {
            state.askQueue = std::max(0.0, state.askQueue - mark);
        }
        if (state.bidQueue == 0.0) {
            state.bidQueue += mark;
        }
        if (state.askQueue == 0.0) {
            state.askQueue += mark;
        }
        result.push_back({event, state});
    }
    return result;
}

ExperimentSummary summarizeExperiment(
    const std::vector<CoupledEvent>& events,
    double horizon) {
    if (horizon <= 0.0) {
        throw std::invalid_argument("Horizon must be positive");
    }
    if (events.empty()) {
        return {0.0, 0.0, 0.0, 0.0, 0.0, 0.0};
    }
    double meanPrice = 0.0;
    double meanBid = 0.0;
    double meanAsk = 0.0;
    double spread = 0.0;
    for (const CoupledEvent& event : events) {
        meanPrice += event.state.midPrice;
        meanBid += event.state.bidQueue;
        meanAsk += event.state.askQueue;
        spread += std::abs(event.state.bidQueue - event.state.askQueue);
    }
    const double count = static_cast<double>(events.size());
    meanPrice /= count;
    meanBid /= count;
    meanAsk /= count;
    spread /= count;
    double variance = 0.0;
    double previous = events.front().state.midPrice;
    for (std::size_t i = 1; i < events.size(); ++i) {
        const double change = events[i].state.midPrice - previous;
        variance += change * change;
        previous = events[i].state.midPrice;
    }
    return {count / horizon, meanPrice, variance,
            meanBid, meanAsk, spread};
}

} // namespace hawkeslob
