#include "hawkeslob/Inference.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <random>
#include <stdexcept>

namespace hawkeslob {

namespace {

HawkesModel modelFromParameters(const std::vector<double>& parameters,
                                std::size_t dimension) {
    if (parameters.size() < dimension + 3 * dimension * dimension) {
        throw std::invalid_argument("Parameter vector is incomplete");
    }
    HawkesModel model(dimension);
    for (std::size_t i = 0; i < dimension; ++i) {
        model.mu[i] = parameters[i];
    }
    std::size_t offset = dimension;
    for (std::size_t i = 0; i < dimension; ++i) {
        for (std::size_t j = 0; j < dimension; ++j) {
            const double alpha = parameters[offset++];
            const double beta = parameters[offset++];
            const double active = parameters[offset++];
            if (active > 0.5 && alpha > 0.0 && beta > 0.0) {
                model.exponential.push_back({j, i, alpha, beta});
            }
        }
    }
    return model;
}

} // namespace

double exponentialLogLikelihood(const HawkesModel& model,
                                const std::vector<Event>& events,
                                double horizon) {
    if (horizon < 0.0) {
        throw std::invalid_argument("Negative observation horizon");
    }
    if (spectralRadius(integratedExcitationMatrix(model)) >= 1.0) {
        throw std::runtime_error("Likelihood requires a subcritical model");
    }
    double logLikelihood = 0.0;
    double lastEventTime = 0.0;
    bool firstEvent = true;
    for (const Event& event : events) {
        if (event.time < 0.0 || event.time > horizon) {
            throw std::invalid_argument("Event outside observation horizon");
        }
        if (!firstEvent && event.time < lastEventTime) {
            throw std::invalid_argument("Event history must be chronological");
        }
        firstEvent = false;
        lastEventTime = event.time;
        if (event.channel >= model.dimension) {
            throw std::out_of_range("Event channel out of range");
        }
        const double lambda = intensity(model, events, event.time, event.channel);
        if (lambda <= 0.0) {
            return -std::numeric_limits<double>::infinity();
        }
        logLikelihood += std::log(lambda);
    }
    for (std::size_t channel = 0; channel < model.dimension; ++channel) {
        double integral = model.mu[channel] * horizon;
        for (const Event& event : events) {
            if (event.time >= horizon) {
                continue;
            }
            for (const auto& term : model.exponential) {
                if (term.target == channel && term.source == event.channel) {
                    integral += term.alpha / term.beta *
                        (-std::expm1(-term.beta * (horizon - event.time)));
                }
            }
        }
        logLikelihood -= integral;
    }
    return logLikelihood;
}

double exponentialLogLikelihoodParameters(const std::vector<double>& parameters,
                                           std::size_t dimension,
                                           const std::vector<Event>& events,
                                           double horizon) {
    try {
        const HawkesModel model = modelFromParameters(parameters, dimension);
        return exponentialLogLikelihood(model, events, horizon);
    } catch (...) {
        return -std::numeric_limits<double>::infinity();
    }
}

std::vector<double> finiteDifferenceGradient(const HawkesModel& model,
                                             const std::vector<double>& parameters,
                                             const std::vector<Event>& events,
                                             double horizon,
                                             double step) {
    std::vector<double> gradient(parameters.size(), 0.0);
    for (std::size_t i = 0; i < parameters.size(); ++i) {
        std::vector<double> plus = parameters;
        std::vector<double> minus = parameters;
        plus[i] += step;
        minus[i] -= step;
        const double fplus = exponentialLogLikelihoodParameters(
            plus, model.dimension, events, horizon);
        const double fminus = exponentialLogLikelihoodParameters(
            minus, model.dimension, events, horizon);
        gradient[i] = (fplus - fminus) / (2.0 * step);
    }
    return gradient;
}

std::vector<double> projectedGradientFit(const std::vector<double>& initial,
                                         std::size_t dimension,
                                         const std::vector<Event>& events,
                                         double horizon,
                                         std::size_t iterations,
                                         double stepSize) {
    std::vector<double> parameters = initial;
    for (double& value : parameters) {
        value = std::max(1e-8, value);
    }
    for (std::size_t iteration = 0; iteration < iterations; ++iteration) {
        HawkesModel model = modelFromParameters(parameters, dimension);
        const std::vector<double> gradient =
            finiteDifferenceGradient(model, parameters, events, horizon);
        for (std::size_t i = 0; i < parameters.size(); ++i) {
            parameters[i] += stepSize * gradient[i];
            parameters[i] = std::max(1e-8, parameters[i]);
        }
        model = modelFromParameters(parameters, dimension);
        if (spectralRadius(integratedExcitationMatrix(model)) >= 0.995) {
            for (std::size_t i = 0; i < parameters.size(); ++i) {
                parameters[i] = initial[i] +
                    0.5 * (parameters[i] - initial[i]);
            }
        }
    }
    return parameters;
}

double aic(double logLikelihood, std::size_t parameterCount) {
    return 2.0 * static_cast<double>(parameterCount) - 2.0 * logLikelihood;
}

double bic(double logLikelihood, std::size_t parameterCount,
           std::size_t observationCount) {
    return static_cast<double>(parameterCount) *
           std::log(static_cast<double>(observationCount)) -
           2.0 * logLikelihood;
}

ResidualStatistics timeRescaling(const HawkesModel& model,
                                 const std::vector<Event>& events,
                                 double horizon) {
    std::vector<double> residuals;
    std::vector<double> previous(model.dimension, 0.0);
    double lastEventTime = -1.0;
    for (const Event& event : events) {
        if (event.channel >= model.dimension) {
            throw std::out_of_range("Event channel out of range");
        }
        if (!std::isfinite(event.time) || event.time < 0.0 ||
            event.time > horizon) {
            throw std::invalid_argument("Events must be chronological and within the horizon");
        }
        if (event.time < lastEventTime) {
            throw std::invalid_argument("Event history must be chronological");
        }
        lastEventTime = event.time;
        double integral = model.mu[event.channel] *
                          (event.time - previous[event.channel]);
        for (const Event& prior : events) {
            if (prior.time >= event.time) break;
            for (const auto& term : model.exponential) {
                if (term.target == event.channel &&
                    term.source == prior.channel) {
                    const double a = std::max(previous[event.channel], prior.time);
                    integral += term.alpha / term.beta *
                        (std::exp(-term.beta * (a - prior.time)) -
                         std::exp(-term.beta * (event.time - prior.time)));
                }
            }
        }
        residuals.push_back(std::max(0.0, integral));
        previous[event.channel] = event.time;
    }
    if (residuals.empty()) {
        return {0.0, 0.0, 0.0};
    }
    std::sort(residuals.begin(), residuals.end());
    double sum = 0.0;
    for (double value : residuals) {
        sum += value;
    }
    const double mean = sum / residuals.size();
    double variance = 0.0;
    for (double value : residuals) {
        variance += (value - mean) * (value - mean);
    }
    variance /= residuals.size();
    double ks = 0.0;
    for (std::size_t i = 0; i < residuals.size(); ++i) {
        const double empirical = (i + 1.0) / residuals.size();
        const double theoretical = 1.0 - std::exp(-residuals[i]);
        ks = std::max(ks, std::abs(empirical - theoretical));
    }
    (void)horizon;
    return {mean, variance, ks};
}

std::vector<double> bootstrapParameterCovariance(
    const std::vector<double>& parameters,
    std::size_t dimension,
    const std::vector<Event>& events,
    double horizon,
    std::size_t samples,
    std::uint64_t seed) {
    if (events.empty()) {
        return parameters;
    }
    std::mt19937_64 rng(seed);
    std::uniform_int_distribution<std::size_t> choose(0, events.size() - 1);
    std::vector<double> covariance(parameters.size(), 0.0);
    for (std::size_t sample = 0; sample < samples; ++sample) {
        std::vector<Event> bootstrap;
        bootstrap.reserve(events.size());
        for (std::size_t i = 0; i < events.size(); ++i) {
            bootstrap.push_back(events[choose(rng)]);
        }
        const std::vector<double> fitted =
            projectedGradientFit(parameters, dimension, bootstrap, horizon,
                                 30, 0.005);
        for (std::size_t i = 0; i < parameters.size(); ++i) {
            covariance[i] += (fitted[i] - parameters[i]) *
                             (fitted[i] - parameters[i]);
        }
    }
    for (double& value : covariance) {
        value /= std::max<std::size_t>(1, samples);
    }
    return covariance;
}

} // namespace hawkeslob
