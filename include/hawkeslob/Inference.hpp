#pragma once

#include "hawkeslob/Hawkes.hpp"

#include <cstddef>
#include <vector>

namespace hawkeslob {

double exponentialLogLikelihood(const HawkesModel& model,
                                const std::vector<Event>& events,
                                double horizon);

std::vector<double> finiteDifferenceGradient(const HawkesModel& model,
                                             const std::vector<double>& parameters,
                                             const std::vector<Event>& events,
                                             double horizon,
                                             double step = 1e-6);

double exponentialLogLikelihoodParameters(const std::vector<double>& parameters,
                                           std::size_t dimension,
                                           const std::vector<Event>& events,
                                           double horizon);

std::vector<double> projectedGradientFit(const std::vector<double>& initial,
                                         std::size_t dimension,
                                         const std::vector<Event>& events,
                                         double horizon,
                                         std::size_t iterations = 1000,
                                         double stepSize = 0.01);

double aic(double logLikelihood, std::size_t parameterCount);
double bic(double logLikelihood, std::size_t parameterCount,
           std::size_t observationCount);

struct ResidualStatistics {
    double mean;
    double variance;
    double ksDistance;
};

ResidualStatistics timeRescaling(const HawkesModel& model,
                                 const std::vector<Event>& events,
                                 double horizon);

std::vector<double> bootstrapParameterCovariance(
    const std::vector<double>& parameters,
    std::size_t dimension,
    const std::vector<Event>& events,
    double horizon,
    std::size_t samples,
    std::uint64_t seed);

} // namespace hawkeslob
