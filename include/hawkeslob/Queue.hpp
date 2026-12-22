#pragma once

#include <cstddef>
#include <cstdint>
#include <vector>

namespace hawkeslob {

struct BirthDeathModel {
    std::vector<double> arrival;
    std::vector<double> departure;

    BirthDeathModel(std::size_t states, double arrivalRate, double departureRate);
};

double stationaryMass(const BirthDeathModel& model, std::size_t state);
std::vector<double> stationaryDistribution(const BirthDeathModel& model);
double depletionProbability(const BirthDeathModel& model,
                            std::size_t initialState,
                            double time);
double meanDepletionTime(const BirthDeathModel& model,
                         std::size_t initialState);

double queueSurvivalProbability(const BirthDeathModel& model,
                                std::size_t initialState,
                                double time);

struct CtmcStep {
    std::size_t state;
    double time;
};

std::vector<CtmcStep> simulateCtmc(const BirthDeathModel& model,
                                   std::size_t initialState,
                                   double horizon,
                                   std::uint64_t seed);

} // namespace hawkeslob
