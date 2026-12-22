#pragma once

#include <cstddef>
#include <random>
#include <vector>

namespace hawkeslob {

using Matrix = std::vector<std::vector<double>>;
using KernelRow = std::vector<std::vector<double>>;

struct ExponentialKernelTerm {
    std::size_t source;
    std::size_t target;
    double alpha;
    double beta;
};

struct PowerLawKernelTerm {
    std::size_t source;
    std::size_t target;
    double coefficient;
    double exponent;
    double epsilon;
};

struct HawkesModel {
    std::size_t dimension;
    std::vector<double> mu;
    std::vector<ExponentialKernelTerm> exponential;
    std::vector<PowerLawKernelTerm> powerLaw;

    explicit HawkesModel(std::size_t dimension);
};

struct Event {
    double time;
    std::size_t channel;
};

Matrix integratedExcitationMatrix(const HawkesModel& model);
double spectralRadius(const Matrix& matrix);
Matrix solveLinearSystem(Matrix a, std::vector<double> b);
std::vector<double> stationaryMean(const HawkesModel& model);

double intensity(const HawkesModel& model,
                const std::vector<Event>& history,
                double time,
                std::size_t channel);

std::vector<double> directIntensities(const HawkesModel& model,
                                      const std::vector<Event>& history,
                                      double time);

std::vector<double> recursiveIntensities(const HawkesModel& model,
                                          const std::vector<Event>& history,
                                          double time);

std::vector<Event> simulateOgata(const HawkesModel& model,
                                 double horizon,
                                 std::uint64_t seed,
                                 bool branchingReference = false);

std::vector<Event> simulateBranching(const HawkesModel& model,
                                     double horizon,
                                     std::uint64_t seed);

std::vector<Event> simulateDirectConvolution(const HawkesModel& model,
                                             double horizon,
                                             std::uint64_t seed);

struct CovarianceGrid {
    double dt;
    std::vector<double> time;
    std::vector<Matrix> covarianceDensity;
};

CovarianceGrid covarianceDensityGrid(const HawkesModel& model,
                                     double horizon,
                                     std::size_t intervals,
                                     std::size_t resolventOrders = 20);

double fanoFactor(const HawkesModel& model,
                  double horizon,
                  std::size_t channel);

} // namespace hawkeslob
