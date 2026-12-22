#pragma once

#include "hawkeslob/Hawkes.hpp"

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace hawkeslob {

struct CompensatedResidual {
    std::vector<double> residual;
    double mean;
    double variance;
    double ksDistance;
};

CompensatedResidual compensatedMartingaleResidual(
    const HawkesModel& model,
    const std::vector<Event>& events,
    double horizon,
    std::size_t channel);

struct GeneralizedIntensityModel {
    HawkesModel base = HawkesModel(1);
    std::vector<double> stateCoefficients;
    std::vector<double> latentCoefficients;
    double inhibitionScale = 0.0;
};

double generalizedIntensity(const GeneralizedIntensityModel& model,
                            const std::vector<Event>& history,
                            const std::vector<double>& marketState,
                            const std::vector<double>& latentState,
                            double time,
                            std::size_t channel);

struct JumpDiffusionState {
    double diffusion;
    double jumpSize;
};

struct JumpDiffusionPathPoint {
    double time;
    double value;
};

std::vector<JumpDiffusionPathPoint> simulateJumpDiffusion(
    double initialValue,
    double drift,
    double diffusion,
    double jumpRate,
    double jumpMean,
    double jumpStd,
    double horizon,
    std::uint64_t seed,
    std::size_t steps);

struct GeneratorResult {
    std::vector<std::vector<double>> generator;
    std::vector<double> stationaryDistribution;
};

GeneratorResult finiteStateGenerator(
    const std::vector<std::vector<double>>& transitionRates);

double expectedHittingTime(const std::vector<std::vector<double>>& generator,
                           std::size_t initialState,
                           std::size_t targetState);

struct KolmogorovResult {
    std::vector<double> time;
    std::vector<std::vector<double>> distributions;
};

KolmogorovResult forwardMasterEquation(
    const std::vector<std::vector<double>>& generator,
    const std::vector<double>& initialDistribution,
    double horizon,
    std::size_t steps);

struct LatentParticleFilter {
    std::vector<double> particles;
    std::vector<double> weights;
};

LatentParticleFilter particleFilterUpdate(
    const LatentParticleFilter& prior,
    double observation,
    double observationNoise,
    double processNoise,
    std::uint64_t seed);
double particleEffectiveSampleSize(const LatentParticleFilter& filter);
LatentParticleFilter particleFilterResample(
    const LatentParticleFilter& filter,
    std::uint64_t seed);

double particlePosteriorMean(const LatentParticleFilter& filter);
double particlePosteriorVariance(const LatentParticleFilter& filter);

struct PowerLawMemoryKernel {
    double coefficient;
    double epsilon;
    double exponent;
};

double powerLawMemory(const PowerLawMemoryKernel& kernel, double age);

struct RareEventEstimate {
    double probability;
    double relativeError;
    std::size_t samples;
};

RareEventEstimate estimateQueueDepletion(
    std::size_t initialLevel,
    std::size_t depletionLevel,
    double arrivalRate,
    double departureRate,
    double horizon,
    std::size_t samples,
    std::uint64_t seed);

struct HjbResult {
    std::vector<double> grid;
    std::vector<double> value;
    std::vector<double> policy;
};

HjbResult solveFiniteInventoryHjb(double initialInventory,
                                  double maxInventory,
                                  double horizon,
                                  double riskAversion,
                                  double terminalPenalty,
                                  std::size_t inventorySteps,
                                  std::size_t timeSteps);

struct MeanFieldProvider {
    double inventory;
    double quoteOffset;
};

std::vector<MeanFieldProvider> meanFieldLiquidityEquilibrium(
    std::size_t providerCount,
    double aggregateLiquidity,
    double competition,
    std::size_t iterations);

double shannonEntropy(const std::vector<double>& distribution);
double kullbackLeiblerDivergence(const std::vector<double>& p,
                                 const std::vector<double>& q);
double mutualInformation(const std::vector<std::vector<double>>& joint);
double transferEntropy(const std::vector<double>& source,
                       const std::vector<double>& target,
                       std::size_t lag);

double finiteDifferenceSensitivity(const std::vector<double>& base,
                                   const std::vector<double>& perturbed,
                                   double parameterStep);

struct RobustLossResult {
    double nominal;
    double worstCase;
    double conditionalValueAtRisk;
};

RobustLossResult robustLoss(const std::vector<double>& scenarioLosses,
                            double ambiguityRadius,
                            double alpha);

double wasserstein1d(const std::vector<double>& left,
                     const std::vector<double>& right);

struct NumericalVerification {
    std::size_t iterations;
    double absoluteError;
    double relativeError;
    bool converged;
};

NumericalVerification verifyPowerLawIntegral(
    const PowerLawMemoryKernel& kernel,
    double lower,
    double upper,
    std::size_t intervals);

struct ResearchGap {
    std::string intersection;
    std::string hypothesis;
    std::string status;
};

std::vector<ResearchGap> researchDiscoveryCatalog();

} // namespace hawkeslob
