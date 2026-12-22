#include "hawkeslob/Advanced.hpp"

#include <cmath>
#include <iostream>
#include <stdexcept>
#include <vector>

using namespace hawkeslob;

namespace {

void require(bool condition, const char* message) {
    if (!condition) {
        throw std::runtime_error(message);
    }
}

void testMartingaleAndGeneralizedIntensity() {
    HawkesModel model(1);
    model.mu = {0.8};
    model.exponential = {{0, 0, 0.2, 2.0}};
    const std::vector<Event> events = simulateOgata(model, 100.0, 77);
    const CompensatedResidual residual =
        compensatedMartingaleResidual(model, events, 100.0, 0);
    require(residual.residual.size() == events.size() + 1,
            "Compensator residual grid mismatch");

    GeneralizedIntensityModel generalized;
    generalized.base = model;
    generalized.stateCoefficients = {0.01};
    generalized.latentCoefficients = {0.02};
    const double lambda = generalizedIntensity(
        generalized, events, {10.0}, {1.0}, 100.0, 0);
    require(std::isfinite(lambda) && lambda >= 0.0,
            "Generalized intensity must be finite and nonnegative");
}

void testJumpKolmogorovFilteringAndRareEvents() {
    const std::vector<JumpDiffusionPathPoint> jump =
        simulateJumpDiffusion(100.0, 0.01, 0.2, 0.5, 0.0, 0.1,
                              1.0, 123, 200);
    require(jump.size() == 201, "Jump-diffusion path length mismatch");

    std::vector<std::vector<double>> rates = {
        {-1.0, 1.0},
        {0.5, -0.5}
    };
    const GeneratorResult generator = finiteStateGenerator(rates);
    require(generator.stationaryDistribution.size() == 2,
            "Generator stationary distribution mismatch");

    const KolmogorovResult forward =
        forwardMasterEquation(rates, {1.0, 0.0}, 1.0, 100);
    require(forward.distributions.back()[0] >= 0.0,
            "Forward equation produced invalid mass");

    LatentParticleFilter filter{{0.0, 1.0, -1.0}, {1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0}};
    const LatentParticleFilter updated =
        particleFilterUpdate(filter, 0.2, 0.1, 0.05, 42);
    require(std::isfinite(particlePosteriorVariance(updated)),
            "Particle filter variance must be finite");

    const RareEventEstimate estimate =
        estimateQueueDepletion(5, 0, 0.9, 1.0, 10.0, 20000, 99);
    require(estimate.probability >= 0.0 &&
            estimate.probability <= 1.0,
            "Rare-event probability out of range");
}

void testControlGamesInformationAndRobustness() {
    const HjbResult hjb = solveFiniteInventoryHjb(
        100.0, 100.0, 1.0, 0.1, 0.5, 21, 100);
    require(hjb.value.size() == 21 && hjb.policy.size() == 21,
            "HJB grid mismatch");

    const std::vector<MeanFieldProvider> providers =
        meanFieldLiquidityEquilibrium(10, 100.0, 0.1, 50);
    require(providers.size() == 10,
            "Mean-field provider count mismatch");

    require(std::isfinite(shannonEntropy({0.5, 0.5})),
            "Entropy must be finite");
    require(std::isfinite(kullbackLeiblerDivergence({0.5, 0.5}, {0.25, 0.75})),
            "KL divergence must be finite");

    const RobustLossResult robust =
        robustLoss({1.0, 2.0, 10.0}, 0.1, 0.95);
    require(robust.worstCase >= robust.nominal,
            "Worst-case loss should not improve nominal loss");

    require(wasserstein1d({0.0, 1.0}, {0.5, 1.5}) >= 0.0,
            "Wasserstein distance must be nonnegative");
}

void testNumericsAndDiscoveryCatalog() {
    PowerLawMemoryKernel kernel{1.0, 0.1, 2.0};
    const NumericalVerification verification =
        verifyPowerLawIntegral(kernel, 0.0, 10.0, 10000);
    require(verification.converged,
            "Power-law numerical verification should converge");
    const std::vector<ResearchGap> catalog = researchDiscoveryCatalog();
    require(catalog.size() >= 10,
            "Research discovery catalog is incomplete");
}

} // namespace

int main() {
    try {
        testMartingaleAndGeneralizedIntensity();
        testJumpKolmogorovFilteringAndRareEvents();
        testControlGamesInformationAndRobustness();
        testNumericsAndDiscoveryCatalog();
        std::cout << "Advanced mathematical tests passed\n";
        return 0;
    } catch (const std::exception& error) {
        std::cerr << "Advanced test failed: " << error.what() << '\n';
        return 1;
    }
}
