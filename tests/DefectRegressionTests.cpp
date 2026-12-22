#include "hawkeslob/Advanced.hpp"
#include "hawkeslob/Experiments.hpp"
#include "hawkeslob/Hawkes.hpp"
#include "hawkeslob/Inference.hpp"
#include "hawkeslob/MatchingEngine.hpp"

#include <cmath>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <vector>

using namespace hawkeslob;

namespace {

void require(bool condition, const char* message) {
    if (!condition) throw std::runtime_error(message);
}

void testLikelihoodAndPreEventIntensity() {
    HawkesModel model(1);
    model.mu = {0.5};
    model.exponential = {{0, 0, 0.4, 2.0}};
    std::vector<Event> events = {{1.0, 0}};

    const double atEvent = intensity(model, events, 1.0, 0);
    require(std::abs(atEvent - 0.5) < 1e-12,
            "Pre-event intensity must exclude the simultaneous event");

    const double ll = exponentialLogLikelihood(model, events, 2.0);
    const double compensation =
        0.5 * 2.0 + (0.4 / 2.0) *
        (1.0 - std::exp(-2.0 * (2.0 - 1.0)));
    const double reference = std::log(0.5) - compensation;
    require(std::abs(ll - reference) < 1e-10,
            "Likelihood compensator is inconsistent with the closed-form reference");
}

void testTimeRescalingCompensatorAndMultivariate() {
    HawkesModel model(2);
    model.mu = {0.4, 0.6};
    model.exponential = {{0, 1, 0.3, 2.0}, {1, 0, 0.2, 1.5}};
    std::vector<Event> events = {{0.5, 0}, {1.0, 1}, {1.5, 0}};

    ResidualStatistics residual = timeRescaling(model, events, 2.0);
    require(std::isfinite(residual.mean) &&
            std::isfinite(residual.variance) &&
            residual.ksDistance >= 0.0,
            "Time-rescaling residual statistics must be finite");

    Matrix g = integratedExcitationMatrix(model);
    require(std::abs(g[1][0] - 0.15) < 1e-12 &&
            std::abs(g[0][1] - 0.2 / 1.5) < 1e-12,
            "Multivariate compensator matrix has wrong source-target indexing");
}

void testSimultaneousEventsAndTieBreaking() {
    std::vector<Event> events = {{1.0, 2}, {1.0, 0}, {1.0, 1}};
    HawkesModel model(3);
    model.mu = {0.1, 0.1, 0.1};
    for (std::size_t i = 0; i < 3; ++i) {
        require(intensity(model, events, 1.0, i) >= 0.0,
                "Simultaneous event intensity must remain valid");
    }
    MatchingEngine engine;
    const std::uint64_t first = engine.submitLimit(Side::Bid, 100.0, 4, 1.0);
    const std::uint64_t second = engine.submitLimit(Side::Bid, 100.0, 3, 1.0);
    require(first + 1 == second, "Deterministic order IDs required");
    require(engine.queuePosition(first) == 0, "First arrival must retain FIFO priority");
    require(engine.queuePosition(second) == 4, "Second arrival must queue behind first");
}

void testMartingaleWassersteinAndTransferEntropy() {
    HawkesModel model(1);
    model.mu = {0.5};
    model.exponential = {{0, 0, 0.4, 2.0}};
    CompensatedResidual residual =
        compensatedMartingaleResidual(model, {{0.5, 0}, {1.0, 0}}, 2.0, 0);
    require(residual.residual.size() == 3,
            "Compensated martingale residual grid mismatch");
    require(std::abs(residual.residual.front()) < 1e-12,
            "Martingale residual must start at zero");

    const double w = wasserstein1d({0.0, 1.0}, {0.5, 1.5});
    require(std::abs(w - 0.5) < 1e-12,
            "Wasserstein closed-form reference mismatch");
    const double unequal =
        wasserstein1d({0.0, 10.0}, {0.0, 1.0, 2.0});
    require(std::isfinite(unequal) && unequal > 0.0,
            "Unequal empirical Wasserstein distance must be finite");

    const double te = transferEntropy({0.0, 1.0, 0.0, 1.0},
                                      {0.0, 1.0, 0.0, 1.0}, 1);
    const double independentReference = 0.0;
    require(std::abs(te - independentReference) < 0.15,
            "Transfer entropy differs from an independent binary reference");
}

void testRobustHjbMeanFieldAndParticleFilter() {
    RobustLossResult robust = robustLoss({1.0, 2.0, 10.0}, 0.1, 0.95);
    require(std::abs(robust.nominal - 13.0/3.0) < 1e-12 &&
            std::abs(robust.worstCase - 10.1) < 1e-12,
            "Robust worst-case must respect the l-infinity uncertainty set");

    HjbResult hjb =
        solveFiniteInventoryHjb(100.0, 100.0, 1.0, 0.1, 0.5, 21, 100);
    require(std::abs(hjb.grid.front() + 100.0) < 1e-12 &&
            std::abs(hjb.grid.back() - 100.0) < 1e-12,
            "HJB grid boundary conditions are wrong");
    for (double value : hjb.value) require(std::isfinite(value),
            "HJB value iteration produced a nonfinite value");

    const std::vector<MeanFieldProvider> providers =
        meanFieldLiquidityEquilibrium(10, 100.0, 0.1, 50);
    double inventory = 0.0;
    for (const MeanFieldProvider& provider : providers) {
        require(provider.inventory >= 0.0 &&
                provider.inventory <= 100.0,
                "Mean-field provider inventory violates bounds");
        inventory += provider.inventory;
    }
    require(inventory <= 100.0 + 1e-9,
            "Mean-field fixed point does not conserve aggregate liquidity");

    LatentParticleFilter prior{{-1.0, 0.0, 1.0}, {0.2, 0.5, 0.3}};
    LatentParticleFilter updated =
        particleFilterUpdate(prior, 0.2, 0.1, 0.05, 42);
    double weightSum = 0.0;
    for (double weight : updated.weights) {
        require(weight >= 0.0, "Particle weights must be nonnegative");
        weightSum += weight;
    }
    require(std::abs(weightSum - 1.0) < 1e-12,
            "Particle weights must normalize to one");
    const double ess = particleEffectiveSampleSize(updated);
    require(ess > 0.0 && ess <= updated.particles.size(),
            "Effective sample size is outside its valid range");
    LatentParticleFilter resampled =
        particleFilterResample(updated, 43);
    for (double weight : resampled.weights) {
        require(std::abs(weight - 1.0/3.0) < 1e-12,
                "Systematic resampling must produce uniform weights");
    }
}

void testMatchingEngineFullCorrectness() {
    MatchingEngine engine;
    const std::uint64_t bid1 = engine.submitLimit(Side::Bid, 99.0, 5, 1.0);
    const std::uint64_t bid2 = engine.submitLimit(Side::Bid, 100.0, 4, 2.0);
    const std::uint64_t bid3 = engine.submitLimit(Side::Bid, 100.0, 3, 3.0);
    require(engine.bestBid() == 100.0, "Best bid incorrect");
    require(engine.queuePosition(bid2) == 0 &&
            engine.queuePosition(bid3) == 4,
            "Price-time queue priority incorrect");

    const std::uint64_t ask1 = engine.submitLimit(Side::Ask, 101.0, 6, 4.0);
    const std::uint64_t ask2 = engine.submitLimit(Side::Ask, 102.0, 2, 5.0);
    require(engine.bestAsk() == 101.0, "Best ask incorrect");
    require(std::abs(engine.spread() - 1.0) < 1e-12,
            "Spread incorrect");

    engine.submitMarket(Side::Bid, 5, 6.0);
    require(!engine.trades().empty(), "Market order did not trade");
    require(engine.cancel(bid1), "Valid cancellation failed");
    require(!engine.cancel(ask2 + 100000), "Invalid cancellation succeeded");
    require(engine.invariantsValid(), "Book invariants failed");
    require(engine.liveOrderCount() > 0, "Live order count inconsistent");

    const std::uint64_t crossing =
        engine.submitLimit(Side::Bid, 101.0, 10, 7.0);
    require(engine.invariantsValid(), "Crossing limit left stale book entries");
    require(engine.queuePosition(crossing) <= 10,
            "Partial/full execution queue state inconsistent");
}

void testDatasetAndLobsterIntegrity() {
    std::ifstream input("experiment.csv");
    require(input.good(), "Experiment dataset must exist from source");
    std::string header;
    std::getline(input, header);
    require(header.find("seed") != std::string::npos &&
            header.find("event_rate") != std::string::npos,
            "Experiment schema is missing required fields");

    const std::vector<LobsterEvent> events = {
        {1.0, 1, 10, 5, 100.0, 1},
        {2.0, 1, 11, 5, 101.0, static_cast<std::uint64_t>(-1)},
        {3.0, 4, 10, 2, 100.0, 1}
    };
    MatchingEngine reconstructed =
        reconstructLobsterMatchingEngine(events);
    require(reconstructed.invariantsValid(),
            "LOBSTER reconstruction violates matching invariants");
}

void testFrontendSourceIntegrity() {
    std::ifstream source("app.js");
    require(source.good(), "Frontend source must exist");
    std::string text((std::istreambuf_iterator<char>(source)),
                     std::istreambuf_iterator<char>());
    require(text.find("Math.random") == std::string::npos,
            "Frontend contains prohibited random experiment generation");
    require(text.find("/api/experiments/run") != std::string::npos &&
            text.find("/api/matching/orders") != std::string::npos,
            "Frontend is not wired to actual backend endpoints");
}

void testRecursiveIntensityWithDistinctDecayTerms() {
    HawkesModel model(1);
    model.mu = {0.4};
    model.exponential = {
        {0, 0, 0.3, 1.0},
        {0, 0, 0.2, 3.0}
    };
    std::vector<Event> history = {{1.0, 0}, {2.0, 0}};
    const std::vector<double> direct = directIntensities(model, history, 3.0);
    const std::vector<double> recursive = recursiveIntensities(model, history, 3.0);
    require(std::abs(direct[0] - recursive[0]) < 1e-12,
            "Recursive intensity must sum term-specific decay states");
}

} // namespace

int main() {
    try {
        testLikelihoodAndPreEventIntensity();
        testTimeRescalingCompensatorAndMultivariate();
        testSimultaneousEventsAndTieBreaking();
        testMartingaleWassersteinAndTransferEntropy();
        testRobustHjbMeanFieldAndParticleFilter();
        testMatchingEngineFullCorrectness();
        testDatasetAndLobsterIntegrity();
        testFrontendSourceIntegrity();
        testRecursiveIntensityWithDistinctDecayTerms();
        std::cout << "Defect regression tests passed\n";
        return 0;
    } catch (const std::exception& error) {
        std::cerr << "Defect regression test failed: " << error.what() << '\n';
        return 1;
    }
}
