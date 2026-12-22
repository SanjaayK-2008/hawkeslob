#include "hawkeslob/CoupledSystem.hpp"
#include "hawkeslob/Inference.hpp"
#include "hawkeslob/MatchingEngine.hpp"
#include "hawkeslob/Queue.hpp"

#include <cmath>
#include <iostream>
#include <stdexcept>

using namespace hawkeslob;

namespace {

void require(bool condition, const char* message) {
    if (!condition) {
        throw std::runtime_error(message);
    }
}

void testQueueAndDepletion() {
    BirthDeathModel queue(20, 0.8, 1.0);
    require(stationaryDistribution(queue).size() == 20,
            "Stationary distribution size mismatch");
    const std::vector<CtmcStep> path = simulateCtmc(queue, 10, 50.0, 42);
    require(!path.empty(), "CTMC must produce a path");
    require(path.back().time <= 50.0, "CTMC horizon exceeded");
}

void testMatchingEngine() {
    MatchingEngine engine;
    const std::uint64_t ask = engine.submitLimit(Side::Ask, 101.0, 10, 1.0);
    const std::uint64_t bid = engine.submitLimit(Side::Bid, 100.0, 4, 2.0);
    require(engine.queuePosition(bid) == 0, "Bid queue position mismatch");
    require(engine.aggregateDepth(Side::Ask, 5) == 10,
            "Ask depth mismatch");
    engine.submitMarket(Side::Bid, 3, 3.0);
    require(!engine.trades().empty(), "Market order should execute");
    require(engine.cancel(ask), "Ask order should remain cancellable");
    require(engine.invariantsValid(), "Matching invariants failed");
    (void)ask;
}

void testLikelihoodAndDiagnostics() {
    HawkesModel model(1);
    model.mu = {0.8};
    model.exponential = {{0, 0, 0.2, 2.0}};
    const std::vector<Event> events =
        simulateOgata(model, 100.0, 2024);
    const double logLikelihood =
        exponentialLogLikelihood(model, events, 100.0);
    require(std::isfinite(logLikelihood), "Log likelihood must be finite");
    const ResidualStatistics residual =
        timeRescaling(model, events, 100.0);
    require(std::isfinite(residual.mean), "Residual mean must be finite");
    require(aic(logLikelihood, 3) > 0.0, "AIC must be positive");
}

void testMarkedAndCoupledSystem() {
    MarkedHawkesModel marked(1);
    marked.base.mu = {0.5};
    marked.base.exponential = {{0, 0, 0.2, 1.5}};
    const std::vector<MarkedEvent> history = {{0.5, 0, 10.0}};
    require(markedIntensity(marked, history, 1.0, 0) > 0.5,
            "Marked event should increase intensity");
    HawkesModel model(6);
    model.mu = {0.5, 0.5, 0.8, 0.8, 0.3, 0.3};
    model.exponential = {{0, 0, 0.1, 2.0}, {1, 1, 0.1, 2.0}};
    const std::vector<CoupledEvent> path =
        simulateCoupledSystem(model, 50.0, 77, 100.0, 100.0,
                              0.01, 0.05, 0.001);
    require(!path.empty(), "Coupled system must produce events");
    const ExperimentSummary summary = summarizeExperiment(path, 50.0);
    require(summary.eventRate > 0.0, "Event rate must be positive");
}

} // namespace

int main() {
    try {
        testQueueAndDepletion();
        testMatchingEngine();
        testLikelihoodAndDiagnostics();
        testMarkedAndCoupledSystem();
        std::cout << "Integration tests passed\n";
        return 0;
    } catch (const std::exception& error) {
        std::cerr << "Integration test failed: " << error.what() << '\n';
        return 1;
    }
}
