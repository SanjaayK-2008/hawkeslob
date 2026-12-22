#include "hawkeslob/Hawkes.hpp"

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

void testZeroExcitation() {
    HawkesModel model(2);
    model.mu = {1.5, 0.7};
    require(spectralRadius(integratedExcitationMatrix(model)) == 0.0,
            "Zero excitation must have zero spectral radius");
    const std::vector<double> mean = stationaryMean(model);
    require(std::abs(mean[0] - 1.5) < 1e-12, "Independent channel mean mismatch");
    require(std::abs(mean[1] - 0.7) < 1e-12, "Independent channel mean mismatch");
}

void testStationaryIntensityAndStability() {
    HawkesModel model(2);
    model.mu = {0.8, 0.6};
    model.exponential = {
        {0, 0, 0.2, 1.1},
        {0, 1, 0.1, 1.2},
        {1, 0, 0.15, 1.3},
        {1, 1, 0.25, 1.4}
    };
    Matrix g = integratedExcitationMatrix(model);
    const double radius = spectralRadius(g);
    require(radius > 0.0 && radius < 1.0, "Test model must be subcritical");
    const std::vector<double> mean = stationaryMean(model);
    for (std::size_t i = 0; i < model.dimension; ++i) {
        double residual = mean[i];
        for (std::size_t j = 0; j < model.dimension; ++j) {
            residual -= g[i][j] * mean[j];
        }
        residual -= model.mu[i];
        require(std::abs(residual) < 1e-10, "Stationary mean residual");
    }
}

void testDirectAndRecursiveIntensity() {
    HawkesModel model(2);
    model.mu = {0.4, 0.5};
    model.exponential = {{0, 1, 0.3, 1.2}, {1, 0, 0.2, 0.9}};
    std::vector<Event> history = {{0.2, 0}, {0.7, 1}, {1.1, 0}};
    const std::vector<double> direct = directIntensities(model, history, 2.0);
    const std::vector<double> recursive = recursiveIntensities(model, history, 2.0);
    for (std::size_t channel = 0; channel < model.dimension; ++channel) {
        require(std::abs(direct[channel] - recursive[channel]) < 1e-10,
                "Recursive and direct intensity mismatch");
    }
    double lagged = model.mu[0];
    lagged += 0.2 * std::exp(-0.9 * (2.0 - 0.7));
    lagged += 0.0;
    require(std::abs(direct[0] - lagged) < 1e-10, "Direct convolution mismatch");

    for (std::size_t channel = 0; channel < model.dimension; ++channel) {
        require(direct[channel] >= model.mu[channel],
                "Intensity cannot fall below baseline");
    }
}

void testSimulationAgreement() {
    HawkesModel model(1);
    model.mu = {0.7};
    model.exponential = {{0, 0, 0.35, 1.5}};
    const std::vector<Event> ogata = simulateOgata(model, 300.0, 12345);
    const std::vector<Event> branching = simulateBranching(model, 300.0, 12345);
    require(!ogata.empty(), "Ogata simulation must generate events");
    require(!branching.empty(), "Branching simulation must generate events");
    const double ogataRate = ogata.size() / 300.0;
    const double branchRate = branching.size() / 300.0;
    require(std::abs(ogataRate - branchRate) < 0.25,
            "Simulation methods disagree beyond tolerance");
}

void testCovarianceAndFano() {
    HawkesModel model(1);
    model.mu = {1.0};
    model.exponential = {{0, 0, 0.4, 1.2}};
    CovarianceGrid grid = covarianceDensityGrid(model, 2.0, 100, 8);
    require(grid.covarianceDensity.size() == 101, "Covariance grid size mismatch");
    const double fano = fanoFactor(model, 2.0, 0);
    require(std::isfinite(fano) && fano >= 0.0, "Fano factor must be finite");
}

} // namespace

int main() {
    try {
        testZeroExcitation();
        testStationaryIntensityAndStability();
        testDirectAndRecursiveIntensity();
        testSimulationAgreement();
        testCovarianceAndFano();
        std::cout << "Stage 1 tests passed\n";
        return 0;
    } catch (const std::exception& error) {
        std::cerr << "Stage 1 test failed: " << error.what() << '\n';
        return 1;
    }
}
