#include "hawkeslob/Hawkes.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <numeric>
#include <stdexcept>
#include <utility>

namespace hawkeslob {
namespace {

constexpr double kPi = 3.141592653589793238462643383279502884;

Matrix zeros(std::size_t n, std::size_t m) {
    return Matrix(n, std::vector<double>(m, 0.0));
}

double poisson(std::mt19937_64& rng, double rate) {
    if (rate <= 0.0) {
        return 0.0;
    }
    std::exponential_distribution<double> distribution(rate);
    return distribution(rng);
}

Matrix multiply(const Matrix& a, const Matrix& b) {
    const std::size_t n = a.size();
    const std::size_t k = b.size();
    const std::size_t m = b.front().size();
    Matrix out = zeros(n, m);
    for (std::size_t i = 0; i < n; ++i) {
        for (std::size_t p = 0; p < k; ++p) {
            for (std::size_t j = 0; j < m; ++j) {
                out[i][j] += a[i][p] * b[p][j];
            }
        }
    }
    return out;
}

} // namespace

HawkesModel::HawkesModel(std::size_t dimension)
    : dimension(dimension), mu(dimension, 0.0) {
    if (dimension == 0) {
        throw std::invalid_argument("Hawkes dimension must be positive");
    }
}

Matrix integratedExcitationMatrix(const HawkesModel& model) {
    if (model.dimension == 0) {
        throw std::invalid_argument("Hawkes dimension must be positive");
    }
    for (double mu : model.mu) {
        if (!std::isfinite(mu) || mu < 0.0) {
            throw std::invalid_argument("Baseline intensities must be finite and nonnegative");
        }
    }
    Matrix g = zeros(model.dimension, model.dimension);
    for (const auto& term : model.exponential) {
        if (term.source >= model.dimension || term.target >= model.dimension ||
            !std::isfinite(term.alpha) || !std::isfinite(term.beta) ||
            term.alpha < 0.0) {
            throw std::invalid_argument("Invalid exponential excitation term");
        }
        if (term.beta <= 0.0) {
            throw std::invalid_argument("Exponential decay must be positive");
        }
        g[term.target][term.source] += term.alpha / term.beta;
    }
    for (const auto& term : model.powerLaw) {
        if (term.source >= model.dimension || term.target >= model.dimension ||
            !std::isfinite(term.coefficient) || !std::isfinite(term.exponent) ||
            !std::isfinite(term.epsilon) || term.coefficient < 0.0 ||
            term.epsilon <= 0.0) {
            throw std::invalid_argument("Invalid power-law excitation term");
        }
        if (term.exponent <= 1.0) {
            throw std::invalid_argument("Power-law kernel must have exponent greater than one");
        }
        g[term.target][term.source] += term.coefficient *
            std::pow(term.epsilon, 1.0 - term.exponent) /
            (term.exponent - 1.0);
    }
    return g;
}

double spectralRadius(const Matrix& matrix) {
    if (matrix.empty() || matrix.size() != matrix.front().size()) {
        throw std::invalid_argument("Spectral radius requires a square matrix");
    }
    const std::size_t n = matrix.size();
    std::vector<double> x(n, 1.0);
    double previous = 0.0;
    for (std::size_t iteration = 0; iteration < 10000; ++iteration) {
        std::vector<double> y(n, 0.0);
        for (std::size_t i = 0; i < n; ++i) {
            for (std::size_t j = 0; j < n; ++j) {
                y[i] += matrix[i][j] * x[j];
            }
        }
        double norm = 0.0;
        for (double value : y) {
            norm = std::max(norm, std::abs(value));
        }
        if (norm <= std::numeric_limits<double>::epsilon()) {
            return 0.0;
        }
        for (std::size_t i = 0; i < n; ++i) {
            x[i] = y[i] / norm;
        }
        if (std::abs(norm - previous) <= 1e-12 * std::max(1.0, norm)) {
            return norm;
        }
        previous = norm;
    }
    return previous;
}

Matrix solveLinearSystem(Matrix a, std::vector<double> b) {
    const std::size_t n = b.size();
    if (a.size() != n) {
        throw std::invalid_argument("Matrix and vector dimensions differ");
    }
    for (std::size_t column = 0; column < n; ++column) {
        std::size_t pivot = column;
        for (std::size_t row = column + 1; row < n; ++row) {
            if (std::abs(a[row][column]) > std::abs(a[pivot][column])) {
                pivot = row;
            }
        }
        if (std::abs(a[pivot][column]) < 1e-14) {
            throw std::runtime_error("Singular or nearly singular system");
        }
        std::swap(a[column], a[pivot]);
        std::swap(b[column], b[pivot]);
        const double diagonal = a[column][column];
        for (std::size_t j = column; j < n; ++j) {
            a[column][j] /= diagonal;
        }
        b[column] /= diagonal;
        for (std::size_t row = 0; row < n; ++row) {
            if (row == column) {
                continue;
            }
            const double factor = a[row][column];
            for (std::size_t j = column; j < n; ++j) {
                a[row][j] -= factor * a[column][j];
            }
            b[row] -= factor * b[column];
        }
    }
    Matrix solution(n, std::vector<double>(1, 0.0));
    for (std::size_t i = 0; i < n; ++i) {
        solution[i][0] = b[i];
    }
    return solution;
}

std::vector<double> stationaryMean(const HawkesModel& model) {
    Matrix a = zeros(model.dimension, model.dimension);
    const Matrix g = integratedExcitationMatrix(model);
    for (std::size_t i = 0; i < model.dimension; ++i) {
        for (std::size_t j = 0; j < model.dimension; ++j) {
            a[i][j] = (i == j ? 1.0 : 0.0) - g[i][j];
        }
    }
    Matrix solution = solveLinearSystem(a, model.mu);
    std::vector<double> mean(model.dimension, 0.0);
    for (std::size_t i = 0; i < model.dimension; ++i) {
        mean[i] = solution[i][0];
    }
    return mean;
}

double intensity(const HawkesModel& model,
                 const std::vector<Event>& history,
                 double time,
                 std::size_t channel) {
    if (channel >= model.dimension) {
        throw std::out_of_range("Channel index out of range");
    }
    double value = model.mu[channel];
    for (const Event& event : history) {
        if (event.time >= time) {
            break;
        }
        const double age = time - event.time;
        for (const auto& term : model.exponential) {
            if (term.target == channel && term.source == event.channel) {
                value += term.alpha * std::exp(-term.beta * age);
            }
        }
        for (const auto& term : model.powerLaw) {
            if (term.target == channel && term.source == event.channel) {
                value += term.coefficient /
                    std::pow(age + term.epsilon, term.exponent);
            }
        }
    }
    return value;
}

std::vector<double> directIntensities(const HawkesModel& model,
                                      const std::vector<Event>& history,
                                      double time) {
    std::vector<double> result = model.mu;
    for (const Event& event : history) {
        if (event.time >= time) {
            break;
        }
        const double age = time - event.time;
        for (const auto& term : model.exponential) {
            if (term.source == event.channel) {
                result[term.target] += term.alpha * std::exp(-term.beta * age);
            }
        }
        for (const auto& term : model.powerLaw) {
            if (term.source == event.channel) {
                result[term.target] += term.coefficient /
                    std::pow(age + term.epsilon, term.exponent);
            }
        }
    }
    return result;
}

std::vector<double> recursiveIntensities(const HawkesModel& model,
                                         const std::vector<Event>& history,
                                         double time) {
    if (!model.powerLaw.empty()) {
        return directIntensities(model, history, time);
    }
    std::vector<double> recursiveState(model.exponential.size(), 0.0);
    double previousTime = 0.0;
    for (const Event& event : history) {
        if (event.time >= time) {
            break;
        }
        const double elapsed = event.time - previousTime;
        if (elapsed < 0.0) {
            throw std::invalid_argument("Event history must be chronological");
        }
        for (std::size_t i = 0; i < model.exponential.size(); ++i) {
            recursiveState[i] *=
                std::exp(-model.exponential[i].beta * elapsed);
        }
        for (std::size_t i = 0; i < model.exponential.size(); ++i) {
            if (model.exponential[i].source == event.channel) {
                recursiveState[i] += model.exponential[i].alpha;
            }
        }
        previousTime = event.time;
    }
    const double elapsed = time - previousTime;
    if (elapsed < 0.0) {
        throw std::invalid_argument("Query time precedes event history");
    }
    for (std::size_t i = 0; i < model.exponential.size(); ++i) {
        recursiveState[i] *=
            std::exp(-model.exponential[i].beta * elapsed);
    }
    std::vector<double> result = model.mu;
    for (std::size_t i = 0; i < model.exponential.size(); ++i) {
        result[model.exponential[i].target] += recursiveState[i];
    }
    return result;
}

std::vector<Event> simulateOgata(const HawkesModel& model,
                                 double horizon,
                                 std::uint64_t seed,
                                 bool branchingReference) {
    (void)branchingReference;
    if (spectralRadius(integratedExcitationMatrix(model)) >= 1.0) {
        throw std::runtime_error("Ogata thinning requires a subcritical model");
    }
    std::mt19937_64 rng(seed);
    std::uniform_real_distribution<double> uniform(0.0, 1.0);
    std::vector<Event> history;
    double time = 0.0;

    while (time < horizon) {
        std::vector<double> lambda = directIntensities(model, history, time);
        double bound = std::accumulate(model.mu.begin(), model.mu.end(), 0.0);
        for (const Event& event : history) {
            for (const auto& term : model.exponential) {
                if (term.source == event.channel) {
                    bound += term.alpha * std::exp(-term.beta * (time - event.time));
                }
            }
            for (const auto& term : model.powerLaw) {
                if (term.source == event.channel) {
                    bound += term.coefficient /
                        std::pow(time - event.time + term.epsilon, term.exponent);
                }
            }
        }
        if (bound <= 0.0) {
            throw std::runtime_error("Dominating intensity must be positive");
        }
        const double wait = poisson(rng, bound);
        time += wait;
        if (time >= horizon) {
            break;
        }
        lambda = directIntensities(model, history, time);
        const double lambdaTotal = std::accumulate(lambda.begin(), lambda.end(), 0.0);
        if (uniform(rng) * bound <= lambdaTotal) {
            double selection = uniform(rng) * lambdaTotal;
            std::size_t channel = 0;
            for (; channel < model.dimension; ++channel) {
                if (selection <= lambda[channel]) {
                    break;
                }
                selection -= lambda[channel];
            }
            channel = std::min(channel, model.dimension - 1);
            history.push_back({time, channel});
        }
    }
    return history;
}

std::vector<Event> simulateBranching(const HawkesModel& model,
                                     double horizon,
                                     std::uint64_t seed) {
    if (spectralRadius(integratedExcitationMatrix(model)) >= 1.0) {
        throw std::runtime_error("Branching simulation requires a subcritical model");
    }
    std::mt19937_64 rng(seed);
    std::vector<Event> history;
    std::uniform_real_distribution<double> uniform(0.0, 1.0);

    for (std::size_t channel = 0; channel < model.dimension; ++channel) {
        if (model.mu[channel] <= 0.0) {
            continue;
        }
        std::poisson_distribution<std::size_t> immigrants(model.mu[channel] * horizon);
        const std::size_t count = immigrants(rng);
        for (std::size_t k = 0; k < count; ++k) {
            history.push_back({uniform(rng) * horizon, channel});
        }
    }

    std::size_t cursor = 0;
    while (cursor < history.size()) {
        const Event parent = history[cursor++];
        for (const auto& term : model.exponential) {
            if (term.source != parent.channel) {
                continue;
            }
            std::poisson_distribution<std::size_t> offspring(term.alpha / term.beta);
            const std::size_t count = offspring(rng);
            for (std::size_t k = 0; k < count; ++k) {
                std::exponential_distribution<double> lag(term.beta);
                const double childTime = parent.time + lag(rng);
                if (childTime < horizon) {
                    history.push_back({childTime, term.target});
                }
            }
        }
        for (const auto& term : model.powerLaw) {
            if (term.source != parent.channel) {
                continue;
            }
            const double g = term.coefficient *
                std::pow(term.epsilon, 1.0 - term.exponent) /
                (term.exponent - 1.0);
            std::poisson_distribution<std::size_t> offspring(g);
            const std::size_t count = offspring(rng);
            for (std::size_t k = 0; k < count; ++k) {
                std::uniform_real_distribution<double> uniform01(0.0, 1.0);
                const double u = uniform01(rng);
                const double lag = term.epsilon *
                    (std::pow(std::max(u, 1e-12), -1.0 / (term.exponent - 1.0)) - 1.0);
                const double childTime = parent.time + lag;
                if (childTime < horizon) {
                    history.push_back({childTime, term.target});
                }
            }
        }
    }
    std::sort(history.begin(), history.end(),
              [](const Event& a, const Event& b) {
                  if (a.time != b.time) return a.time < b.time;
                  return a.channel < b.channel;
              });
    return history;
}

std::vector<Event> simulateDirectConvolution(const HawkesModel& model,
                                             double horizon,
                                             std::uint64_t seed) {
    return simulateOgata(model, horizon, seed);
}

CovarianceGrid covarianceDensityGrid(const HawkesModel& model,
                                     double horizon,
                                     std::size_t intervals,
                                     std::size_t resolventOrders) {
    if (intervals == 0) {
        throw std::invalid_argument("Covariance grid requires intervals");
    }
    if (spectralRadius(integratedExcitationMatrix(model)) >= 1.0) {
        throw std::runtime_error("Covariance density requires a subcritical model");
    }
    const double dt = horizon / static_cast<double>(intervals);
    const std::size_t n = model.dimension;
    CovarianceGrid grid;
    grid.dt = dt;
    grid.time.resize(intervals + 1);
    grid.covarianceDensity.resize(intervals + 1, zeros(n, n));

    std::vector<Matrix> kernel(intervals + 1, zeros(n, n));
    for (std::size_t index = 0; index <= intervals; ++index) {
        const double time = index * dt;
        for (const auto& term : model.exponential) {
            kernel[index][term.target][term.source] +=
                term.alpha * std::exp(-term.beta * time);
        }
        for (const auto& term : model.powerLaw) {
            kernel[index][term.target][term.source] +=
                term.coefficient /
                std::pow(time + term.epsilon, term.exponent);
        }
        grid.time[index] = time;
    }

    std::vector<Matrix> current = kernel;
    for (std::size_t order = 1; order <= resolventOrders; ++order) {
        for (std::size_t tau = 0; tau <= intervals; ++tau) {
            for (std::size_t i = 0; i < n; ++i) {
                for (std::size_t j = 0; j < n; ++j) {
                    grid.covarianceDensity[tau][i][j] += current[tau][i][j];
                }
            }
        }
        if (order == resolventOrders) {
            break;
        }
        std::vector<Matrix> next(intervals + 1, zeros(n, n));
        for (std::size_t tau = 0; tau <= intervals; ++tau) {
            for (std::size_t s = 0; s <= tau; ++s) {
                const Matrix product = multiply(current[s], kernel[tau - s]);
                for (std::size_t i = 0; i < n; ++i) {
                    for (std::size_t j = 0; j < n; ++j) {
                        next[tau][i][j] += dt * product[i][j];
                    }
                }
            }
        }
        current = std::move(next);
    }

    const std::vector<double> mean = stationaryMean(model);
    for (std::size_t tau = 0; tau <= intervals; ++tau) {
        Matrix correlation = zeros(n, n);
        for (std::size_t i = 0; i < n; ++i) {
            for (std::size_t j = 0; j < n; ++j) {
                correlation[i][j] = grid.covarianceDensity[tau][i][j] * mean[j];
            }
        }
        grid.covarianceDensity[tau] = correlation;
    }
    return grid;
}

double fanoFactor(const HawkesModel& model,
                  double horizon,
                  std::size_t channel) {
    if (channel >= model.dimension) {
        throw std::out_of_range("Channel index out of range");
    }
    if (horizon <= 0.0) {
        throw std::invalid_argument("Horizon must be positive");
    }
    if (spectralRadius(integratedExcitationMatrix(model)) >= 1.0) {
        throw std::runtime_error("Fano factor requires a subcritical model");
    }
    CovarianceGrid grid = covarianceDensityGrid(model, horizon, 1000, 12);
    double integrated = 0.0;
    for (const Matrix& covariance : grid.covarianceDensity) {
        integrated += covariance[channel][channel];
    }
    integrated *= grid.dt;
    const double mean = stationaryMean(model)[channel];
    return 1.0 + (2.0 * integrated) / (mean * horizon);
}

} // namespace hawkeslob
