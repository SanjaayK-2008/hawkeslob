#include "hawkeslob/Queue.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <random>
#include <stdexcept>

namespace hawkeslob {

BirthDeathModel::BirthDeathModel(std::size_t states,
                                 double arrivalRate,
                                 double departureRate) {
    if (states == 0) {
        throw std::invalid_argument("CTMC requires at least one state");
    }
    if (arrivalRate < 0.0 || departureRate < 0.0) {
        throw std::invalid_argument("Birth-death rates must be nonnegative");
    }
    arrival.assign(states, arrivalRate);
    departure.assign(states, departureRate);
    departure[0] = 0.0;
}

std::vector<double> stationaryDistribution(const BirthDeathModel& model) {
    const std::size_t n = model.arrival.size();
    std::vector<double> logMass(n, 0.0);
    for (std::size_t i = 1; i < n; ++i) {
        for (std::size_t j = 1; j <= i; ++j) {
            if (model.departure[j] <= 0.0) {
                if (model.arrival[j - 1] > 0.0) {
                    logMass[i] = std::numeric_limits<double>::infinity();
                }
                continue;
            }
            logMass[i] += std::log(model.arrival[j - 1]) -
                          std::log(model.departure[j]);
        }
    }
    const double maximum = *std::max_element(logMass.begin(), logMass.end());
    std::vector<double> mass(n, 0.0);
    double normalizer = 0.0;
    for (std::size_t i = 0; i < n; ++i) {
        mass[i] = std::isfinite(logMass[i])
            ? std::exp(logMass[i] - maximum) : 0.0;
        normalizer += mass[i];
    }
    if (normalizer <= 0.0 || !std::isfinite(normalizer)) {
        throw std::runtime_error("Birth-death stationary distribution does not exist");
    }
    for (double& value : mass) {
        value /= normalizer;
    }
    return mass;
}

double stationaryMass(const BirthDeathModel& model, std::size_t state) {
    const std::vector<double> mass = stationaryDistribution(model);
    if (state >= mass.size()) {
        throw std::out_of_range("Queue state out of range");
    }
    return mass[state];
}

double meanDepletionTime(const BirthDeathModel& model,
                         std::size_t initialState) {
    const std::size_t n = model.arrival.size();
    if (initialState >= n) {
        throw std::out_of_range("Initial queue state out of range");
    }
    if (initialState == 0) {
        return 0.0;
    }
    const std::size_t reduced = n - 1;
    std::vector<std::vector<double>> a(
        reduced, std::vector<double>(reduced, 0.0));
    std::vector<double> b(reduced, 1.0);
    for (std::size_t row = 0; row < reduced; ++row) {
        const std::size_t i = row + 1;
        a[row][row] = model.arrival[i] + model.departure[i];
        if (i > 1) a[row][row - 1] = -model.departure[i];
        if (i + 1 < n) a[row][row + 1] = -model.arrival[i];
        else if (i + 1 == n) a[row][row] += 0.0;
    }
    for (std::size_t column = 0; column < reduced; ++column) {
        std::size_t pivot = column;
        for (std::size_t row = column + 1; row < reduced; ++row) {
            if (std::abs(a[row][column]) > std::abs(a[pivot][column])) pivot = row;
        }
        if (std::abs(a[pivot][column]) < 1e-14) {
            throw std::runtime_error("Mean depletion-time system is singular");
        }
        std::swap(a[column], a[pivot]);
        std::swap(b[column], b[pivot]);
        const double diagonal = a[column][column];
        for (std::size_t j = column; j < reduced; ++j) a[column][j] /= diagonal;
        b[column] /= diagonal;
        for (std::size_t row = 0; row < reduced; ++row) {
            if (row == column) continue;
            const double factor = a[row][column];
            for (std::size_t j = column; j < reduced; ++j) {
                a[row][j] -= factor * a[column][j];
            }
            b[row] -= factor * b[column];
        }
    }
    return b[initialState - 1];
}

double queueSurvivalProbability(const BirthDeathModel& model,
                                std::size_t initialState,
                                double time) {
    if (initialState >= model.arrival.size()) {
        throw std::out_of_range("Initial queue state out of range");
    }
    if (initialState == 0) {
        return 0.0;
    }
    std::mt19937_64 rng(static_cast<std::uint64_t>(
        1000003 + initialState * 1000 + static_cast<std::uint64_t>(time * 10)));
    std::size_t alive = 0;
    constexpr std::size_t samples = 30000;
    for (std::size_t sample = 0; sample < samples; ++sample) {
        std::size_t state = initialState;
        double clock = 0.0;
        bool absorbed = false;
        while (clock < time) {
            const double birth = state + 1 < model.arrival.size()
                ? model.arrival[state] : 0.0;
            const double death = model.departure[state];
            const double rate = birth + death;
            if (rate <= 0.0) {
                break;
            }
            std::exponential_distribution<double> wait(rate);
            clock += wait(rng);
            if (clock >= time) {
                break;
            }
            std::uniform_real_distribution<double> pick(0.0, 1.0);
            if (pick(rng) * rate < birth) {
                ++state;
            } else {
                if (state == 0) {
                    absorbed = true;
                    break;
                }
                --state;
                if (state == 0) {
                    absorbed = true;
                    break;
                }
            }
        }
        if (!absorbed) {
            ++alive;
        }
    }
    return alive / static_cast<double>(samples);
}

double depletionProbability(const BirthDeathModel& model,
                            std::size_t initialState,
                            double time) {
    return 1.0 - queueSurvivalProbability(model, initialState, time);
}

std::vector<CtmcStep> simulateCtmc(const BirthDeathModel& model,
                                   std::size_t initialState,
                                   double horizon,
                                   std::uint64_t seed) {
    if (initialState >= model.arrival.size()) {
        throw std::out_of_range("Initial queue state out of range");
    }
    std::mt19937_64 rng(seed);
    std::uniform_real_distribution<double> uniform(0.0, 1.0);
    std::size_t state = initialState;
    double time = 0.0;
    std::vector<CtmcStep> path{{state, time}};
    while (time < horizon) {
        const double birth = state + 1 < model.arrival.size()
            ? model.arrival[state] : 0.0;
        const double death = model.departure[state];
        const double rate = birth + death;
        if (rate <= 0.0) {
            break;
        }
        std::exponential_distribution<double> wait(rate);
        time += wait(rng);
        if (time >= horizon) {
            break;
        }
        if (uniform(rng) * rate < birth) {
            ++state;
        } else if (state > 0) {
            --state;
        }
        path.push_back({state, time});
        if (state == 0) {
            break;
        }
    }
    return path;
}

} // namespace hawkeslob
