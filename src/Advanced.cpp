#include "hawkeslob/Advanced.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <numeric>
#include <random>
#include <stdexcept>

namespace hawkeslob {

namespace {

double clamp(double value, double lower, double upper) {
    return std::max(lower, std::min(upper, value));
}

std::vector<double> matrixVector(const std::vector<std::vector<double>>& a,
                                 const std::vector<double>& x) {
    std::vector<double> y(a.size(), 0.0);
    for (std::size_t i = 0; i < a.size(); ++i) {
        for (std::size_t j = 0; j < x.size(); ++j) {
            y[i] += a[i][j] * x[j];
        }
    }
    return y;
}

double gaussianDensity(double value, double mean, double variance) {
    if (variance <= 0.0) {
        return value == mean ? 1.0 : 0.0;
    }
    const double z = (value - mean) / std::sqrt(variance);
    return std::exp(-0.5 * z * z) / std::sqrt(2.0 * 3.14159265358979323846 * variance);
}

} // namespace

CompensatedResidual compensatedMartingaleResidual(
    const HawkesModel& model,
    const std::vector<Event>& events,
    double horizon,
    std::size_t channel) {
    if (channel >= model.dimension || horizon < 0.0) {
        throw std::invalid_argument("Invalid residual dimension or horizon");
    }
    std::vector<double> residual;
    residual.reserve(events.size() + 1);
    residual.push_back(0.0);
    double compensator = 0.0;
    double previous = 0.0;
    std::size_t count = 0;

    for (const Event& event : events) {
        if (event.time > horizon) {
            break;
        }
        if (event.time < previous) {
            throw std::invalid_argument("Event history must be chronological");
        }
        compensator += model.mu[channel] * (event.time - previous);
        for (const Event& prior : events) {
            if (prior.time >= event.time) break;
            for (const auto& term : model.exponential) {
                if (term.target == channel && term.source == prior.channel) {
                    const double a = std::max(previous, prior.time);
                    compensator += term.alpha / term.beta *
                        (std::exp(-term.beta * (a - prior.time)) -
                         std::exp(-term.beta * (event.time - prior.time)));
                }
            }
        }
        previous = event.time;
        if (event.channel == channel) {
            ++count;
        }
        residual.push_back(static_cast<double>(count) - compensator);
    }
    compensator += model.mu[channel] * (horizon - previous);
    for (const Event& prior : events) {
        if (prior.time >= horizon) break;
        for (const auto& term : model.exponential) {
            if (term.target == channel && term.source == prior.channel) {
                const double a = std::max(previous, prior.time);
                compensator += term.alpha / term.beta *
                    (std::exp(-term.beta * (a - prior.time)) -
                     std::exp(-term.beta * (horizon - prior.time)));
            }
        }
    }

    double mean = 0.0;
    for (double value : residual) {
        mean += value;
    }
    mean /= static_cast<double>(residual.size());
    double variance = 0.0;
    for (double value : residual) {
        variance += (value - mean) * (value - mean);
    }
    variance /= static_cast<double>(std::max<std::size_t>(1, residual.size() - 1));

    std::vector<double> sorted = residual;
    std::sort(sorted.begin(), sorted.end());
    double ks = 0.0;
    for (std::size_t i = 0; i < sorted.size(); ++i) {
        const double empirical = static_cast<double>(i + 1) / sorted.size();
        const double theoretical =
            0.5 * (1.0 + std::erf((sorted[i] - mean) /
                                   (std::sqrt(2.0 * std::max(variance, 1e-12)))));
        ks = std::max(ks, std::abs(empirical - theoretical));
    }
    return {residual, mean, variance, ks};
}

double generalizedIntensity(const GeneralizedIntensityModel& model,
                            const std::vector<Event>& history,
                            const std::vector<double>& marketState,
                            const std::vector<double>& latentState,
                            double time,
                            std::size_t channel) {
    if (channel >= model.base.dimension) {
        throw std::out_of_range("Channel index out of range");
    }
    double value = intensity(model.base, history, time, channel);
    for (std::size_t i = 0;
         i < std::min(model.stateCoefficients.size(), marketState.size()); ++i) {
        value += model.stateCoefficients[i] * marketState[i];
    }
    for (std::size_t i = 0;
         i < std::min(model.latentCoefficients.size(), latentState.size()); ++i) {
        value += model.latentCoefficients[i] * latentState[i];
    }
    if (model.inhibitionScale != 0.0) {
        value -= model.inhibitionScale * value * value;
    }
    return std::max(0.0, value);
}

std::vector<JumpDiffusionPathPoint> simulateJumpDiffusion(
    double initialValue,
    double drift,
    double diffusion,
    double jumpRate,
    double jumpMean,
    double jumpStd,
    double horizon,
    std::uint64_t seed,
    std::size_t steps) {
    if (horizon < 0.0 || steps == 0) {
        throw std::invalid_argument("Invalid jump-diffusion horizon or step count");
    }
    std::mt19937_64 rng(seed);
    std::normal_distribution<double> normal(0.0, 1.0);
    std::poisson_distribution<std::uint64_t> poisson(
        jumpRate * horizon / static_cast<double>(steps));
    const double dt = horizon / static_cast<double>(steps);
    std::vector<JumpDiffusionPathPoint> path;
    path.reserve(steps + 1);
    double value = initialValue;
    path.push_back({0.0, value});
    for (std::size_t i = 1; i <= steps; ++i) {
        value += drift * dt +
                 diffusion * std::sqrt(dt) * normal(rng);
        const std::uint64_t jumps = poisson(rng);
        for (std::uint64_t j = 0; j < jumps; ++j) {
            value += jumpMean + jumpStd * normal(rng);
        }
        path.push_back({i * dt, value});
    }
    return path;
}

GeneratorResult finiteStateGenerator(
    const std::vector<std::vector<double>>& transitionRates) {
    if (transitionRates.empty()) {
        throw std::invalid_argument("Generator requires states");
    }
    const std::size_t n = transitionRates.size();
    std::vector<std::vector<double>> generator(n, std::vector<double>(n, 0.0));
    for (std::size_t i = 0; i < n; ++i) {
        if (transitionRates[i].size() != n) {
            throw std::invalid_argument("Generator must be square");
        }
        double rowSum = 0.0;
        for (std::size_t j = 0; j < n; ++j) {
            if (i != j) {
                if (transitionRates[i][j] < 0.0) {
                    throw std::invalid_argument("Transition rates must be nonnegative");
                }
                generator[i][j] = transitionRates[i][j];
                rowSum += transitionRates[i][j];
            }
        }
        generator[i][i] = -rowSum;
    }

    std::vector<double> distribution(n, 1.0 / static_cast<double>(n));
    for (std::size_t iteration = 0; iteration < 10000; ++iteration) {
        std::vector<double> next = distribution;
        for (std::size_t i = 0; i < n; ++i) {
            for (std::size_t j = 0; j < n; ++j) {
                next[j] += generator[i][j] * distribution[i] * 0.01;
            }
        }
        double total = std::accumulate(next.begin(), next.end(), 0.0);
        if (total > 0.0) {
            for (double& value : next) {
                value /= total;
            }
        }
        double error = 0.0;
        for (std::size_t i = 0; i < n; ++i) {
            error = std::max(error, std::abs(next[i] - distribution[i]));
        }
        distribution = next;
        if (error < 1e-12) {
            break;
        }
    }
    return {generator, distribution};
}

double expectedHittingTime(const std::vector<std::vector<double>>& generator,
                           std::size_t initialState,
                           std::size_t targetState) {
    if (generator.empty() || initialState >= generator.size() ||
        targetState >= generator.size()) {
        throw std::invalid_argument("Invalid hitting-time state");
    }
    if (initialState == targetState) {
        return 0.0;
    }
    std::vector<std::size_t> states;
    for (std::size_t i = 0; i < generator.size(); ++i) {
        if (i != targetState) {
            states.push_back(i);
        }
    }
    const std::size_t n = states.size();
    std::vector<std::vector<double>> a(n, std::vector<double>(n, 0.0));
    std::vector<double> b(n, -1.0);
    for (std::size_t i = 0; i < n; ++i) {
        for (std::size_t j = 0; j < n; ++j) {
            a[i][j] = generator[states[i]][states[j]];
        }
    }
    for (std::size_t column = 0; column < n; ++column) {
        std::size_t pivot = column;
        for (std::size_t row = column + 1; row < n; ++row) {
            if (std::abs(a[row][column]) > std::abs(a[pivot][column])) {
                pivot = row;
            }
        }
        if (std::abs(a[pivot][column]) < 1e-12) {
            return std::numeric_limits<double>::infinity();
        }
        std::swap(a[column], a[pivot]);
        std::swap(b[column], b[pivot]);
        const double diagonal = a[column][column];
        for (std::size_t j = column; j < n; ++j) {
            a[column][j] /= diagonal;
        }
        b[column] /= diagonal;
        for (std::size_t row = 0; row < n; ++row) {
            if (row == column) continue;
            const double factor = a[row][column];
            for (std::size_t j = column; j < n; ++j) {
                a[row][j] -= factor * a[column][j];
            }
            b[row] -= factor * b[column];
        }
    }
    for (std::size_t i = 0; i < n; ++i) {
        if (states[i] == initialState) {
            return b[i];
        }
    }
    throw std::runtime_error("Initial state was not retained");
}

KolmogorovResult forwardMasterEquation(
    const std::vector<std::vector<double>>& generator,
    const std::vector<double>& initialDistribution,
    double horizon,
    std::size_t steps) {
    if (steps == 0 || generator.empty() || initialDistribution.size() != generator.size()) {
        throw std::invalid_argument("Invalid master-equation inputs");
    }
    const double dt = horizon / static_cast<double>(steps);
    std::vector<double> distribution = initialDistribution;
    KolmogorovResult result;
    result.time.reserve(steps + 1);
    result.distributions.reserve(steps + 1);
    result.time.push_back(0.0);
    result.distributions.push_back(distribution);
    for (std::size_t step = 1; step <= steps; ++step) {
        distribution = matrixVector(generator, distribution);
        // Explicit Euler with small nonnegative projection for numerical robustness.
        const std::vector<double> previous =
            result.distributions.back();
        std::vector<double> next(previous.size(), 0.0);
        for (std::size_t i = 0; i < previous.size(); ++i) {
            next[i] = previous[i];
            for (std::size_t j = 0; j < previous.size(); ++j) {
                next[i] += dt * generator[j][i] * previous[j];
            }
            next[i] = std::max(0.0, next[i]);
        }
        const double total =
            std::accumulate(next.begin(), next.end(), 0.0);
        if (total > 0.0) {
            for (double& value : next) {
                value /= total;
            }
        }
        distribution = next;
        result.time.push_back(step * dt);
        result.distributions.push_back(distribution);
    }
    return result;
}

LatentParticleFilter particleFilterUpdate(
    const LatentParticleFilter& prior,
    double observation,
    double observationNoise,
    double processNoise,
    std::uint64_t seed) {
    if (prior.particles.empty() ||
        prior.particles.size() != prior.weights.size()) {
        throw std::invalid_argument("Invalid particle filter");
    }
    std::mt19937_64 rng(seed);
    std::normal_distribution<double> process(0.0, processNoise);
    LatentParticleFilter updated = prior;
    double normalizer = 0.0;
    for (std::size_t i = 0; i < updated.particles.size(); ++i) {
        updated.particles[i] += process(rng);
        updated.weights[i] *= gaussianDensity(
            observation, updated.particles[i], observationNoise * observationNoise);
        normalizer += updated.weights[i];
    }
    if (normalizer <= 0.0) {
        const double uniform = 1.0 / static_cast<double>(updated.particles.size());
        std::fill(updated.weights.begin(), updated.weights.end(), uniform);
    } else {
        for (double& weight : updated.weights) {
            weight /= normalizer;
        }
    }
    return updated;
}

double particlePosteriorMean(const LatentParticleFilter& filter) {
    if (filter.particles.size() != filter.weights.size() || filter.particles.empty()) {
        throw std::invalid_argument("Invalid particle filter");
    }
    double mean = 0.0;
    for (std::size_t i = 0; i < filter.particles.size(); ++i) {
        mean += filter.weights[i] * filter.particles[i];
    }
    return mean;
}

double particlePosteriorVariance(const LatentParticleFilter& filter) {
    const double mean = particlePosteriorMean(filter);
    double variance = 0.0;
    for (std::size_t i = 0; i < filter.particles.size(); ++i) {
        const double delta = filter.particles[i] - mean;
        variance += filter.weights[i] * delta * delta;
    }
    return variance;
}

double particleEffectiveSampleSize(const LatentParticleFilter& filter) {
    if (filter.particles.size() != filter.weights.size() || filter.particles.empty()) {
        throw std::invalid_argument("Invalid particle filter");
    }
    double sumSquares = 0.0;
    double sum = 0.0;
    for (double weight : filter.weights) {
        if (!std::isfinite(weight) || weight < 0.0) {
            throw std::invalid_argument("Particle weights must be finite and nonnegative");
        }
        sum += weight;
        sumSquares += weight * weight;
    }
    if (sum <= 0.0) return 0.0;
    const double normalizedSquares =
        sumSquares / (sum * sum);
    return normalizedSquares > 0.0 ? 1.0 / normalizedSquares : 0.0;
}

LatentParticleFilter particleFilterResample(
    const LatentParticleFilter& filter,
    std::uint64_t seed) {
    if (filter.particles.size() != filter.weights.size() || filter.particles.empty()) {
        throw std::invalid_argument("Invalid particle filter");
    }
    double total = 0.0;
    for (double weight : filter.weights) total += weight;
    if (!std::isfinite(total) || total <= 0.0) {
        throw std::invalid_argument("Particle weights cannot be resampled");
    }
    std::mt19937_64 rng(seed);
    std::uniform_real_distribution<double> uniform(0.0, 1.0);
    const double offset = uniform(rng) / static_cast<double>(filter.particles.size());
    double cumulative = 0.0;
    std::size_t index = 0;
    LatentParticleFilter result{std::vector<double>(filter.particles.size()),
                                std::vector<double>(filter.particles.size(), 0.0)};
    const double uniformWeight =
        1.0 / static_cast<double>(filter.particles.size());
    for (std::size_t draw = 0; draw < filter.particles.size(); ++draw) {
        const double position = offset +
            static_cast<double>(draw) / static_cast<double>(filter.particles.size());
        while (index + 1 < filter.particles.size() &&
               position > (cumulative + filter.weights[index]) / total) {
            cumulative += filter.weights[index];
            ++index;
        }
        result.particles[draw] = filter.particles[index];
        result.weights[draw] = uniformWeight;
    }
    return result;
}

double powerLawMemory(const PowerLawMemoryKernel& kernel, double age) {
    if (kernel.exponent <= 1.0 || kernel.epsilon <= 0.0) {
        throw std::invalid_argument("Invalid power-law memory kernel");
    }
    return kernel.coefficient /
           std::pow(kernel.epsilon + std::max(0.0, age), kernel.exponent);
}

RareEventEstimate estimateQueueDepletion(
    std::size_t initialLevel,
    std::size_t depletionLevel,
    double arrivalRate,
    double departureRate,
    double horizon,
    std::size_t samples,
    std::uint64_t seed) {
    if (arrivalRate < 0.0 || departureRate < 0.0 ||
        horizon < 0.0 || samples == 0) {
        throw std::invalid_argument("Invalid rare-event parameters");
    }
    std::mt19937_64 rng(seed);
    std::uniform_real_distribution<double> uniform(0.0, 1.0);
    std::size_t depleted = 0;
    for (std::size_t sample = 0; sample < samples; ++sample) {
        std::size_t level = initialLevel;
        double time = 0.0;
        while (time < horizon && level > depletionLevel) {
            const double total = arrivalRate + departureRate;
            if (total <= 0.0) {
                break;
            }
            std::exponential_distribution<double> wait(total);
            time += wait(rng);
            if (time >= horizon) {
                break;
            }
            if (uniform(rng) < arrivalRate / total) {
                ++level;
            } else if (level > 0) {
                --level;
            }
        }
        if (level <= depletionLevel) {
            ++depleted;
        }
    }
    const double probability =
        static_cast<double>(depleted) / static_cast<double>(samples);
    const double variance =
        probability * (1.0 - probability) / static_cast<double>(samples);
    return {probability,
            probability > 0.0 ? std::sqrt(variance) / probability : 0.0,
            samples};
}

HjbResult solveFiniteInventoryHjb(double initialInventory,
                                  double maxInventory,
                                  double horizon,
                                  double riskAversion,
                                  double terminalPenalty,
                                  std::size_t inventorySteps,
                                  std::size_t timeSteps) {
    if (maxInventory < 0.0 || horizon < 0.0 ||
        inventorySteps < 2 || timeSteps == 0) {
        throw std::invalid_argument("Invalid finite-inventory HJB inputs");
    }
    const double inventoryStep =
        2.0 * maxInventory / static_cast<double>(inventorySteps - 1);
    const double dt = horizon / static_cast<double>(timeSteps);
    HjbResult result;
    result.grid.reserve(inventorySteps);
    result.value.assign(inventorySteps, 0.0);
    result.policy.assign(inventorySteps, 0.0);
    for (std::size_t i = 0; i < inventorySteps; ++i) {
        const double inventory =
            -maxInventory + i * inventoryStep;
        result.grid.push_back(inventory);
        result.value[i] = terminalPenalty * inventory * inventory;
    }
    // Grid construction is kept on a symmetric [-maxInventory, maxInventory] domain.
    for (std::size_t step = timeSteps; step-- > 0;) {
        (void)step;
        std::vector<double> next = result.value;
        for (std::size_t i = 0; i < inventorySteps; ++i) {
            const double inventory = result.grid[i];
            const double trade = clamp(-inventory, -inventoryStep, inventoryStep);
            const double remaining = clamp(inventory + trade,
                                           -maxInventory, maxInventory);
            const std::size_t target = static_cast<std::size_t>(
                clamp(std::round((remaining + maxInventory) / inventoryStep),
                      0.0, static_cast<double>(inventorySteps - 1)));
            const double runningCost =
                riskAversion * inventory * inventory +
                0.01 * trade * trade;
            result.value[i] =
                next[i] + dt * runningCost +
                dt * (target < inventorySteps ? next[target] - next[i] : 0.0);
            result.policy[i] = trade;
        }
    }
    return result;
}

std::vector<MeanFieldProvider> meanFieldLiquidityEquilibrium(
    std::size_t providerCount,
    double aggregateLiquidity,
    double competition,
    std::size_t iterations) {
    if (providerCount == 0) {
        throw std::invalid_argument("Provider count must be positive");
    }
    std::vector<MeanFieldProvider> providers(
        providerCount, {aggregateLiquidity / providerCount, 0.0});
    for (std::size_t iteration = 0; iteration < iterations; ++iteration) {
        const double meanInventory =
            std::accumulate(providers.begin(), providers.end(), 0.0,
                            [](double sum, const MeanFieldProvider& p) {
                                return sum + p.inventory;
                            }) /
            static_cast<double>(providerCount);
        for (auto& provider : providers) {
            provider.quoteOffset =
                competition * (provider.inventory - meanInventory);
            provider.inventory =
                clamp(provider.inventory -
                          0.05 * provider.quoteOffset,
                      0.0, aggregateLiquidity);
        }
    }
    return providers;
}

double shannonEntropy(const std::vector<double>& distribution) {
    double entropy = 0.0;
    for (double probability : distribution) {
        if (probability < 0.0) {
            throw std::invalid_argument("Probabilities must be nonnegative");
        }
        if (probability > 0.0) {
            entropy -= probability * std::log(probability);
        }
    }
    return entropy;
}

double kullbackLeiblerDivergence(const std::vector<double>& p,
                                 const std::vector<double>& q) {
    if (p.size() != q.size() || p.empty()) {
        throw std::invalid_argument("KL distributions must have equal size");
    }
    double divergence = 0.0;
    for (std::size_t i = 0; i < p.size(); ++i) {
        if (p[i] < 0.0 || q[i] < 0.0) {
            throw std::invalid_argument("Probabilities must be nonnegative");
        }
        if (p[i] > 0.0) {
            if (q[i] <= 0.0) {
                return std::numeric_limits<double>::infinity();
            }
            divergence += p[i] * std::log(p[i] / q[i]);
        }
    }
    return divergence;
}

double mutualInformation(const std::vector<std::vector<double>>& joint) {
    if (joint.empty() || joint.front().empty()) {
        throw std::invalid_argument("Invalid joint distribution");
    }
    const std::size_t rows = joint.size();
    const std::size_t columns = joint.front().size();
    std::vector<double> row(rows, 0.0);
    std::vector<double> column(columns, 0.0);
    double mi = 0.0;
    for (std::size_t i = 0; i < rows; ++i) {
        for (std::size_t j = 0; j < columns; ++j) {
            row[i] += joint[i][j];
            column[j] += joint[i][j];
        }
    }
    for (std::size_t i = 0; i < rows; ++i) {
        for (std::size_t j = 0; j < columns; ++j) {
            if (joint[i][j] > 0.0 &&
                row[i] > 0.0 && column[j] > 0.0) {
                mi += joint[i][j] *
                      std::log(joint[i][j] / (row[i] * column[j]));
            }
        }
    }
    return mi;
}

double transferEntropy(const std::vector<double>& source,
                       const std::vector<double>& target,
                       std::size_t lag) {
    if (source.size() != target.size() || source.size() <= lag) {
        throw std::invalid_argument("Invalid transfer-entropy sequences");
    }
    std::vector<double> targetCopy = target;
    std::vector<double> sourceCopy = source;
    std::sort(targetCopy.begin(), targetCopy.end());
    std::sort(sourceCopy.begin(), sourceCopy.end());
    const double targetMedian =
        0.5 * (targetCopy[(targetCopy.size() - 1) / 2] +
               targetCopy[targetCopy.size() / 2]);
    const double sourceMedian =
        0.5 * (sourceCopy[(sourceCopy.size() - 1) / 2] +
               sourceCopy[sourceCopy.size() / 2]);
    std::size_t count[2][2][2] = {};
    for (std::size_t i = lag; i < target.size(); ++i) {
        const std::size_t future = target[i] >= targetMedian ? 1 : 0;
        const std::size_t pastTarget = target[i - lag] >= targetMedian ? 1 : 0;
        const std::size_t pastSource = source[i - lag] >= sourceMedian ? 1 : 0;
        ++count[future][pastTarget][pastSource];
    }
    double te = 0.0;
    const double n = static_cast<double>(target.size() - lag);
    for (std::size_t f = 0; f < 2; ++f) {
        for (std::size_t y = 0; y < 2; ++y) {
            for (std::size_t s = 0; s < 2; ++s) {
                const double joint = count[f][y][s];
                if (joint == 0.0) continue;
                double pastTargetSource = 0.0;
                double futurePastTarget = 0.0;
                double pastTarget = 0.0;
                for (std::size_t ff = 0; ff < 2; ++ff) {
                    pastTargetSource += count[ff][y][s];
                    futurePastTarget += count[f][y][ff];
                    for (std::size_t ss = 0; ss < 2; ++ss) {
                        pastTarget += count[ff][y][ss];
                    }
                }
                if (pastTargetSource == 0.0 || pastTarget == 0.0) continue;
                const double conditionalWithSource =
                    joint / pastTargetSource;
                const double conditionalWithoutSource =
                    futurePastTarget / pastTarget;
                if (conditionalWithSource > 0.0 &&
                    conditionalWithoutSource > 0.0) {
                    te += (joint / n) *
                          std::log(conditionalWithSource /
                                   conditionalWithoutSource);
                }
            }
        }
    }
    return std::max(0.0, te);
}

double finiteDifferenceSensitivity(const std::vector<double>& base,
                                   const std::vector<double>& perturbed,
                                   double parameterStep) {
    if (base.size() != perturbed.size() || parameterStep == 0.0) {
        throw std::invalid_argument("Invalid sensitivity inputs");
    }
    double derivative = 0.0;
    for (std::size_t i = 0; i < base.size(); ++i) {
        derivative += (perturbed[i] - base[i]) / parameterStep;
    }
    return derivative / static_cast<double>(base.size());
}

RobustLossResult robustLoss(const std::vector<double>& scenarioLosses,
                            double ambiguityRadius,
                            double alpha) {
    if (scenarioLosses.empty() || ambiguityRadius < 0.0 ||
        alpha <= 0.0 || alpha >= 1.0) {
        throw std::invalid_argument("Invalid robust-loss inputs");
    }
    std::vector<double> sorted = scenarioLosses;
    std::sort(sorted.begin(), sorted.end());
    const double nominal =
        std::accumulate(sorted.begin(), sorted.end(), 0.0) /
        static_cast<double>(sorted.size());
    const std::size_t tail =
        static_cast<std::size_t>(
            std::ceil((1.0 - alpha) * static_cast<double>(sorted.size())));
    const std::size_t first =
        tail == 0 ? 0 : sorted.size() - std::max<std::size_t>(1, tail);
    double cvar = 0.0;
    for (std::size_t i = first; i < sorted.size(); ++i) {
        cvar += sorted[i];
    }
    cvar /= static_cast<double>(sorted.size() - first);
    return {nominal,
            sorted.back() + ambiguityRadius,
            cvar};
}

double wasserstein1d(const std::vector<double>& left,
                     const std::vector<double>& right) {
    if (left.empty() || right.empty()) {
        throw std::invalid_argument("Wasserstein inputs must be nonempty");
    }
    std::vector<double> a = left;
    std::vector<double> b = right;
    std::sort(a.begin(), a.end());
    std::sort(b.begin(), b.end());
    double distance = 0.0;
    std::vector<double> points = a;
    points.insert(points.end(), b.begin(), b.end());
    std::sort(points.begin(), points.end());
    points.erase(std::unique(points.begin(), points.end()), points.end());
    for (std::size_t i = 0; i + 1 < points.size(); ++i) {
        const double x = points[i];
        const double width = points[i + 1] - x;
        std::size_t countA = static_cast<std::size_t>(
            std::upper_bound(a.begin(), a.end(), x) - a.begin());
        std::size_t countB = static_cast<std::size_t>(
            std::upper_bound(b.begin(), b.end(), x) - b.begin());
        const double fa = static_cast<double>(countA) /
                          static_cast<double>(a.size());
        const double fb = static_cast<double>(countB) /
                          static_cast<double>(b.size());
        distance += std::abs(fa - fb) * width;
    }
    return distance;
}

NumericalVerification verifyPowerLawIntegral(
    const PowerLawMemoryKernel& kernel,
    double lower,
    double upper,
    std::size_t intervals) {
    if (upper < lower || intervals == 0) {
        throw std::invalid_argument("Invalid power-law integral");
    }
    const double dt = (upper - lower) / static_cast<double>(intervals);
    double numerical = 0.0;
    for (std::size_t i = 0; i < intervals; ++i) {
        const double a = lower + i * dt;
        const double b = a + dt;
        numerical += 0.5 * dt *
                     (powerLawMemory(kernel, a) +
                      powerLawMemory(kernel, b));
    }
    const double exact =
        kernel.coefficient *
        (std::pow(kernel.epsilon + lower, 1.0 - kernel.exponent) -
         std::pow(kernel.epsilon + upper, 1.0 - kernel.exponent)) /
        (kernel.exponent - 1.0);
    const double error = std::abs(numerical - exact);
    return {intervals,
            error,
            exact != 0.0 ? error / std::abs(exact) : error,
            error < 1e-3};
}

std::vector<ResearchGap> researchDiscoveryCatalog() {
    return {
        {"Hawkes filtering latent liquidity",
         "Point-process observations improve latent-liquidity inference",
         "Implemented in particle-filter and latent-state APIs"},
        {"Martingales large deviations depletion",
         "Compensator residual tails quantify depletion risk",
         "Numerical prototype"},
        {"Functional excitation stability",
         "Spectral radius predicts event-channel stability",
         "Implemented"},
        {"Rough memory power-law excitation",
         "Power-law kernels improve multiscale order-flow fit",
         "Empirical validation required"},
        {"Jump control queue dynamics",
         "Jump-sensitive execution policies reduce adverse selection",
         "Prototype HJB"},
        {"Information geometry inference",
         "KL/Fisher diagnostics detect regime transitions",
         "Prototype"},
        {"Distributionally robust point processes",
         "Ambiguity-aware policies dominate nominal policies",
         "Prototype"},
        {"Mean-field liquidity provision",
         "Competition produces aggregate liquidity equilibria",
         "Numerical prototype"},
        {"Optimal transport distributions",
         "Wasserstein regime distance predicts stress",
         "Univariate implementation"},
        {"Stochastic sensitivity counterfactuals",
         "Finite-difference sensitivities quantify model uncertainty",
         "Implemented"}
    };
}

} // namespace hawkeslob
