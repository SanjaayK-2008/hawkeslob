#include "hawkeslob/Experiments.hpp"

#include <algorithm>
#include <fstream>
#include <iomanip>
#include <sstream>
#include <stdexcept>
#include <unordered_map>

namespace hawkeslob {

bool writeCsv(const std::string& path,
              const std::vector<std::string>& header,
              const std::vector<std::vector<double>>& rows) {
    std::ofstream output(path);
    if (!output) {
        return false;
    }
    for (std::size_t i = 0; i < header.size(); ++i) {
        if (i > 0) {
            output << ',';
        }
        output << header[i];
    }
    output << '\n';
    output << std::setprecision(17);
    for (const auto& row : rows) {
        for (std::size_t i = 0; i < row.size(); ++i) {
            if (i > 0) {
                output << ',';
            }
            output << row[i];
        }
        output << '\n';
    }
    return true;
}

std::vector<LobsterEvent> readLobsterCsv(const std::string& path) {
    std::ifstream input(path);
    if (!input) {
        throw std::runtime_error("Could not open LOBSTER CSV");
    }
    std::vector<LobsterEvent> events;
    std::string line;
    while (std::getline(input, line)) {
        if (line.empty()) {
            continue;
        }
        std::replace(line.begin(), line.end(), ',', ' ');
        std::istringstream stream(line);
        LobsterEvent event{};
        if (stream >> event.time >> event.eventType >> event.orderId >>
                    event.size >> event.price >> event.direction) {
            events.push_back(event);
        }
    }
    return events;
}

MatchingEngine reconstructLobsterMatchingEngine(
    const std::vector<LobsterEvent>& events) {
    MatchingEngine engine;
    std::unordered_map<std::uint64_t, std::uint64_t> lobsterToEngine;
    std::vector<LobsterEvent> sorted = events;
    std::sort(sorted.begin(), sorted.end(),
              [](const LobsterEvent& a, const LobsterEvent& b) {
                  if (a.time != b.time) return a.time < b.time;
                  return a.orderId < b.orderId;
              });
    for (const LobsterEvent& event : sorted) {
        if (event.eventType > 4) {
            throw std::invalid_argument(
                "Unsupported LOBSTER event type: " +
                std::to_string(event.eventType));
        }
        if (!std::isfinite(event.price) || event.price <= 0.0 ||
            event.size == 0 || event.orderId == 0 ||
            (event.direction != 1 && event.direction != static_cast<std::uint64_t>(-1))) {
            throw std::invalid_argument("Invalid LOBSTER order fields");
        }
        const Side side = event.direction == 1 ? Side::Bid : Side::Ask;
        if (event.eventType == 1) {
            const std::uint64_t id =
                engine.submitLimit(side, event.price,
                                   event.size, event.time);
            lobsterToEngine[event.orderId] = id;
        } else if (event.eventType == 2 || event.eventType == 3) {
            auto found = lobsterToEngine.find(event.orderId);
            if (found != lobsterToEngine.end()) engine.cancel(found->second);
        } else if (event.eventType == 4) {
            engine.submitMarket(side, event.size, event.time);
        }
    }
    return engine;
}

std::vector<std::uint64_t> countChannels(
    const std::vector<CoupledEvent>& events,
    std::size_t dimensions) {
    std::vector<std::uint64_t> counts(dimensions, 0);
    for (const CoupledEvent& event : events) {
        if (event.order.channel < counts.size()) {
            ++counts[event.order.channel];
        }
    }
    return counts;
}

void runReproducibleComparison(double horizon,
                                std::size_t seeds,
                                const std::string& outputPath) {
    if (horizon <= 0.0 || seeds == 0) {
        throw std::invalid_argument("Invalid experiment parameters");
    }
    std::vector<std::vector<double>> rows;
    for (std::size_t seed = 1; seed <= seeds; ++seed) {
        HawkesModel linear(6);
        linear.mu = {0.5, 0.5, 0.8, 0.8, 0.3, 0.3};
        linear.exponential = {
            {0, 0, 0.20, 2.0}, {1, 1, 0.20, 2.0},
            {2, 2, 0.15, 1.8}, {3, 3, 0.15, 1.8},
            {0, 1, 0.05, 2.0}, {1, 0, 0.05, 2.0}
        };
        const std::vector<CoupledEvent> events =
            simulateCoupledSystem(linear, horizon, seed, 100.0, 100.0,
                                  0.01, 0.05, 0.001);
        const ExperimentSummary summary =
            summarizeExperiment(events, horizon);
        rows.push_back({static_cast<double>(seed), summary.eventRate,
                        summary.meanMidPrice, summary.realizedVariance,
                        summary.meanBidQueue, summary.meanAskQueue,
                        summary.meanSpread});
    }
    writeCsv(outputPath,
             {"seed", "event_rate", "mean_mid_price", "realized_variance",
              "mean_bid_queue", "mean_ask_queue", "mean_spread"},
             rows);
}

} // namespace hawkeslob
