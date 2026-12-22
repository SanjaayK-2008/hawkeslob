#pragma once

#include "hawkeslob/CoupledSystem.hpp"
#include "hawkeslob/MatchingEngine.hpp"

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace hawkeslob {

struct LobsterEvent {
    double time;
    std::uint64_t eventType;
    std::uint64_t orderId;
    std::uint64_t size;
    double price;
    std::uint64_t direction;
};

bool writeCsv(const std::string& path,
              const std::vector<std::string>& header,
              const std::vector<std::vector<double>>& rows);

std::vector<LobsterEvent> readLobsterCsv(const std::string& path);

MatchingEngine reconstructLobsterMatchingEngine(
    const std::vector<LobsterEvent>& events);

std::vector<std::uint64_t> countChannels(
    const std::vector<CoupledEvent>& events,
    std::size_t dimensions);

void runReproducibleComparison(double horizon,
                                std::size_t seeds,
                                const std::string& outputPath);

} // namespace hawkeslob
