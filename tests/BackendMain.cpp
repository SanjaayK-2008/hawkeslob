#include "hawkeslob/MatchingEngine.hpp"
#include "hawkeslob/Advanced.hpp"
#include "hawkeslob/Hawkes.hpp"

#include <iostream>
#include <sstream>
#include <string>

using namespace hawkeslob;

int main() {
    MatchingEngine engine;
    std::string command;
    while (std::getline(std::cin, command)) {
        std::istringstream input(command);
        std::string action;
        input >> action;
        try {
            if (action == "limit") {
                std::string side;
                double price;
                std::uint64_t quantity;
                double timestamp;
                input >> side >> price >> quantity >> timestamp;
                Side bookSide = side == "ask" ? Side::Ask : Side::Bid;
                const std::uint64_t id =
                    engine.submitLimit(bookSide, price, quantity, timestamp);
                std::cout << "ID " << id << '\n';
            } else if (action == "market") {
                std::string side;
                std::uint64_t quantity;
                double timestamp;
                input >> side >> quantity >> timestamp;
                Side bookSide = side == "ask" ? Side::Ask : Side::Bid;
                const std::uint64_t id =
                    engine.submitMarket(bookSide, quantity, timestamp);
                std::cout << "ID " << id << '\n';
            } else if (action == "cancel") {
                std::uint64_t id;
                input >> id;
                std::cout << (engine.cancel(id) ? "true" : "false") << '\n';
            } else if (action == "reset") {
                engine = MatchingEngine();
                std::cout << "reset\n";
            } else if (action == "model") {
                double self, cross, beta;
                input >> self >> cross >> beta;
                if (self < 0.0 || cross < 0.0 || beta <= 0.0) {
                    std::cout << "error invalid model parameters\n";
                } else {
                    HawkesModel model(6);
                    model.mu.assign(6, 0.5);
                    for (std::size_t i = 0; i < 6; ++i) {
                        model.exponential.push_back({i, i, self, beta});
                    }
                    for (std::size_t i = 0; i < 6; ++i) {
                        for (std::size_t j = 0; j < 6; ++j) {
                            if (i != j) model.exponential.push_back({j, i, cross * 0.35, beta});
                        }
                    }
                    std::cout << "MODEL radius=" << spectralRadius(integratedExcitationMatrix(model));
                    for (std::size_t i = 0; i < 6; ++i) {
                        std::cout << " row" << i;
                        for (std::size_t j = 0; j < 6; ++j) {
                            double value = (i == j) ? self : cross * 0.35;
                            std::cout << ',' << value;
                        }
                    }
                    std::cout << '\n';
                }
            } else if (action == "advanced") {
                HawkesModel model(1);
                model.mu = {0.8};
                model.exponential = {{0, 0, 0.2, 2.0}};
                std::vector<Event> events = {{0.5, 0}, {1.0, 0}, {1.7, 0}};
                CompensatedResidual residual =
                    compensatedMartingaleResidual(model, events, 2.0, 0);
                LatentParticleFilter particles{{-1.0, 0.0, 1.0}, {0.25, 0.5, 0.25}};
                particles = particleFilterUpdate(particles, 0.2, 0.1, 0.05, 42);
                const double ess = particleEffectiveSampleSize(particles);
                const double te = transferEntropy({0.0, 1.0, 1.0, 0.0, 1.0, 1.0},
                                                  {0.0, 0.0, 1.0, 1.0, 1.0, 0.0}, 1);
                const double wasserstein = wasserstein1d({0.0, 1.0}, {0.5, 1.5});
                RobustLossResult robust = robustLoss({1.0, 2.0, 10.0}, 0.1, 0.95);
                RareEventEstimate rare =
                    estimateQueueDepletion(5, 0, 0.9, 1.0, 10.0, 20000, 99);
                std::cout << "ADVANCED residual=" << residual.mean
                          << " particleVariance=" << particlePosteriorVariance(particles)
                          << " ess=" << ess
                          << " transferEntropy=" << te
                          << " wasserstein=" << wasserstein
                          << " cvar=" << robust.conditionalValueAtRisk
                          << " rare=" << rare.probability
                          << " radius=" << spectralRadius(integratedExcitationMatrix(model))
                          << '\n';
            } else if (action == "snapshot") {
                std::cout << "book bid=" << engine.bestBid()
                          << " ask=" << engine.bestAsk()
                          << " spread=" << engine.spread()
                          << " mid=" << engine.midPrice()
                          << " micro=" << engine.microprice()
                          << " imbalance=" << engine.imbalance(5)
                          << " live=" << engine.liveOrderCount()
                          << " trades=" << engine.trades().size()
                          << " invariants=" << (engine.invariantsValid() ? "true" : "false")
                          << '\n';
            } else if (action == "trade") {
                std::size_t index;
                input >> index;
                const auto& trades = engine.trades();
                if (index >= trades.size()) {
                    std::cout << "invalid\n";
                } else {
                    const Trade& trade = trades[index];
                    std::cout << trade.buyOrderId << ' '
                              << trade.sellOrderId << ' '
                              << trade.price << ' '
                              << trade.quantity << ' '
                              << trade.timestamp << '\n';
                }
            } else if (action == "exit") {
                break;
            } else {
                std::cout << "invalid\n";
            }
        } catch (const std::exception& error) {
            std::cout << "error " << error.what() << '\n';
        }
        std::cout.flush();
    }
    return 0;
}
