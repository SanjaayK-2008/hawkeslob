#include "hawkeslob/MatchingEngine.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>

namespace hawkeslob {

MatchingEngine::MatchingEngine(double tickSize)
    : tickSize_(tickSize) {
    if (!std::isfinite(tickSize_) || tickSize_ <= 0.0) {
        throw std::invalid_argument("Tick size must be finite and positive");
    }
}

std::int64_t MatchingEngine::priceToTicks(double price) const {
    if (!std::isfinite(price) || price < 0.0) {
        throw std::invalid_argument("Invalid price");
    }
    return static_cast<std::int64_t>(
        std::llround(price / tickSize_));
}

MatchingEngine::Level& MatchingEngine::askLevel(double price) {
    return asks_[price];
}

MatchingEngine::Level& MatchingEngine::bidLevel(double price) {
    return bids_[price];
}

std::uint64_t MatchingEngine::submitLimit(Side side, double price,
                                          std::uint64_t quantity,
                                          double timestamp) {
    if (quantity == 0 || !std::isfinite(price) || price <= 0.0) {
        throw std::invalid_argument("Invalid limit order");
    }
    const double aligned = priceToTicks(price) * tickSize_;
    if (std::abs(aligned - price) > 1e-9 * std::max(1.0, std::abs(price))) {
        throw std::invalid_argument("Limit price is not aligned to the tick size");
    }
    price = aligned;
    const std::uint64_t id = nextId_++;
    live_[id] = {id, side, OrderType::Limit, price, quantity, quantity, timestamp};
    if (side == Side::Bid) {
        bidLevel(price).push_back(id);
    } else {
        askLevel(price).push_back(id);
    }
    match(id, timestamp);
    if (live_.find(id) != live_.end() && live_.at(id).remaining == 0) {
        live_.erase(id);
    }
    if (live_.find(id) == live_.end()) {
        if (side == Side::Bid) {
            auto level = bids_.find(price);
            if (level != bids_.end()) {
                Level& queue = level->second;
                queue.erase(std::find(queue.begin(), queue.end(), id));
                if (queue.empty()) bids_.erase(level);
            }
        } else {
            auto level = asks_.find(price);
            if (level != asks_.end()) {
                Level& queue = level->second;
                queue.erase(std::find(queue.begin(), queue.end(), id));
                if (queue.empty()) asks_.erase(level);
            }
        }
    }
    return id;
}

std::uint64_t MatchingEngine::submitLimitTicks(Side side,
                                               std::int64_t priceTicks,
                                               std::uint64_t quantity,
                                               double timestamp) {
    if (priceTicks <= 0) {
        throw std::invalid_argument("Tick price must be positive");
    }
    return submitLimit(side, static_cast<double>(priceTicks) * tickSize_,
                       quantity, timestamp);
}

std::uint64_t MatchingEngine::submitMarket(Side side,
                                           std::uint64_t quantity,
                                           double timestamp) {
    if (quantity == 0) {
        throw std::invalid_argument("Invalid market order");
    }
    const std::uint64_t id = nextId_++;
    live_[id] = {id, side, OrderType::Market, 0.0, quantity, quantity, timestamp};
    match(id, timestamp);
    live_.erase(id);
    return id;
}

void MatchingEngine::match(std::uint64_t incomingId, double timestamp) {
    Order& incoming = live_.at(incomingId);
    while (incoming.remaining > 0) {
        if (incoming.side == Side::Bid) {
            if (asks_.empty()) {
                break;
            }
            auto levelIt = asks_.begin();
            if (incoming.type == OrderType::Limit &&
                incoming.price < levelIt->first) {
                break;
            }
            Level& queue = levelIt->second;
            while (!queue.empty() && incoming.remaining > 0) {
                const std::uint64_t restingId = queue.front();
                auto restingIt = live_.find(restingId);
                if (restingIt == live_.end()) {
                    queue.pop_front();
                    continue;
                }
                Order& resting = restingIt->second;
                const std::uint64_t executed = std::min(incoming.remaining,
                                                         resting.remaining);
                resting.remaining -= executed;
                incoming.remaining -= executed;
                trades_.push_back({incomingId, restingId, levelIt->first,
                                   executed, timestamp});
                if (resting.remaining == 0) {
                    queue.pop_front();
                    live_.erase(restingId);
                }
            }
            if (queue.empty()) {
                asks_.erase(levelIt);
            }
        } else {
            if (bids_.empty()) {
                break;
            }
            auto levelIt = bids_.begin();
            if (incoming.type == OrderType::Limit &&
                incoming.price > levelIt->first) {
                break;
            }
            Level& queue = levelIt->second;
            while (!queue.empty() && incoming.remaining > 0) {
                const std::uint64_t restingId = queue.front();
                auto restingIt = live_.find(restingId);
                if (restingIt == live_.end()) {
                    queue.pop_front();
                    continue;
                }
                Order& resting = restingIt->second;
                const std::uint64_t executed = std::min(incoming.remaining,
                                                         resting.remaining);
                resting.remaining -= executed;
                incoming.remaining -= executed;
                trades_.push_back({restingId, incomingId, levelIt->first,
                                   executed, timestamp});
                if (resting.remaining == 0) {
                    queue.pop_front();
                    live_.erase(restingId);
                }
            }
            if (queue.empty()) {
                bids_.erase(levelIt);
            }
        }
    }
}

bool MatchingEngine::cancel(std::uint64_t orderId) {
    auto it = live_.find(orderId);
    if (it == live_.end()) {
        return false;
    }
    const Order& order = it->second;
    if (order.type != OrderType::Limit) {
        return false;
    }
    if (order.side == Side::Bid) {
        auto level = bids_.find(order.price);
        if (level != bids_.end()) {
            Level& queue = level->second;
            queue.erase(std::find(queue.begin(), queue.end(), orderId));
            if (queue.empty()) {
                bids_.erase(level);
            }
        }
    } else {
        auto level = asks_.find(order.price);
        if (level != asks_.end()) {
            Level& queue = level->second;
            queue.erase(std::find(queue.begin(), queue.end(), orderId));
            if (queue.empty()) {
                asks_.erase(level);
            }
        }
    }
    live_.erase(it);
    return true;
}

double MatchingEngine::bestBid() const {
    return bids_.empty() ? 0.0 : bids_.begin()->first;
}

double MatchingEngine::bestAsk() const {
    return asks_.empty() ? std::numeric_limits<double>::infinity()
                         : asks_.begin()->first;
}

double MatchingEngine::midPrice() const {
    if (bids_.empty() || asks_.empty()) {
        return 0.0;
    }
    return 0.5 * (bestBid() + bestAsk());
}

double MatchingEngine::spread() const {
    if (bids_.empty() || asks_.empty()) {
        return 0.0;
    }
    return bestAsk() - bestBid();
}

double MatchingEngine::microprice() const {
    if (bids_.empty() || asks_.empty()) {
        return midPrice();
    }
    const std::uint64_t bidDepth = aggregateDepth(Side::Bid, 1);
    const std::uint64_t askDepth = aggregateDepth(Side::Ask, 1);
    const double total = static_cast<double>(bidDepth + askDepth);
    if (total == 0.0) {
        return midPrice();
    }
    return (bestAsk() * bidDepth + bestBid() * askDepth) / total;
}

double MatchingEngine::imbalance(std::size_t levels) const {
    const double bid = static_cast<double>(aggregateDepth(Side::Bid, levels));
    const double ask = static_cast<double>(aggregateDepth(Side::Ask, levels));
    return (bid + ask == 0.0) ? 0.0 : (bid - ask) / (bid + ask);
}

std::uint64_t MatchingEngine::aggregateDepth(Side side,
                                             std::size_t levels) const {
    std::uint64_t depth = 0;
    if (side == Side::Bid) {
        std::size_t level = 0;
        for (const auto& entry : bids_) {
            if (level++ >= levels) {
                break;
            }
            for (std::uint64_t id : entry.second) {
                auto order = live_.find(id);
                if (order != live_.end()) {
                    depth += order->second.remaining;
                }
            }
        }
    } else {
        std::size_t level = 0;
        for (const auto& entry : asks_) {
            if (level++ >= levels) {
                break;
            }
            for (std::uint64_t id : entry.second) {
                auto order = live_.find(id);
                if (order != live_.end()) {
                    depth += order->second.remaining;
                }
            }
        }
    }
    return depth;
}

std::uint64_t MatchingEngine::queuePosition(std::uint64_t orderId) const {
    auto orderIt = live_.find(orderId);
    if (orderIt == live_.end()) {
        return 0;
    }
    std::uint64_t position = 0;
    const Order& order = orderIt->second;
    if (order.side == Side::Bid) {
        auto level = bids_.find(order.price);
        if (level == bids_.end()) {
            return 0;
        }
        for (std::uint64_t id : level->second) {
            if (id == orderId) {
                return position;
            }
            auto it = live_.find(id);
            if (it != live_.end()) {
                position += it->second.remaining;
            }
        }
    } else {
        auto level = asks_.find(order.price);
        if (level == asks_.end()) {
            return 0;
        }
        for (std::uint64_t id : level->second) {
            if (id == orderId) {
                return position;
            }
            auto it = live_.find(id);
            if (it != live_.end()) {
                position += it->second.remaining;
            }
        }
    }
    return position;
}

bool MatchingEngine::invariantsValid() const {
    for (const auto& entry : live_) {
        if (entry.second.remaining == 0 ||
            entry.second.remaining > entry.second.quantity) {
            return false;
        }
    }
    if (!bids_.empty() && !asks_.empty() &&
        bids_.begin()->first >= asks_.begin()->first) {
        return false;
    }
    for (const auto& level : bids_) {
        for (std::uint64_t id : level.second) {
            auto it = live_.find(id);
            if (it == live_.end() || it->second.side != Side::Bid ||
                it->second.price != level.first ||
                it->second.remaining == 0) {
                return false;
            }
        }
    }
    for (const auto& level : asks_) {
        for (std::uint64_t id : level.second) {
            auto it = live_.find(id);
            if (it == live_.end() || it->second.side != Side::Ask ||
                it->second.price != level.first ||
                it->second.remaining == 0) {
                return false;
            }
        }
    }
    for (const auto& trade : trades_) {
        if (trade.quantity == 0) {
            return false;
        }
    }
    return true;
}

} // namespace hawkeslob
