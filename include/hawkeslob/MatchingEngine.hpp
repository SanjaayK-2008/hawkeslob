#pragma once

#include <cstddef>
#include <cstdint>
#include <deque>
#include <map>
#include <string>
#include <unordered_map>
#include <vector>

namespace hawkeslob {

enum class Side : std::uint8_t { Bid, Ask };
enum class OrderType : std::uint8_t { Limit, Market };
enum class CanonicalEventType : std::uint8_t {
    NewLimit,
    MarketOrder,
    PartialCancellation,
    FullCancellation,
    VisibleExecution,
    HiddenExecution,
    Modification,
    Halt,
    Auction
};

struct InstrumentConfig {
    std::string symbol;
    std::string venue;
    double tickSize = 1.0;
    std::uint64_t lotSize = 1;
};

struct CanonicalMarketEvent {
    InstrumentConfig instrument;
    std::string venue;
    double exchangeTimestamp = 0.0;
    double receiveTimestamp = 0.0;
    std::uint64_t sequenceNumber = 0;
    CanonicalEventType type = CanonicalEventType::NewLimit;
    Side side = Side::Bid;
    std::int64_t priceTicks = 0;
    std::uint64_t quantity = 0;
    std::uint64_t externalOrderId = 0;
    double mark = 1.0;
};

struct Order {
    std::uint64_t id;
    Side side;
    OrderType type;
    double price;
    std::uint64_t quantity;
    std::uint64_t remaining;
    double timestamp;
};

struct Trade {
    std::uint64_t buyOrderId;
    std::uint64_t sellOrderId;
    double price;
    std::uint64_t quantity;
    double timestamp;
};

class MatchingEngine {
public:
    explicit MatchingEngine(double tickSize = 0.01);

    std::uint64_t submitLimit(Side side, double price,
                              std::uint64_t quantity, double timestamp);
    std::uint64_t submitLimitTicks(Side side, std::int64_t priceTicks,
                                   std::uint64_t quantity, double timestamp);
    std::uint64_t submitMarket(Side side, std::uint64_t quantity,
                               double timestamp);
    bool cancel(std::uint64_t orderId);

    double bestBid() const;
    double bestAsk() const;
    double midPrice() const;
    double spread() const;
    double microprice() const;
    double imbalance(std::size_t levels = 5) const;
    std::uint64_t aggregateDepth(Side side, std::size_t levels = 5) const;
    std::uint64_t queuePosition(std::uint64_t orderId) const;
    std::int64_t priceToTicks(double price) const;
    double tickSizeValue() const { return tickSize_; }

    const std::vector<Trade>& trades() const { return trades_; }
    std::size_t liveOrderCount() const { return live_.size(); }
    bool invariantsValid() const;

private:
    using Level = std::deque<std::uint64_t>;

    std::map<double, Level, std::greater<double>> bids_;
    std::map<double, Level> asks_;
    std::unordered_map<std::uint64_t, Order> live_;
    std::vector<Trade> trades_;
    std::uint64_t nextId_ = 1;
    double tickSize_;

    void match(std::uint64_t incomingId, double timestamp);
    Level& askLevel(double price);
    Level& bidLevel(double price);
};

} // namespace hawkeslob
