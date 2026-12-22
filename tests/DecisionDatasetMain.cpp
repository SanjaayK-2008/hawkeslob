#include "hawkeslob/DecisionEngine.hpp"

#include <iostream>
#include <stdexcept>
#include <string>

int main(int argc, char** argv) {
    try {
        const std::uint64_t count =
            argc > 1 ? std::stoull(argv[1]) : 10000;
        const std::uint64_t trajectories =
            argc > 2 ? std::stoull(argv[2]) : 20;
        const std::string path =
            argc > 3 ? argv[3] : "decision_dataset.csv";
        if (!hawkeslob::generateDecisionDataset(
                path, count, trajectories, 20260421)) {
            throw std::runtime_error("Could not generate decision dataset");
        }
        std::cout << "Wrote " << count
                  << " decision states to " << path << '\n';
        return 0;
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
