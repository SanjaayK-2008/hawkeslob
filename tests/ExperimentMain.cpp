#include "hawkeslob/Experiments.hpp"

#include <iostream>
#include <string>

int main(int argc, char** argv) {
    try {
        const double horizon = argc > 1 ? std::stod(argv[1]) : 300.0;
        const std::size_t seeds = argc > 2
            ? static_cast<std::size_t>(std::stoull(argv[2])) : 10;
        const std::string output = argc > 3 ? argv[3] : "experiment.csv";
        hawkeslob::runReproducibleComparison(horizon, seeds, output);
        std::cout << "Wrote " << output << '\n';
        return 0;
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
