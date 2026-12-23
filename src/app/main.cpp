#include "iga/engine.hpp"

#include <exception>
#include <iostream>
#include <map>
#include <stdexcept>
#include <string>

int main(int argc, char** argv) {
    try {
#ifdef IGA_MODIFIED
        constexpr int algorithm = 1;
#else
        constexpr int algorithm = 0;
#endif
        std::string config = algorithm ? "configs/modified/01_base.cfg" : "configs/classic/full.cfg";
        std::string output = algorithm ? "results/modified" : "results/classic";
        std::string resume;
        std::map<std::string, std::string> overrides;
        for (int i = 1; i < argc; ++i) {
            const std::string argument = argv[i];
            if (argument == "--help") {
                std::cout << "island_ga [--config file] [--output directory] [--resume checkpoint]"
                          << " [--generations N] [--threads P] [--seed S] [--fitness-layout 0|1]\n";
                return 0;
            }
            if (i + 1 == argc) throw std::runtime_error("Missing argument value");
            if (argument == "--config") config = argv[++i];
            else if (argument == "--output") output = argv[++i];
            else if (argument == "--resume") resume = argv[++i];
            else if (argument == "--generations" || argument == "--threads" || argument == "--seed" || argument == "--fitness-layout")
                overrides[argument] = argv[++i];
            else throw std::runtime_error("Unknown argument: " + argument);
        }
        iga::Config cfg;
        if (resume.empty()) {
            cfg = iga::Config::load(config);
            if (cfg.algorithm != algorithm) throw std::runtime_error("Use the executable matching the algorithm in the config");
            auto integer = [&](const std::string& key, int& target) {
                if (!overrides.count(key)) return;
                std::size_t used = 0;
                target = std::stoi(overrides.at(key), &used);
                if (used != overrides.at(key).size()) throw std::runtime_error("Invalid override: " + key);
            };
            integer("--generations", cfg.generations); integer("--threads", cfg.threads); integer("--fitness-layout", cfg.fitnessLayout);
            if (overrides.count("--seed")) {
                const auto value = overrides.at("--seed");
                std::size_t used = 0;
                if (value.empty() || value[0] == '-') throw std::runtime_error("Invalid seed");
                cfg.seed = std::stoull(value, &used);
                if (used != value.size()) throw std::runtime_error("Invalid seed");
            }
            cfg.validate();
        } else if (!overrides.empty()) throw std::runtime_error("Overrides are not allowed when resuming");
        iga::run(cfg, output, resume);
        return 0;
    } catch (const std::exception& error) {
        std::cerr << "FAIL: " << error.what() << '\n';
        return 1;
    }
}
