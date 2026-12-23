#include "iga/engine.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <filesystem>
#include <iostream>
#include <numeric>
#include <set>
#include <stdexcept>
#include <vector>

namespace {
int assertions = 0;
void require(bool condition, const char* message) {
    ++assertions;
    if (!condition) throw std::runtime_error(message);
}

iga::Config configuration(int threads) {
    iga::Config cfg;
    cfg.algorithm = 1; cfg.elite = 0; cfg.counterRng = 1;
    cfg.islandSize = 256; cfg.dimensions = 37; cfg.threads = threads;
    cfg.crossoverProbability = 1; cfg.mutationProbability = 0;
    cfg.migrationInterval = 100;
    return cfg;
}

void testOperators(int threads, double pc, double win) {
    auto cfg = configuration(threads);
    cfg.crossoverProbability = pc; cfg.tournamentWinProbability = win;
    iga::Engine engine(cfg);
    auto input = engine.population();
    for (int i = 0; i < cfg.population(); ++i)
        for (int gene = 0; gene < cfg.dimensions; ++gene)
            input[static_cast<std::size_t>(i) * cfg.dimensions + gene] = static_cast<float>(-90.0 + (i % 256) * 0.2 + gene * 0.001);
    engine.setPopulation(input);
    const auto scores = engine.fitness();
    engine.step(); engine.verify(); engine.verifyDevice();
    const auto competitors = engine.tournaments();
    const auto survivors = engine.survivors();
    const auto plans = engine.plans();
    const auto output = engine.population();
    const int half = cfg.islandSize / 2;
    int betterCount = 0, total = 0, independent = 0, crossed = 0;
    for (int island = 0; island < cfg.islands; ++island) {
        std::set<int> candidates, winners, parents;
        for (int i = 0; i < cfg.islandSize; ++i) {
            const int id = competitors[island * cfg.islandSize + i];
            require(id / cfg.islandSize == island, "Tournament crossed islands");
            candidates.insert(id);
        }
        require(candidates.size() == static_cast<std::size_t>(cfg.islandSize), "Tournament partition repeats an individual");
        for (int i = 0; i < half; ++i) winners.insert(survivors[island * half + i]);
        require(winners.size() == static_cast<std::size_t>(half), "Winners not unique");
        for (int pair = 0; pair < half; ++pair) {
            const int a = competitors[island * cfg.islandSize + 2 * pair];
            const int b = competitors[island * cfg.islandSize + 2 * pair + 1];
            require(winners.count(a) + winners.count(b) == 1, "Not exactly one survivor per tournament");
            const int better = scores[a] <= scores[b] ? a : b;
            betterCount += static_cast<int>(winners.count(better)); ++total;
            if (win == 1) require(winners.count(better) == 1, "Pwin=1 failed");
            if (win == 0) require(winners.count(better) == 0, "Pwin=0 failed");
        }
        for (int i = 0; i < half; ++i)
            for (int gene = 0; gene < cfg.dimensions; ++gene)
                require(output[(island * cfg.islandSize + i) * cfg.dimensions + gene] == input[survivors[island * half + i] * cfg.dimensions + gene], "Survivor changed");
        for (int pair = 0; pair < half / 2; ++pair) {
            const auto plan = plans[island * (half / 2) + pair];
            require(winners.count(plan.parentA) && winners.count(plan.parentB), "Parent not a survivor");
            parents.insert(plan.parentA); parents.insert(plan.parentB);
            crossed += plan.crossover;
            const int firstChild = island * cfg.islandSize + half + 2 * pair;
            for (int child = 0; child < 2; ++child) {
                const int chosen = (child ? plan.cutB : plan.cutA) ? plan.parentB : plan.parentA;
                for (int gene = 0; gene < cfg.dimensions; ++gene) {
                    const float a = input[plan.parentA * cfg.dimensions + gene], b = input[plan.parentB * cfg.dimensions + gene];
                    const float value = output[(firstChild + child) * cfg.dimensions + gene];
                    if (!plan.crossover) require(value == input[chosen * cfg.dimensions + gene], "Non-crossed child must copy one parent for whole chromosome");
                    else require(value >= std::min(a, b) - 1e-5 && value <= std::max(a, b) + 1e-5, "Interval crossover exceeded parent interval");
                }
            }
            if (pc == 1) {
                const double a = input[plan.parentA * cfg.dimensions], b = input[plan.parentB * cfg.dimensions];
                const double r1 = (output[firstChild * cfg.dimensions] - a) / (b - a);
                const double r2 = (output[(firstChild + 1) * cfg.dimensions] - a) / (b - a);
                if (std::abs(r1 + r2 - 1) > 0.01) ++independent;
            }
        }
        require(parents == winners, "Survivor pairing did not use every winner once");
    }
    if (win == 0.8) require(static_cast<double>(betterCount) / total > 0.75 && static_cast<double>(betterCount) / total < 0.85, "80/20 tournament frequency failed");
    if (pc == 1) require(independent > total / 8, "Children unexpectedly share complementary crossover coefficients");
    require(std::abs(2.0 * crossed / total - pc) < 0.06, "Crossover probability frequency failed");
}

void testMutation(int threads) {
    auto cfg = configuration(threads);
    cfg.mutationProbability = 1; cfg.crossoverProbability = 0;
    iga::Engine engine(cfg);
    auto input = engine.population();
    for (int i = 0; i < cfg.population(); ++i)
        for (int gene = 0; gene < cfg.dimensions; ++gene) input[i * cfg.dimensions + gene] = gene % 2 ? -100.0f : 100.0f;
    engine.setPopulation(input); engine.step(); engine.verify();
    const auto output = engine.population();
    int mutated = 0;
    for (int i = 0; i < cfg.population(); ++i)
        for (int gene = 0; gene < cfg.dimensions; ++gene) {
            const auto id = i * cfg.dimensions + gene;
            if (i % cfg.islandSize < cfg.islandSize / 2) require(output[id] == input[id], "Mutation changed survivor");
            else {
                require(std::abs(output[id] - input[id]) <= 1.00001, "Mutation amplitude exceeded");
                mutated += output[id] != input[id];
            }
        }
    require(mutated > cfg.population() * cfg.dimensions / 6, "Offspring mutation not exercised");
}

void testMigration(int threads, int count) {
    auto cfg = configuration(threads);
    cfg.migrationCount = count; cfg.islands = 3;
    iga::Engine engine(cfg);
    auto input = engine.population();
    for (int i = 0; i < cfg.population(); ++i)
        for (int gene = 0; gene < cfg.dimensions; ++gene) input[i * cfg.dimensions + gene] = static_cast<float>(-99 + i * 0.02 + gene * 0.00001);
    engine.setPopulation(input);
    const auto scores = engine.fitness();
    engine.migrate(); engine.verify();
    const auto slots = engine.migrationSlots();
    for (int island = 0; island < cfg.islands; ++island) {
        std::vector<int> sorted(cfg.islandSize);
        std::iota(sorted.begin(), sorted.end(), island * cfg.islandSize);
        std::stable_sort(sorted.begin(), sorted.end(), [&](int a, int b) { return scores[a] < scores[b]; });
        for (int i = 0; i < count / 2; ++i) require(slots[island * count + i] == sorted[i], "Best half of migrants not selected");
        std::set<int> remaining(sorted.begin() + count / 2, sorted.end());
        for (int i = count / 2; i < count; ++i) require(remaining.count(slots[island * count + i]) == 1, "Random migrants overlap best half");
    }
}

void testNoElitism() {
    auto cfg = configuration(128);
    cfg.tournamentWinProbability = 0; cfg.crossoverProbability = 0;
    iga::Engine engine(cfg);
    auto input = engine.population();
    for (int i = 0; i < cfg.population(); ++i)
        std::fill_n(input.begin() + static_cast<std::size_t>(i) * cfg.dimensions, cfg.dimensions, static_cast<float>(i % cfg.islandSize) / 4);
    engine.setPopulation(input); engine.step(); engine.verify();
    const auto scores = engine.fitness();
    require(*std::min_element(scores.begin(), scores.end()) > 0, "Modified population unexpectedly has extra elitism");
    require(engine.bestFound() == 0, "External archive did not retain best independently from population");
}

void testResume(const std::filesystem::path& directory) {
    auto cfg = configuration(128);
    cfg.migrationInterval = 4; cfg.mutationProbability = 0.05;
    iga::Engine engine(cfg);
    for (int i = 0; i < 7; ++i) engine.step();
    const auto checkpoint = directory / "modified.bin";
    engine.checkpoint(checkpoint.string());
    auto resumed = iga::Engine::restore(checkpoint.string());
    require(engine.bestFound() == resumed->bestFound() && engine.bestSolution() == resumed->bestSolution(), "Archive not restored");
    for (int i = 0; i < 10; ++i) { engine.step(); resumed->step(); }
    require(engine.population() == resumed->population(), "Modified resume population differs");
    require(engine.bestSolution() == resumed->bestSolution() && engine.bestFound() == resumed->bestFound(), "Modified resume archive differs");
}

}

int main() {
    try {
        const auto directory = std::filesystem::path("test_artifacts") / ("modified_" + std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()));
        std::filesystem::create_directories(directory);
        std::vector<float> reference;
        for (int p : {16, 32, 64, 128, 256}) {
            testOperators(p, 0, 0.8); testOperators(p, 1, 0.8);
            testOperators(p, 0.5, 0.8); testOperators(p, 0.75, 0.8);
            testOperators(p, 1, 0); testOperators(p, 1, 1);
            testMutation(p);
            for (int count : {26, 64, 128}) testMigration(p, count);
            auto cfg = configuration(p);
            cfg.dimensions = 1000; cfg.islands = 2; cfg.mutationProbability = 0.05; cfg.migrationInterval = 2;
            iga::Engine engine(cfg);
            for (int i = 0; i < 6; ++i) { engine.step(); engine.verify(); }
            const auto scores = engine.fitness();
            require(engine.bestFound() <= *std::min_element(scores.begin(), scores.end()), "Best archive larger than population best");
            const auto population = engine.population();
            if (reference.empty()) reference = population; else require(reference == population, "Modified trajectory depends on p");
            std::cout << "PASS modified operators, 80/20 selection, survivor preservation, migration, n=1000; p=" << p << '\n';
        }
        testNoElitism();
        testResume(directory);
        std::cout << "PASS modified checkpoint and archive; " << assertions << " assertions\n";
        return 0;
    } catch (const std::exception& error) {
        std::cerr << "FAIL after " << assertions << " assertions: " << error.what() << '\n';
        return 1;
    }
}
