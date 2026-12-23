#include "iga/engine.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstring>
#include <iterator>
#include <filesystem>
#include <fstream>
#include <functional>
#include <iostream>
#include <limits>
#include <numeric>
#include <set>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
int assertions = 0;
void require(bool condition, const std::string& message) {
    ++assertions;
    if (!condition) throw std::runtime_error(message);
}
void rejects(const std::function<void()>& operation, const std::string& message) {
    bool rejected = false;
    try { operation(); } catch (const std::exception&) { rejected = true; }
    require(rejected, message);
}

void testFitness(int threads) {
    iga::Config cfg;
    cfg.threads = threads;
    iga::Engine engine(cfg);
    const auto initial = engine.population();
    engine.verify();
    const double mean = std::accumulate(initial.begin(), initial.end(), 0.0) / initial.size();
    require(std::abs(mean) < 5, "Initialization mean inconsistent with uniform range");
    require(std::set<float>(initial.begin(), initial.end()).size() > initial.size() / 2, "Initialization lacks variation");
    std::vector<float> values(initial.size());
    const std::array<float, 5> input{0.0f, 1.0f, 0.5f, -100.0f, 100.0f};
    const std::array<double, 5> expected{0.0, 32.0, 648.0, 320000.0, 320000.0};
    for (int i = 0; i < cfg.population(); ++i)
        std::fill_n(values.begin() + i * cfg.dimensions, cfg.dimensions, input[i % input.size()]);
    engine.setPopulation(values);
    const auto fitness = engine.fitness();
    for (int i = 0; i < cfg.population(); ++i)
        require(std::abs(fitness[i] - expected[i % input.size()]) < 1e-8, "Known Rastrigin value failed");
    const auto preserved = engine.population();
    values.front() = 100.01f;
    rejects([&] { engine.setPopulation(values); }, "Out-of-range coordinate accepted");
    values.front() = std::numeric_limits<float>::quiet_NaN();
    rejects([&] { engine.setPopulation(values); }, "NaN coordinate accepted");
    std::fill(values.begin(), values.end(), std::numeric_limits<float>::quiet_NaN());
    rejects([&] { engine.setPopulation(values); }, "Fully nonfinite population accepted");
    require(engine.population() == preserved, "Rejected population changed GPU state");
    rejects([&] { engine.setPopulation({}); }, "Wrong population size accepted");
}

void testSelectionCrossover(int threads, double crossover) {
    iga::Config cfg;
    cfg.threads = threads; cfg.elite = 0; cfg.mutationProbability = 0; cfg.crossoverProbability = crossover;
    iga::Engine engine(cfg);
    auto values = engine.population();
    for (int i = 0; i < cfg.population(); ++i)
        for (int gene = 0; gene < cfg.dimensions; ++gene)
            values[i * cfg.dimensions + gene] = static_cast<float>((i % cfg.islandSize) * 4 + gene * 0.01);
    engine.setPopulation(values);
    const auto fitness = engine.fitness();
    engine.step(); engine.verify();
    const auto output = engine.population();
    const auto plans = engine.plans();
    for (int i = 0; i < cfg.population(); ++i) {
        const auto plan = plans[i / 2];
        const int island = i / cfg.islandSize;
        for (int candidate : plan.candidate)
            require(candidate / cfg.islandSize == island, "Cross-island selection");
        require(plan.candidate[0] != plan.candidate[1] && plan.candidate[2] != plan.candidate[3], "Tournament sampled duplicate competitor");
        require(plan.parentA == (fitness[plan.candidate[0]] <= fitness[plan.candidate[1]] ? plan.candidate[0] : plan.candidate[1]), "Wrong tournament A winner");
        require(plan.parentB == (fitness[plan.candidate[2]] <= fitness[plan.candidate[3]] ? plan.candidate[2] : plan.candidate[3]), "Wrong tournament B winner");
        require(plan.cutA >= 1 && plan.cutA < plan.cutB && plan.cutB < cfg.dimensions, "Invalid two-point cuts");
        require(plan.crossover == static_cast<int>(crossover), "Pc endpoint failed");
        for (int gene = 0; gene < cfg.dimensions; ++gene) {
            const bool exchange = crossover == 1 && gene >= plan.cutA && gene < plan.cutB;
            const int parent = (((i % cfg.islandSize) % 2 != 0) != exchange) ? plan.parentB : plan.parentA;
            require(output[i * cfg.dimensions + gene] == values[parent * cfg.dimensions + gene], "Crossover or Pm=0 mismatch");
        }
    }
}

void testMutation(int threads) {
    iga::Config cfg;
    cfg.threads = threads; cfg.elite = 0; cfg.crossoverProbability = 0; cfg.mutationProbability = 1;
    iga::Engine engine(cfg);
    auto input = engine.population();
    for (std::size_t i = 0; i < input.size(); ++i) input[i] = i % 2 == 0 ? -100.0f : 100.0f;
    engine.setPopulation(input); engine.step(); engine.verify();
    const auto output = engine.population();
    int changed = 0, clipped = 0;
    for (std::size_t i = 0; i < output.size(); ++i) {
        require(std::abs(output[i] - input[i]) <= 1.00001, "Mutation amplitude violated");
        if (output[i] != input[i]) ++changed; else ++clipped;
    }
    require(changed > static_cast<int>(input.size() / 3), "Pm=1 did not mutate enough genes");
    require(clipped > static_cast<int>(input.size() / 3), "Boundary clamping not exercised");
}

void testMigration(int threads, int islands) {
    iga::Config cfg;
    cfg.threads = threads; cfg.islands = islands;
    iga::Engine engine(cfg);
    auto input = engine.population();
    for (int i = 0; i < cfg.population(); ++i)
        for (int gene = 0; gene < cfg.dimensions; ++gene)
            input[i * cfg.dimensions + gene] = static_cast<float>(-99.0 + i * 0.25 + gene * 0.001);
    engine.setPopulation(input);
    for (int iteration = 0; iteration < 12; ++iteration) {
        engine.migrate(); engine.verify();
        const auto slots = engine.migrationSlots();
        const auto sources = engine.migrationSources();
        std::set<int> outgoing(slots.begin(), slots.end()), permutation(sources.begin(), sources.end());
        require(outgoing.size() == static_cast<std::size_t>(cfg.migrants()), "Duplicate outgoing migrants");
        require(permutation.size() == slots.size(), "Migrant mapping not permutation");
        for (int k = 0; k < cfg.migrants(); ++k)
            require(slots[k] / cfg.islandSize != slots[sources[k]] / cfg.islandSize, "Same-island migrant");
    }
}

std::vector<float> testEvolution(int threads) {
    iga::Config cfg;
    cfg.threads = threads; cfg.migrationInterval = 4;
    iga::Engine engine(cfg);
    const auto initialScores = engine.fitness();
    const double initialBest = *std::min_element(initialScores.begin(), initialScores.end());
    double previous = initialBest;
    for (int generation = 0; generation < 20; ++generation) {
        engine.step(); engine.verify();
        const auto scores = engine.fitness();
        const double best = *std::min_element(scores.begin(), scores.end());
        require(best <= previous + 1e-8, "Elitism lost global best");
        previous = best;
    }
    require(previous < initialBest, "No improvement in deterministic evolution test");
    return engine.population();
}

void testCheckpoint(const std::filesystem::path& directory, int counter = 0) {
    iga::Config cfg;
    cfg.counterRng = counter;
    cfg.migrationInterval = 4;
    iga::Engine original(cfg);
    for (int i = 0; i < 7; ++i) original.step();
    const auto path = directory / "generation_7.bin";
    original.checkpoint(path.string());
    auto resumed = iga::Engine::restore(path.string());
    require(original.population() == resumed->population(), "Checkpoint population differs");
    require(original.fitness() == resumed->fitness(), "Checkpoint fitness differs");
    require(resumed->generation() == 7, "Checkpoint generation differs");
    for (int i = 0; i < 17; ++i) { original.step(); resumed->step(); }
    require(original.population() == resumed->population(), "Resume RNG trajectory differs");
    require(original.fitness() == resumed->fitness(), "Resume final fitness differs");
    rejects([&] { original.checkpoint(path.string()); }, "Checkpoint overwritten");
    const auto corrupted = directory / "corrupted.bin";
    std::filesystem::copy_file(path, corrupted);
    std::fstream file(corrupted, std::ios::in | std::ios::out | std::ios::binary);
    file.seekp(20); file.put('\x7f'); file.close();
    rejects([&] { iga::Engine::restore(corrupted.string()); }, "Corrupt checkpoint accepted");
    const auto truncated = directory / "truncated.bin";
    std::ofstream shortFile(truncated, std::ios::binary); shortFile << "IGAC0001"; shortFile.close();
    rejects([&] { iga::Engine::restore(truncated.string()); }, "Truncated checkpoint accepted");
    std::ifstream input(path, std::ios::binary);
    std::vector<char> bytes((std::istreambuf_iterator<char>(input)), std::istreambuf_iterator<char>());
    const std::uint32_t version = 1;
    std::memcpy(bytes.data() + 16, &version, sizeof(version));
    std::uint64_t checksum = 14695981039346656037ull;
    for (std::size_t i = 16; i < bytes.size(); ++i) { checksum ^= static_cast<unsigned char>(bytes[i]); checksum *= 1099511628211ull; }
    std::memcpy(bytes.data() + 8, &checksum, sizeof(checksum));
    const auto incompatible = directory / "incompatible_legacy.bin";
    std::ofstream invalid(incompatible, std::ios::binary);
    invalid.write(bytes.data(), static_cast<std::streamsize>(bytes.size())); invalid.close();
    rejects([&] { iga::Engine::restore(incompatible.string()); }, "Incompatible legacy state layout accepted");
}

void testConfiguration(const std::filesystem::path& directory) {
    iga::Config cfg;
    cfg.dimensions = 2; rejects([&] { cfg.validate(); }, "Dimensions accepted"); cfg.dimensions = 32;
    cfg.threads = 48; rejects([&] { cfg.validate(); }, "Invalid threads accepted"); cfg.threads = 128;
    cfg.fraction = 3; rejects([&] { cfg.validate(); }, "Fraction rounding accepted"); cfg.fraction = 4;
    cfg.mutationProbability = -0.1; rejects([&] { cfg.validate(); }, "Invalid probability accepted"); cfg.mutationProbability = 0.01;
    const auto path = directory / "config.cfg";
    { std::ofstream file(path); file << cfg.text(); }
    require(iga::Config::load(path.string()).text() == cfg.text(), "Config round-trip differs");
    { std::ofstream file(path); file << "threads=16\nthreads=32\n"; }
    rejects([&] { iga::Config::load(path.string()); }, "Duplicate key accepted");
    { std::ofstream file(path); file << "unknown=5\n"; }
    rejects([&] { iga::Config::load(path.string()); }, "Unknown key accepted");
}
}

int main() {
    try {
        const auto stamp = std::chrono::steady_clock::now().time_since_epoch().count();
        const auto directory = std::filesystem::path("test_artifacts") / std::to_string(stamp);
        std::filesystem::create_directories(directory);
        testConfiguration(directory);
        std::vector<float> reference;
        for (int threads : {16, 32, 64, 128, 256}) {
            testFitness(threads);
            testSelectionCrossover(threads, 0);
            testSelectionCrossover(threads, 1);
            testMutation(threads);
            for (int islands : {2, 3, 16}) testMigration(threads, islands);
            const auto population = testEvolution(threads);
            if (reference.empty()) reference = population;
            else require(reference == population, "Different trajectory when only p changes");
            std::cout << "PASS operators, fitness, migration, invariants and evolution; p=" << threads << '\n';
        }
        testCheckpoint(directory);
        std::filesystem::create_directories(directory / "counter");
        testCheckpoint(directory / "counter", 1);
        std::cout << "PASS checkpoint restore, exact RNG continuation and corruption rejection\n"
                  << "PASS " << assertions << " assertions\n";
        return 0;
    } catch (const std::exception& error) {
        std::cerr << "FAIL after " << assertions << " assertions: " << error.what() << '\n';
        return 1;
    }
}
