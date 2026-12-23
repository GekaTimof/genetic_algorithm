#pragma once

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace iga {

struct Config {
    int dimensions = 32;
    int islands = 16;
    int islandSize = 16;
    int generations = 200;
    int migrationInterval = 20;
    int fraction = 4;
    int threads = 128;
    int elite = 1;
    int metricsInterval = 10;
    int checkpointInterval = 100;
    int algorithm = 0;
    int migrationCount = 0;
    int counterRng = 0;
    int diagnostics = 1;
    int verificationInterval = 1;
    int experiment = 0;
    int fitnessLayout = 0;
    std::uint64_t seed = 20261223;
    double crossoverProbability = 0.9;
    double mutationProbability = 0.01;
    double mutationAmplitude = 1.0;
    double tournamentWinProbability = 0.8;
    int population() const { return islands * islandSize; }
    int perIslandMigrants() const { return migrationCount > 0 ? migrationCount : islandSize / fraction; }
    int migrants() const { return islands * perIslandMigrants(); }
    void validate() const;
    std::string text() const;
    static Config load(const std::string& path);
};

struct PairPlan {
    int candidate[4];
    int parentA;
    int parentB;
    int cutA;
    int cutB;
    int crossover;
};

struct Timings {
    double fitnessMs = 0;
    double selectionMs = 0;
    double variationMs = 0;
    double migrationMs = 0;
};

class Engine {
public:
    explicit Engine(Config config);
    ~Engine();
    Engine(const Engine&) = delete;
    Engine& operator=(const Engine&) = delete;
    const Config& config() const;
    int generation() const;
    void step();
    void migrate();
    void verify() const;
    void verifyDevice() const;
    std::vector<float> population() const;
    std::vector<double> fitness() const;
    std::vector<PairPlan> plans() const;
    std::vector<int> survivors() const;
    std::vector<int> tournaments() const;
    std::vector<int> migrationSlots() const;
    std::vector<int> migrationSources() const;
    std::vector<float> bestSolution() const;
    double bestFound() const;
    int bestGeneration() const;
    void setPopulation(const std::vector<float>& values);
    Timings timings() const;
    void checkpoint(const std::string& path) const;
    static std::unique_ptr<Engine> restore(const std::string& path);

private:
    struct Impl;
    std::unique_ptr<Impl> m_impl;
};

double rastriginCpu(const float* values, int dimensions);
void run(const Config& config, const std::string& outputRoot, const std::string& resume);

}
