#include "iga/engine.hpp"

#include <cuda_runtime.h>
#include <curand_kernel.h>
#include <cub/block/block_reduce.cuh>
#include <cub/block/block_radix_sort.cuh>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <functional>
#include <iomanip>
#include <limits>
#include <map>
#include <set>
#include <sstream>
#include <stdexcept>
#include <utility>

namespace iga {
namespace {
using Rng = curandStatePhilox4_32_10_t;
constexpr double PI = 3.1415926535897932384626433832795;

void check(cudaError_t status) {
    if (status != cudaSuccess) throw std::runtime_error(cudaGetErrorString(status));
}

void validateCoordinates(const std::vector<float>& values) {
    for (float value : values)
        if (!std::isfinite(value) || value < -100 || value > 100) throw std::runtime_error("Invalid population coordinate");
}

template<class T> class Buffer {
public:
    explicit Buffer(std::size_t size) : size(size) {
        check(cudaMalloc(reinterpret_cast<void**>(&data), size * sizeof(T)));
    }
    ~Buffer() { cudaFree(data); }
    Buffer(const Buffer&) = delete;
    Buffer& operator=(const Buffer&) = delete;
    std::vector<T> host() const {
        std::vector<T> result(size);
        check(cudaMemcpy(result.data(), data, size * sizeof(T), cudaMemcpyDeviceToHost));
        return result;
    }
    void upload(const std::vector<T>& values) {
        if (values.size() != size) throw std::runtime_error("Buffer size mismatch");
        check(cudaMemcpy(data, values.data(), size * sizeof(T), cudaMemcpyHostToDevice));
    }
    T* data = nullptr;
    std::size_t size;
};

class Timer {
public:
    Timer() {
        check(cudaEventCreate(&start));
        const auto status = cudaEventCreate(&stop);
        if (status != cudaSuccess) { cudaEventDestroy(start); check(status); }
    }
    ~Timer() { cudaEventDestroy(start); cudaEventDestroy(stop); }
    double measure(const std::function<void()>& operation) {
        check(cudaEventRecord(start));
        operation();
        check(cudaGetLastError());
        check(cudaEventRecord(stop));
        check(cudaEventSynchronize(stop));
        float elapsed = 0;
        check(cudaEventElapsedTime(&elapsed, start, stop));
        return elapsed;
    }
private:
    cudaEvent_t start{}, stop{};
};

__device__ double uniform(Rng& state) {
    return static_cast<double>(curand(&state)) * (1.0 / 4294967296.0);
}

__device__ int randomIndex(Rng& state, int bound) {
    const auto limit = static_cast<unsigned>(bound);
    const unsigned threshold = (0u - limit) % limit;
    unsigned value;
    do { value = curand(&state); } while (value < threshold);
    return static_cast<int>(value % limit);
}

__global__ void initializeStates(Rng* states, int count, unsigned long long seed, unsigned long long base) {
    const int i = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    if (i < count) curand_init(seed, base + static_cast<unsigned long long>(i), 0, states + i);
}

__global__ void initializePopulation(float* population, Rng* states, int count, Config cfg) {
    const int i = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    if (i < count) {
        Rng state;
        if (cfg.counterRng) curand_init(cfg.seed, static_cast<unsigned long long>(i), 0, &state);
        else state = states[i];
        population[i] = static_cast<float>(-100.0 + 200.0 * uniform(state));
        if (!cfg.counterRng) states[i] = state;
    }
}

__device__ double term(double x, int* invalid) {
    if (!isfinite(x) || x < -100 || x > 100) atomicExch(invalid, 1);
    return x * x - 10.0 * cos(2.0 * PI * x) + 10.0;
}

template<int P> __global__ void evaluate(const float* population, double* fitness, int dimensions, int* invalid) {
    using Reduction = cub::BlockReduce<double, P>;
    __shared__ typename Reduction::TempStorage storage;
    double sum = 0;
    for (int gene = static_cast<int>(threadIdx.x); gene < dimensions; gene += P)
        sum += term(population[static_cast<std::size_t>(blockIdx.x) * dimensions + gene], invalid);
    const double result = Reduction(storage).Sum(sum);
    if (threadIdx.x == 0) {
        fitness[blockIdx.x] = result;
        if (!isfinite(result)) atomicExch(invalid, 1);
    }
}

__global__ void evaluateSerial(const float* population, double* fitness, int dimensions, int count, int* invalid) {
    const int id = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    if (id >= count) return;
    double sum = 0;
    for (int gene = 0; gene < dimensions; ++gene)
        sum += term(population[static_cast<std::size_t>(id) * dimensions + gene], invalid);
    fitness[id] = sum;
    if (!isfinite(sum)) atomicExch(invalid, 1);
}

struct Candidate { double value; int index; };
struct Minimum {
    __device__ Candidate operator()(Candidate a, Candidate b) const {
        return b.value < a.value || (b.value == a.value && b.index < a.index) ? b : a;
    }
};

template<int P> __global__ void updateArchive(const float* population, const double* scores, float* archive,
                                             double* archiveScores, int* archiveGenerations, Config cfg, int generation) {
    using Reduction = cub::BlockReduce<Candidate, P>;
    __shared__ typename Reduction::TempStorage storage;
    __shared__ int index;
    const int island = static_cast<int>(blockIdx.x);
    Candidate local{1.7976931348623157e308, 2147483647};
    for (int i = static_cast<int>(threadIdx.x); i < cfg.islandSize; i += P) {
        const int id = island * cfg.islandSize + i;
        local = Minimum{}(local, Candidate{scores[id], id});
    }
    const Candidate best = Reduction(storage).Reduce(local, Minimum{});
    if (threadIdx.x == 0) {
        index = best.value < archiveScores[island] ? best.index : -1;
        if (index >= 0) { archiveScores[island] = best.value; archiveGenerations[island] = generation; }
    }
    __syncthreads();
    if (index >= 0)
        for (int gene = static_cast<int>(threadIdx.x); gene < cfg.dimensions; gene += P)
            archive[island * cfg.dimensions + gene] = population[static_cast<std::size_t>(index) * cfg.dimensions + gene];
}

__global__ void selectParents(const double* fitness, PairPlan* plans, int* best,
                              Rng* states, Config config) {
    const int island = static_cast<int>(blockIdx.x);
    const int first = island * config.islandSize;
    if (threadIdx.x == 0) {
        int winner = first;
        for (int i = 1; i < config.islandSize; ++i)
            if (fitness[first + i] < fitness[winner]) winner = first + i;
        best[island] = winner;
    }
    for (int pair = static_cast<int>(threadIdx.x); pair < config.islandSize / 2; pair += blockDim.x) {
        const int id = island * (config.islandSize / 2) + pair;
        auto state = states[id];
        PairPlan plan{};
        for (int parent = 0; parent < 2; ++parent) {
            const int a = randomIndex(state, config.islandSize);
            int b = randomIndex(state, config.islandSize - 1);
            if (b >= a) ++b;
            plan.candidate[2 * parent] = first + a;
            plan.candidate[2 * parent + 1] = first + b;
        }
        plan.parentA = fitness[plan.candidate[0]] <= fitness[plan.candidate[1]] ? plan.candidate[0] : plan.candidate[1];
        plan.parentB = fitness[plan.candidate[2]] <= fitness[plan.candidate[3]] ? plan.candidate[2] : plan.candidate[3];
        int a = 1 + randomIndex(state, config.dimensions - 1);
        int b = 1 + randomIndex(state, config.dimensions - 2);
        if (b >= a) ++b;
        plan.cutA = a < b ? a : b;
        plan.cutB = a < b ? b : a;
        plan.crossover = uniform(state) < config.crossoverProbability;
        plans[id] = plan;
        states[id] = state;
    }
}

__global__ void reproduce(const float* input, float* output, const PairPlan* plans,
                          const int* best, Rng* states, Config config, int generation) {
    const int child = static_cast<int>(blockIdx.x);
    const int island = child / config.islandSize;
    const int local = child % config.islandSize;
    const auto plan = plans[island * (config.islandSize / 2) + local / 2];
    for (int gene = static_cast<int>(threadIdx.x); gene < config.dimensions; gene += blockDim.x) {
        const auto index = static_cast<std::size_t>(child) * config.dimensions + gene;
        if (local < config.elite) {
            output[index] = input[static_cast<std::size_t>(best[island]) * config.dimensions + gene];
            continue;
        }
        const bool exchange = plan.crossover && gene >= plan.cutA && gene < plan.cutB;
        const bool useB = ((local % 2) != 0) != exchange;
        const int parent = useB ? plan.parentB : plan.parentA;
        double value = input[static_cast<std::size_t>(parent) * config.dimensions + gene];
        Rng state;
        if (config.counterRng) curand_init(config.seed, index, 1ull + 3ull * generation, &state);
        else state = states[index];
        const double probability = uniform(state);
        const double delta = config.mutationAmplitude * (2.0 * uniform(state) - 1.0);
        if (probability < config.mutationProbability) value += delta;
        output[index] = static_cast<float>(fmin(100.0, fmax(-100.0, value)));
        if (!config.counterRng) states[index] = state;
    }
}

#include "modified.cuh"

__global__ void planMigration(int* scratch, const int* ranked, int* slots, int* sources, Rng* rng, Config config) {
    if (blockIdx.x != 0 || threadIdx.x != 0) return;
    auto state = *rng;
    const int perIsland = config.migrationCount > 0 ? config.migrationCount : config.islandSize / config.fraction;
    const int preserve = config.algorithm ? perIsland / 2 : 0;
    for (int island = 0; island < config.islands; ++island) {
        int* indices = scratch + island * config.islandSize;
        for (int i = 0; i < config.islandSize; ++i) indices[i] = config.algorithm ? ranked[island * config.islandSize + i] : i;
        for (int i = config.islandSize - 1; i > preserve; --i) {
            const int j = preserve + randomIndex(state, i - preserve + 1);
            const int value = indices[i]; indices[i] = indices[j]; indices[j] = value;
        }
        for (int k = 0; k < perIsland; ++k) slots[island * perIsland + k] = island * config.islandSize + indices[k];
    }
    const int count = config.islands * perIsland;
    for (int i = 0; i < count; ++i) sources[i] = i;
    for (int i = count - 1; i > 0; --i) {
        const int j = randomIndex(state, i + 1);
        const int value = sources[i]; sources[i] = sources[j]; sources[j] = value;
    }
    for (int i = 0; i < count; ++i) {
        if (sources[i] / perIsland != i / perIsland) continue;
        const int start = randomIndex(state, count);
        for (int offset = 0; offset < count; ++offset) {
            const int j = (start + offset) % count;
            if (sources[j] / perIsland != i / perIsland && sources[i] / perIsland != j / perIsland) {
                const int value = sources[i]; sources[i] = sources[j]; sources[j] = value;
                break;
            }
        }
    }
    *rng = state;
}

__global__ void gatherMigrants(const float* population, float* pool, const int* slots, int dimensions) {
    const int migrant = static_cast<int>(blockIdx.x);
    for (int gene = static_cast<int>(threadIdx.x); gene < dimensions; gene += blockDim.x)
        pool[static_cast<std::size_t>(migrant) * dimensions + gene] = population[static_cast<std::size_t>(slots[migrant]) * dimensions + gene];
}

__global__ void scatterMigrants(float* population, const float* pool, const int* slots, const int* sources, int dimensions) {
    const int migrant = static_cast<int>(blockIdx.x);
    for (int gene = static_cast<int>(threadIdx.x); gene < dimensions; gene += blockDim.x)
        population[static_cast<std::size_t>(slots[migrant]) * dimensions + gene] = pool[static_cast<std::size_t>(sources[migrant]) * dimensions + gene];
}

Config parseConfig(std::istream& stream) {
    Config config;
    std::map<std::string, int*> integers{
        {"dimensions", &config.dimensions}, {"islands", &config.islands}, {"island_size", &config.islandSize},
        {"generations", &config.generations}, {"migration_interval", &config.migrationInterval},
        {"fraction", &config.fraction}, {"threads", &config.threads}, {"elite", &config.elite},
        {"metrics_interval", &config.metricsInterval}, {"checkpoint_interval", &config.checkpointInterval},
        {"migration_count", &config.migrationCount}, {"counter_rng", &config.counterRng}, {"diagnostics", &config.diagnostics},
        {"verification_interval", &config.verificationInterval}, {"experiment", &config.experiment}, {"fitness_layout", &config.fitnessLayout}};
    std::map<std::string, double*> reals{{"crossover_probability", &config.crossoverProbability},
        {"mutation_probability", &config.mutationProbability}, {"mutation_amplitude", &config.mutationAmplitude},
        {"tournament_win_probability", &config.tournamentWinProbability}};
    std::set<std::string> seen;
    std::string line;
    while (std::getline(stream, line)) {
        if (line.empty() || line[0] == '#') continue;
        const auto separator = line.find('=');
        if (separator == std::string::npos) throw std::runtime_error("Expected key=value: " + line);
        const auto key = line.substr(0, separator);
        const auto value = line.substr(separator + 1);
        if (!seen.insert(key).second) throw std::runtime_error("Duplicate key: " + key);
        std::size_t used = 0;
        if (integers.count(key)) *integers.at(key) = std::stoi(value, &used);
        else if (reals.count(key)) *reals.at(key) = std::stod(value, &used);
        else if (key == "algorithm") {
            if (value != "classic" && value != "modified") throw std::runtime_error("algorithm must be classic or modified");
            config.algorithm = value == "modified"; used = value.size();
        }
        else if (key == "seed") {
            if (value.empty() || value[0] == '-') throw std::runtime_error("Invalid seed");
            config.seed = std::stoull(value, &used);
        } else throw std::runtime_error("Unknown config key: " + key);
        if (used != value.size()) throw std::runtime_error("Invalid numeric value: " + value);
    }
    config.validate();
    return config;
}

template<class T> void append(std::vector<char>& bytes, const T* values, std::size_t count) {
    const auto* start = reinterpret_cast<const char*>(values);
    bytes.insert(bytes.end(), start, start + count * sizeof(T));
}

std::uint64_t checksum(const std::vector<char>& bytes) {
    std::uint64_t value = 14695981039346656037ull;
    for (const unsigned char byte : bytes) { value ^= byte; value *= 1099511628211ull; }
    return value;
}
}

void Config::validate() const {
    if (dimensions < 3 || dimensions > 100000 || islands < 2 || islands > 1024 || islandSize < 4 || islandSize > 65536 || islandSize % 2 != 0)
        throw std::runtime_error("Invalid population dimensions or islands (even island_size >= 4 required)");
    if (static_cast<std::uint64_t>(dimensions) * islands * islandSize > 16000000ull)
        throw std::runtime_error("Population exceeds implementation memory limit of 16000000 genes");
    if (migrationCount < 0 || migrationCount >= islandSize)
        throw std::runtime_error("migration_count must be zero or less than island_size");
    if (migrationCount == 0 && (fraction < 2 || fraction > islandSize || islandSize % fraction != 0))
        throw std::runtime_error("fraction must divide island_size exactly and be >= 2");
    if (algorithm != 0 && algorithm != 1) throw std::runtime_error("Invalid algorithm");
    if (algorithm && (islandSize > 256 || islandSize % 4 != 0 || elite != 0 || perIslandMigrants() % 2 != 0))
        throw std::runtime_error("Modified algorithm requires island_size divisible by 4 and <=256; even migration count; elite=0");
    for (int flag : {counterRng, diagnostics, fitnessLayout})
        if (flag != 0 && flag != 1) throw std::runtime_error("Boolean setting must be 0 or 1");
    if (generations < 1 || migrationInterval < 1 || metricsInterval < 1 || checkpointInterval < 1 || verificationInterval < 1)
        throw std::runtime_error("Intervals and generations must be positive");
    if (threads != 16 && threads != 32 && threads != 64 && threads != 128 && threads != 256)
        throw std::runtime_error("threads must be 16,32,64,128,256");
    if (elite != 0 && elite != 1) throw std::runtime_error("elite must be 0 or 1");
    for (double probability : {crossoverProbability, mutationProbability, tournamentWinProbability})
        if (!std::isfinite(probability) || probability < 0 || probability > 1) throw std::runtime_error("Invalid probability");
    if (!std::isfinite(mutationAmplitude) || mutationAmplitude < 0 || mutationAmplitude > 200)
        throw std::runtime_error("mutation_amplitude must be in [0,200]");
}

std::string Config::text() const {
    std::ostringstream out;
    out << std::setprecision(17)
        << "dimensions=" << dimensions << "\nislands=" << islands << "\nisland_size=" << islandSize
        << "\ngenerations=" << generations << "\nmigration_interval=" << migrationInterval << "\nfraction=" << fraction
        << "\nthreads=" << threads << "\nseed=" << seed << "\ncrossover_probability=" << crossoverProbability
        << "\nmutation_probability=" << mutationProbability << "\nmutation_amplitude=" << mutationAmplitude
        << "\nelite=" << elite << "\nmetrics_interval=" << metricsInterval << "\ncheckpoint_interval=" << checkpointInterval
        << "\nalgorithm=" << (algorithm ? "modified" : "classic") << "\nmigration_count=" << migrationCount
        << "\ncounter_rng=" << counterRng << "\ndiagnostics=" << diagnostics << "\nverification_interval=" << verificationInterval
        << "\nexperiment=" << experiment << "\nfitness_layout=" << fitnessLayout << "\ntournament_win_probability=" << tournamentWinProbability << '\n';
    return out.str();
}

Config Config::load(const std::string& path) {
    std::ifstream stream(path);
    if (!stream) throw std::runtime_error("Cannot open config: " + path);
    return parseConfig(stream);
}

double rastriginCpu(const float* values, int dimensions) {
    double sum = 0;
    for (int i = 0; i < dimensions; ++i) {
        const double x = values[i];
        sum += x * x - 10.0 * std::cos(2 * PI * x) + 10.0;
    }
    return sum;
}

struct Engine::Impl {
    explicit Impl(Config value) : cfg(value), genes(static_cast<std::size_t>(cfg.population()) * cfg.dimensions),
        rngOffset(cfg.counterRng ? 0 : genes), current(genes), next(genes), scores(cfg.population()),
        rng(rngOffset + cfg.population() / 2 + cfg.islands + 1), pairs(cfg.population() / 2), best(cfg.islands),
        scratch(cfg.population()), ranked(cfg.population()), winners(cfg.population() / 2), competitors(cfg.population()),
        slots(cfg.migrants()), sources(cfg.migrants()), pool(static_cast<std::size_t>(cfg.migrants()) * cfg.dimensions),
        archive(static_cast<std::size_t>(cfg.islands) * cfg.dimensions), archiveScores(cfg.islands), archiveGenerations(cfg.islands), invalid(1) {
        const int stateCount = static_cast<int>(rng.size);
        check(cudaMemset(rng.data, 0, rng.size * sizeof(Rng)));
        initializeStates<<<(stateCount + cfg.threads - 1) / cfg.threads, cfg.threads>>>(rng.data, stateCount, cfg.seed, cfg.counterRng ? genes : 0);
        check(cudaGetLastError());
        initializePopulation<<<(genes + cfg.threads - 1) / cfg.threads, cfg.threads>>>(current.data, rng.data, static_cast<int>(genes), cfg);
        check(cudaGetLastError());
        check(cudaMemset(pairs.data, 0, pairs.size * sizeof(PairPlan)));
        check(cudaMemset(invalid.data, 0, sizeof(int)));
        archiveScores.upload(std::vector<double>(cfg.islands, std::numeric_limits<double>::infinity()));
        check(cudaDeviceSynchronize());
        evaluateNow();
    }
    template<int P> void evaluateTyped() {
        if (cfg.fitnessLayout)
            evaluateSerial<<<(cfg.population() + P - 1) / P, P>>>(current.data, scores.data, cfg.dimensions, cfg.population(), invalid.data);
        else evaluate<P><<<cfg.population(), P>>>(current.data, scores.data, cfg.dimensions, invalid.data);
        check(cudaGetLastError());
        updateArchive<P><<<cfg.islands, P>>>(current.data, scores.data, archive.data, archiveScores.data, archiveGenerations.data, cfg, generation);
    }
    void evaluateNow() {
        times.fitnessMs += timer.measure([&] {
            switch (cfg.threads) {
                case 16: evaluateTyped<16>(); break;
                case 32: evaluateTyped<32>(); break;
                case 64: evaluateTyped<64>(); break;
                case 128: evaluateTyped<128>(); break;
                case 256: evaluateTyped<256>(); break;
            }
        });
    }
    Config cfg;
    std::size_t genes, rngOffset;
    Buffer<float> current, next;
    Buffer<double> scores;
    Buffer<Rng> rng;
    Buffer<PairPlan> pairs;
    Buffer<int> best, scratch, ranked, winners, competitors, slots, sources;
    Buffer<float> pool, archive;
    Buffer<double> archiveScores;
    Buffer<int> archiveGenerations, invalid;
    Timer timer;
    Timings times;
    int generation = 0;
};

Engine::Engine(Config config) {
    config.validate();
    m_impl = std::make_unique<Impl>(config);
}
Engine::~Engine() = default;
const Config& Engine::config() const { return m_impl->cfg; }
int Engine::generation() const { return m_impl->generation; }
std::vector<float> Engine::population() const { return m_impl->current.host(); }
std::vector<double> Engine::fitness() const { return m_impl->scores.host(); }
std::vector<PairPlan> Engine::plans() const {
    auto result = m_impl->pairs.host();
    if (config().algorithm) result.resize(config().population() / 4);
    return result;
}
std::vector<int> Engine::survivors() const { return m_impl->winners.host(); }
std::vector<int> Engine::tournaments() const { return m_impl->competitors.host(); }
std::vector<int> Engine::migrationSlots() const { return m_impl->slots.host(); }
std::vector<int> Engine::migrationSources() const { return m_impl->sources.host(); }
Timings Engine::timings() const { return m_impl->times; }

double Engine::bestFound() const {
    const auto scores = m_impl->archiveScores.host();
    return *std::min_element(scores.begin(), scores.end());
}

int Engine::bestGeneration() const {
    const auto scores = m_impl->archiveScores.host();
    const auto index = std::min_element(scores.begin(), scores.end()) - scores.begin();
    return m_impl->archiveGenerations.host()[static_cast<std::size_t>(index)];
}

std::vector<float> Engine::bestSolution() const {
    const auto scores = m_impl->archiveScores.host();
    const auto index = std::min_element(scores.begin(), scores.end()) - scores.begin();
    const auto genes = m_impl->archive.host();
    const auto first = genes.begin() + index * config().dimensions;
    return {first, first + config().dimensions};
}

void Engine::verifyDevice() const {
    if (m_impl->invalid.host().front()) throw std::runtime_error("GPU coordinate/fitness invariant failed");
}

void Engine::setPopulation(const std::vector<float>& values) {
    if (values.size() != m_impl->genes) throw std::runtime_error("Population size mismatch");
    validateCoordinates(values);
    m_impl->current.upload(values);
    check(cudaMemset(m_impl->invalid.data, 0, sizeof(int)));
    m_impl->archiveScores.upload(std::vector<double>(config().islands, std::numeric_limits<double>::infinity()));
    m_impl->evaluateNow();
    verify();
}

void Engine::verify() const {
    const auto values = population();
    const auto scores = fitness();
    if (values.size() != static_cast<std::size_t>(config().population()) * config().dimensions || scores.size() != static_cast<std::size_t>(config().population()))
        throw std::runtime_error("Population size invariant failed");
    for (float value : values)
        if (!std::isfinite(value) || value < -100 || value > 100) throw std::runtime_error("Coordinate invariant failed");
    for (int i = 0; i < config().population(); ++i) {
        const double expected = rastriginCpu(values.data() + static_cast<std::size_t>(i) * config().dimensions, config().dimensions);
        if (!std::isfinite(scores[i]) || std::abs(scores[i] - expected) > 1e-8 * std::max(1.0, expected))
            throw std::runtime_error("CPU/GPU fitness invariant failed");
    }
}

void Engine::migrate() {
    auto& d = *m_impl;
    const auto before = d.cfg.diagnostics ? population() : std::vector<float>{};
    d.times.migrationMs += d.timer.measure([&] {
        if (d.cfg.algorithm) {
            switch (d.cfg.threads) {
                case 16: rankIsland<16><<<d.cfg.islands, 16>>>(d.scores.data, d.ranked.data, d.cfg.islandSize); break;
                case 32: rankIsland<32><<<d.cfg.islands, 32>>>(d.scores.data, d.ranked.data, d.cfg.islandSize); break;
                case 64: rankIsland<64><<<d.cfg.islands, 64>>>(d.scores.data, d.ranked.data, d.cfg.islandSize); break;
                case 128: rankIsland<128><<<d.cfg.islands, 128>>>(d.scores.data, d.ranked.data, d.cfg.islandSize); break;
                case 256: rankIsland<256><<<d.cfg.islands, 256>>>(d.scores.data, d.ranked.data, d.cfg.islandSize); break;
            }
            check(cudaGetLastError());
        }
        planMigration<<<1, d.cfg.threads>>>(d.scratch.data, d.ranked.data, d.slots.data, d.sources.data, d.rng.data + d.rng.size - 1, d.cfg);
        check(cudaGetLastError());
        gatherMigrants<<<d.cfg.migrants(), d.cfg.threads>>>(d.current.data, d.pool.data, d.slots.data, d.cfg.dimensions);
        check(cudaGetLastError());
        scatterMigrants<<<d.cfg.migrants(), d.cfg.threads>>>(d.current.data, d.pool.data, d.slots.data, d.sources.data, d.cfg.dimensions);
    });
    const auto slots = migrationSlots();
    const auto sources = migrationSources();
    const auto after = d.cfg.diagnostics ? population() : std::vector<float>{};
    std::vector<int> expected(d.cfg.population());
    for (int i = 0; i < d.cfg.population(); ++i) expected[i] = i;
    std::set<int> uniqueSlots(slots.begin(), slots.end()), uniqueSources(sources.begin(), sources.end());
    if (uniqueSlots.size() != slots.size() || uniqueSources.size() != sources.size()) throw std::runtime_error("Duplicate migrant");
    std::vector<int> counts(d.cfg.islands, 0);
    for (int k = 0; k < d.cfg.migrants(); ++k) {
        if (slots[k] < 0 || slots[k] >= d.cfg.population() || sources[k] < 0 || sources[k] >= d.cfg.migrants())
            throw std::runtime_error("Migration index out of bounds");
        const int source = slots[sources[k]];
        if (slots[k] / d.cfg.islandSize == source / d.cfg.islandSize) throw std::runtime_error("Migrant returned to origin");
        ++counts[slots[k] / d.cfg.islandSize];
        expected[slots[k]] = source;
    }
    for (int count : counts) if (count != d.cfg.perIslandMigrants()) throw std::runtime_error("Island migrant count mismatch");
    for (int i = 0; d.cfg.diagnostics && i < d.cfg.population(); ++i)
        if (std::memcmp(after.data() + static_cast<std::size_t>(i) * d.cfg.dimensions,
                        before.data() + static_cast<std::size_t>(expected[i]) * d.cfg.dimensions,
                        d.cfg.dimensions * sizeof(float)) != 0)
            throw std::runtime_error("Migration changed or lost individual");
    d.evaluateNow();
}

void Engine::step() {
    auto& d = *m_impl;
    d.times.selectionMs += d.timer.measure([&] {
        if (d.cfg.algorithm)
            selectModified<<<d.cfg.islands, d.cfg.threads>>>(d.scores.data, d.pairs.data, d.winners.data, d.competitors.data,
                d.rng.data + d.rngOffset, d.rng.data + d.rngOffset + d.cfg.population() / 2, d.cfg);
        else selectParents<<<d.cfg.islands, d.cfg.threads>>>(d.scores.data, d.pairs.data, d.best.data, d.rng.data + d.rngOffset, d.cfg);
    });
    d.times.variationMs += d.timer.measure([&] {
        if (d.cfg.algorithm)
            reproduceModified<<<d.cfg.population(), d.cfg.threads>>>(d.current.data, d.next.data, d.pairs.data, d.winners.data, d.rng.data, d.cfg, d.generation);
        else reproduce<<<d.cfg.population(), d.cfg.threads>>>(d.current.data, d.next.data, d.pairs.data, d.best.data, d.rng.data, d.cfg, d.generation);
    });
    std::swap(d.current.data, d.next.data);
    ++d.generation;
    d.evaluateNow();
    if (d.generation % d.cfg.migrationInterval == 0) migrate();
}

void Engine::checkpoint(const std::string& path) const {
    auto& d = *m_impl;
    const auto text = d.cfg.text();
    const auto genes = population();
    const auto states = d.rng.host();
    std::vector<char> bytes;
    const std::uint32_t version = 2, stateSize = sizeof(Rng), configSize = static_cast<std::uint32_t>(text.size());
    int runtime = 0;
    check(cudaRuntimeGetVersion(&runtime));
    append(bytes, &version, 1); append(bytes, &stateSize, 1); append(bytes, &runtime, 1);
    append(bytes, &d.generation, 1); append(bytes, &d.times, 1); append(bytes, &configSize, 1);
    append(bytes, text.data(), text.size()); append(bytes, genes.data(), genes.size()); append(bytes, states.data(), states.size());
    const auto archive = d.archive.host();
    const auto archiveScores = d.archiveScores.host();
    const auto archiveGenerations = d.archiveGenerations.host();
    append(bytes, archive.data(), archive.size()); append(bytes, archiveScores.data(), archiveScores.size());
    append(bytes, archiveGenerations.data(), archiveGenerations.size());
    const auto sum = checksum(bytes);
    const auto temporary = path + ".tmp";
    if (std::filesystem::exists(path) || std::filesystem::exists(temporary)) throw std::runtime_error("Checkpoint already exists: " + path);
    std::ofstream out(temporary, std::ios::binary);
    out.exceptions(std::ios::failbit | std::ios::badbit);
    out.write("IGAC0001", 8);
    out.write(reinterpret_cast<const char*>(&sum), sizeof(sum));
    out.write(bytes.data(), static_cast<std::streamsize>(bytes.size()));
    out.flush(); out.close();
    std::filesystem::rename(temporary, path);
}

std::unique_ptr<Engine> Engine::restore(const std::string& path) {
    std::ifstream in(path, std::ios::binary);
    if (!in) throw std::runtime_error("Cannot open checkpoint");
    const auto size = std::filesystem::file_size(path);
    if (size < 64 || size > 2000000000ull) throw std::runtime_error("Invalid checkpoint size");
    std::array<char, 8> magic{};
    std::uint64_t storedSum = 0;
    in.read(magic.data(), magic.size());
    in.read(reinterpret_cast<char*>(&storedSum), sizeof(storedSum));
    std::vector<char> bytes(static_cast<std::size_t>(size - 16));
    in.read(bytes.data(), static_cast<std::streamsize>(bytes.size()));
    if (!in || std::memcmp(magic.data(), "IGAC0001", 8) != 0 || checksum(bytes) != storedSum) throw std::runtime_error("Checkpoint integrity check failed");
    std::size_t offset = 0;
    auto take = [&](void* output, std::size_t count) {
        if (count > bytes.size() - offset) throw std::runtime_error("Truncated checkpoint");
        std::memcpy(output, bytes.data() + offset, count); offset += count;
    };
    std::uint32_t version, stateSize, configSize;
    int runtime, generation, activeRuntime;
    Timings times;
    take(&version, sizeof(version)); take(&stateSize, sizeof(stateSize)); take(&runtime, sizeof(runtime));
    take(&generation, sizeof(generation)); take(&times, sizeof(times)); take(&configSize, sizeof(configSize));
    check(cudaRuntimeGetVersion(&activeRuntime));
    if ((version != 1 && version != 2) || stateSize != sizeof(Rng) || runtime != activeRuntime || configSize > 16384 || configSize > bytes.size() - offset)
        throw std::runtime_error("Incompatible checkpoint/toolkit");
    std::string text(configSize, '\0'); take(text.data(), configSize);
    std::istringstream stream(text);
    const auto cfg = parseConfig(stream);
    if (version == 1 && (cfg.counterRng || cfg.algorithm)) throw std::runtime_error("Incompatible legacy checkpoint configuration");
    if (generation < 0 || generation > cfg.generations) throw std::runtime_error("Invalid checkpoint generation");
    auto engine = std::make_unique<Engine>(cfg);
    auto& d = *engine->m_impl;
    std::vector<float> genes(d.genes);
    auto states = d.rng.host();
    const std::size_t stateCount = version == 1 ? d.genes + cfg.population() / 2 + 1 : d.rng.size;
    if (stateCount > states.size()) throw std::runtime_error("Checkpoint RNG state count mismatch");
    take(genes.data(), genes.size() * sizeof(float)); take(states.data(), stateCount * sizeof(Rng));
    if (version == 1) states.back() = states[stateCount - 1];
    validateCoordinates(genes);
    d.current.upload(genes); d.rng.upload(states); d.generation = generation;
    d.archiveScores.upload(std::vector<double>(cfg.islands, std::numeric_limits<double>::infinity()));
    d.evaluateNow();
    if (version == 2) {
        std::vector<float> archive(d.archive.size);
        std::vector<double> archiveScores(cfg.islands);
        std::vector<int> archiveGenerations(cfg.islands);
        take(archive.data(), archive.size() * sizeof(float)); take(archiveScores.data(), archiveScores.size() * sizeof(double));
        take(archiveGenerations.data(), archiveGenerations.size() * sizeof(int));
        validateCoordinates(archive);
        for (int island = 0; island < cfg.islands; ++island) {
            const double expected = rastriginCpu(archive.data() + island * cfg.dimensions, cfg.dimensions);
            if (!std::isfinite(archiveScores[island]) || std::abs(archiveScores[island] - expected) > 1e-8 * std::max(1.0, expected)
                || archiveGenerations[island] < 0 || archiveGenerations[island] > generation)
                throw std::runtime_error("Invalid checkpoint archive");
        }
        d.archive.upload(archive); d.archiveScores.upload(archiveScores); d.archiveGenerations.upload(archiveGenerations);
    }
    if (offset != bytes.size()) throw std::runtime_error("Unexpected checkpoint data");
    d.times = times;
    engine->verify();
    return engine;
}
}
