#include "iga/engine.hpp"

#include <cuda_runtime_api.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <numeric>
#include <sstream>
#include <stdexcept>

namespace iga {
namespace {
std::ofstream outputFile(const std::filesystem::path& path) {
    std::ofstream file(path);
    if (!file) throw std::runtime_error("Cannot create output file: " + path.string());
    file.exceptions(std::ios::badbit | std::ios::failbit);
    file << std::setprecision(17);
    return file;
}

void plot(const std::filesystem::path& path, const std::vector<int>& generations,
          const std::vector<double>& values, const std::string& label) {
    auto out = outputFile(path);
    const auto [minimum, maximum] = std::minmax_element(values.begin(), values.end());
    const double low = std::max(0.0, *minimum * 0.95);
    const double high = std::max(low + 1.0, *maximum * 1.05);
    const double first = generations.front();
    const double span = std::max(1.0, generations.back() - first);
    out << "<svg xmlns=\"http://www.w3.org/2000/svg\" width=\"1000\" height=\"600\" viewBox=\"0 0 1000 600\">"
        << "<rect width=\"1000\" height=\"600\" fill=\"white\"/><g font-family=\"sans-serif\" font-size=\"15\" fill=\"#222\">"
        << "<text x=\"100\" y=\"30\">Island GA: " << label << " Rastrigin fitness</text>";
    for (int tick = 0; tick <= 5; ++tick) {
        const double y = 520 - tick * 90;
        const double x = 100 + tick * 170;
        out << "<path d=\"M100 " << y << " H950\" stroke=\"#ddd\"/>"
            << "<text x=\"5\" y=\"" << y + 5 << "\">" << std::setprecision(5) << low + (high - low) * tick / 5 << "</text>"
            << "<text x=\"" << x - 10 << "\" y=\"550\">" << first + span * tick / 5 << "</text>";
    }
    out << "<text x=\"460\" y=\"585\">Generation</text><polyline fill=\"none\" stroke=\"#1768ac\" stroke-width=\"2\" points=\"";
    for (std::size_t i = 0; i < values.size(); ++i)
        out << 100 + 850 * (generations[i] - first) / span << ',' << 520 - 450 * (values[i] - low) / (high - low) << ' ';
    out << "\"/></g></svg>\n";
}

void saveSolution(const std::filesystem::path& path, const std::vector<float>& solution) {
    auto file = outputFile(path);
    file << "gene,value\n";
    for (std::size_t i = 0; i < solution.size(); ++i) file << i << ',' << solution[i] << '\n';
    file.close();
}

std::uint64_t fingerprint(const std::vector<float>& population) {
    std::uint64_t value = 14695981039346656037ull;
    const auto* bytes = reinterpret_cast<const unsigned char*>(population.data());
    for (std::size_t i = 0; i < population.size() * sizeof(float); ++i) { value ^= bytes[i]; value *= 1099511628211ull; }
    return value;
}
}

void run(const Config& config, const std::string& outputRoot, const std::string& resume) {
    const auto start = std::chrono::steady_clock::now();
    auto engine = resume.empty() ? std::make_unique<Engine>(config) : Engine::restore(resume);
    const auto& cfg = engine->config();
    const auto stamp = std::chrono::duration_cast<std::chrono::microseconds>(std::chrono::system_clock::now().time_since_epoch()).count();
    const auto directory = std::filesystem::path(outputRoot) / ("run_" + std::to_string(stamp) + "_seed_" + std::to_string(cfg.seed));
    if (std::filesystem::exists(directory)) throw std::runtime_error("Output directory already exists");
    for (const auto* folder : {"checkpoints", "plots", "solutions"}) std::filesystem::create_directories(directory / folder);
    auto snapshot = outputFile(directory / "config.cfg");
    snapshot << cfg.text(); snapshot.close();
    auto environment = outputFile(directory / "environment.csv");
    cudaDeviceProp device{};
    const auto status = cudaGetDeviceProperties(&device, 0);
    if (status != cudaSuccess) throw std::runtime_error(cudaGetErrorString(status));
    int runtime = 0, driver = 0;
    if (cudaRuntimeGetVersion(&runtime) != cudaSuccess || cudaDriverGetVersion(&driver) != cudaSuccess)
        throw std::runtime_error("Cannot query CUDA versions");
    environment << "gpu,compute_major,compute_minor,runtime,driver_api,seed,resume_checkpoint,starting_population_fingerprint\n"
                << device.name << ',' << device.major << ',' << device.minor << ',' << runtime << ',' << driver << ',' << cfg.seed << ','
                << resume << ',' << fingerprint(engine->population()) << '\n';
    environment.close();
    auto metrics = outputFile(directory / "metrics.csv");
    metrics << "generation,seed,best,mean,best_found,session_wall_ms,fitness_gpu_ms,selection_gpu_ms,variation_gpu_ms,migration_gpu_ms";
    for (int island = 0; island < cfg.islands; ++island) metrics << ",island_" << island << "_best,island_" << island << "_mean";
    metrics << '\n'; metrics.flush();
    std::vector<int> generations;
    std::vector<double> bestHistory, meanHistory, foundHistory;
    auto record = [&] {
        engine->verifyDevice();
        const auto scores = engine->fitness();
        for (double value : scores) if (!std::isfinite(value) || value < 0) throw std::runtime_error("Invalid population fitness");
        const double best = *std::min_element(scores.begin(), scores.end());
        const double mean = std::accumulate(scores.begin(), scores.end(), 0.0) / scores.size();
        const double found = engine->bestFound();
        if (!bestHistory.empty() && !cfg.algorithm && cfg.elite && best > bestHistory.back() + 1e-8)
            throw std::runtime_error("Classic elite lost");
        if (!foundHistory.empty() && found > foundHistory.back() + 1e-8) throw std::runtime_error("Archive best lost");
        const auto times = engine->timings();
        const double wall = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count();
        metrics << engine->generation() << ',' << cfg.seed << ',' << best << ',' << mean << ',' << found << ',' << wall << ','
                << times.fitnessMs << ',' << times.selectionMs << ',' << times.variationMs << ',' << times.migrationMs;
        for (int island = 0; island < cfg.islands; ++island) {
            const auto first = scores.begin() + island * cfg.islandSize;
            metrics << ',' << *std::min_element(first, first + cfg.islandSize) << ','
                    << std::accumulate(first, first + cfg.islandSize, 0.0) / cfg.islandSize;
        }
        metrics << '\n'; metrics.flush();
        generations.push_back(engine->generation()); bestHistory.push_back(best); meanHistory.push_back(mean); foundHistory.push_back(found);
        saveSolution(directory / "solutions" / ("best_" + std::to_string(engine->generation()) + ".csv"), engine->bestSolution());
        std::cout << "generation=" << engine->generation() << " best=" << best << " mean=" << mean << " best_found=" << found << std::endl;
    };
    engine->verify();
    record();
    int verified = 1, migrations = 0;
    while (engine->generation() < cfg.generations) {
        engine->step();
        if (engine->generation() % cfg.verificationInterval == 0 || engine->generation() == cfg.generations) { engine->verify(); ++verified; }
        if (engine->generation() % cfg.migrationInterval == 0) ++migrations;
        if (engine->generation() % cfg.metricsInterval == 0 || engine->generation() == cfg.generations) record();
        if (engine->generation() % cfg.checkpointInterval == 0 || engine->generation() == cfg.generations)
            engine->checkpoint((directory / "checkpoints" / ("generation_" + std::to_string(engine->generation()) + ".bin")).string());
    }
    const auto solution = engine->bestSolution();
    const double found = engine->bestFound();
    if (std::abs(rastriginCpu(solution.data(), cfg.dimensions) - found) > 1e-8 * std::max(1.0, found))
        throw std::runtime_error("Archived best solution mismatch");
    saveSolution(directory / "best_solution.csv", solution);
    plot(directory / "plots" / "best.svg", generations, bestHistory, "population best");
    plot(directory / "plots" / "mean.svg", generations, meanHistory, "population mean");
    plot(directory / "plots" / "best_found.svg", generations, foundHistory, "best found (external archive)");
    const double totalMs = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count();
    const auto times = engine->timings();
    auto summary = outputFile(directory / "summary.csv");
    summary << "configuration,algorithm,experiment,seed,start_generation,end_generation,initial_best,final_best,best_found,best_generation,initial_mean,final_mean,session_wall_ms,fitness_gpu_ms,selection_gpu_ms,variation_gpu_ms,migration_gpu_ms,invariant_checks,migrations_checked,improved,threads,dimensions,population,migrants_per_island,actual_migration_fraction,completed\n"
            << (cfg.algorithm ? "modified" : "classic") << '_' << cfg.experiment << ',' << (cfg.algorithm ? "modified" : "classic") << ','
            << cfg.experiment << ',' << cfg.seed << ',' << generations.front() << ',' << engine->generation() << ',' << bestHistory.front() << ','
            << bestHistory.back() << ',' << found << ',' << engine->bestGeneration() << ',' << meanHistory.front() << ',' << meanHistory.back() << ','
            << totalMs << ',' << times.fitnessMs << ',' << times.selectionMs << ',' << times.variationMs << ',' << times.migrationMs << ',' << verified << ','
            << migrations << ',' << (found < bestHistory.front()) << ',' << cfg.threads << ',' << cfg.dimensions << ',' << cfg.population() << ','
            << cfg.perIslandMigrants() << ',' << static_cast<double>(cfg.perIslandMigrants()) / cfg.islandSize << ",1\n";
    summary.close();
    std::cout << "RESULTS=" << directory.generic_string() << "\nwall_ms=" << totalMs << std::endl;
}
}
