import csv
import math
import sys
from pathlib import Path
import xml.etree.ElementTree as ET


def read_csv(path):
    with path.open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def verify(directory):
    config = dict(line.split("=", 1) for line in (directory / "config.cfg").read_text().splitlines())
    dimensions = int(config["dimensions"])
    islands = int(config["islands"])
    metrics = read_csv(directory / "metrics.csv")
    summary = read_csv(directory / "summary.csv")[0]
    solution = read_csv(directory / "best_solution.csv")
    assert int(summary["seed"]) == int(config["seed"])
    assert len(solution) == dimensions
    assert [int(row["gene"]) for row in solution] == list(range(dimensions))
    coordinates = [float(row["value"]) for row in solution]
    assert all(math.isfinite(value) and -100 <= value <= 100 for value in coordinates)
    reference = math.fsum(x * x - 10 * math.cos(2 * math.pi * x) + 10 for x in coordinates)
    assert math.isclose(reference, float(summary.get("best_found", summary["final_best"])), rel_tol=1e-10, abs_tol=1e-8)
    assert int(metrics[-1]["generation"]) == int(config["generations"])
    assert len({row["generation"] for row in metrics}) == len(metrics)
    assert all(int(row["seed"]) == int(config["seed"]) for row in metrics)
    assert float(metrics[-1]["best"]) == float(summary["final_best"])
    assert float(metrics[-1]["mean"]) == float(summary["final_mean"])
    actual_generations = [int(row["generation"]) for row in metrics]
    interval = int(config["metrics_interval"])
    expected_generations = [actual_generations[0]] + [g for g in range(actual_generations[0] + 1, int(config["generations"]) + 1) if g % interval == 0 or g == int(config["generations"])]
    assert actual_generations == expected_generations
    previous_generation = -1
    previous_best = previous_found = math.inf
    for row in metrics:
        generation = int(row["generation"])
        assert generation > previous_generation
        previous_generation = generation
        best, mean = float(row["best"]), float(row["mean"])
        assert math.isfinite(best) and math.isfinite(mean) and 0 <= best <= mean
        if int(config["elite"]):
            assert best <= previous_best + 1e-8
        previous_best = best
        if "best_found" in row:
            found = float(row["best_found"])
            assert 0 <= found <= best + 1e-8 and found <= previous_found + 1e-8
            previous_found = found
        assert best == min(float(row[f"island_{i}_best"]) for i in range(islands))
        assert math.isclose(mean, math.fsum(float(row[f"island_{i}_mean"]) for i in range(islands)) / islands, rel_tol=1e-12)
        for i in range(islands):
            assert 0 <= float(row[f"island_{i}_best"]) <= float(row[f"island_{i}_mean"])
    if "best_found" in summary:
        assert float(metrics[-1]["best_found"]) == float(summary["best_found"])
        assert int(summary["best_generation"]) <= int(config["generations"])
        assert int(summary["completed"]) == 1
        count = int(config.get("migration_count", 0)) or int(config["island_size"]) // int(config["fraction"])
        assert int(summary["migrants_per_island"]) == count
        assert float(summary["actual_migration_fraction"]) == count / int(config["island_size"])
        start, end = int(metrics[0]["generation"]), int(config["generations"])
        for generation in range(start + 1, end + 1):
            if generation % int(config["checkpoint_interval"]) == 0:
                assert (directory / "checkpoints" / f"generation_{generation}.bin").is_file()
    for name in ("best.svg", "mean.svg") + (("best_found.svg",) if "best_found" in summary else ()):
        tree = ET.parse(directory / "plots" / name)
        points = tree.find(".//{http://www.w3.org/2000/svg}polyline").attrib["points"].split()
        assert len(points) == len(metrics)
    final_checkpoint = directory / "checkpoints" / f"generation_{config['generations']}.bin"
    assert final_checkpoint.is_file() and final_checkpoint.stat().st_size > dimensions * 4
    print(f"PASS saved results: {directory.name}; {len(metrics)} rows; CPU best={reference:.12f}")
    return metrics, summary, coordinates


if __name__ == "__main__":
    if len(sys.argv) not in (2, 3):
        raise SystemExit("Usage: verify_results.py RUN_DIRECTORY [RESUMED_RUN_DIRECTORY]")
    metrics, summary, coordinates = verify(Path(sys.argv[1]))
    if len(sys.argv) == 3:
        resumed_metrics, resumed_summary, resumed_coordinates = verify(Path(sys.argv[2]))
        assert coordinates == resumed_coordinates
        for name in ("final_best", "final_mean", "seed", "end_generation") + (("best_found", "best_generation") if "best_found" in summary else ()):
            assert summary[name] == resumed_summary[name]
        original = {row["generation"]: row for row in metrics}
        for row in resumed_metrics:
            for name in row:
                if name in original[row["generation"]] and (name in ("generation", "seed", "best", "mean", "best_found") or name.startswith("island_")):
                    assert row[name] == original[row["generation"]][name]
        print("PASS CLI resume: all overlapping fitness metrics and best coordinates match exactly")
