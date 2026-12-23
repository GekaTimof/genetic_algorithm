import argparse
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def save(path, values):
    text = "".join(f"{key}={value}\n" for key, value in values.items())
    target = ROOT / "configs" / path
    target.parent.mkdir(parents=True, exist_ok=True)
    if target.exists() and target.read_text(encoding="utf-8") != text:
        raise RuntimeError(f"Refusing to overwrite a different configuration: {target}")
    if not target.exists():
        target.write_text(text, encoding="utf-8")


def generate(small_migrants):
    common = dict(dimensions=1000, islands=16, island_size=256, generations=10000,
                  migration_interval=100, fraction=4, threads=128, seed=20261223,
                  crossover_probability=0.9, mutation_probability=0.01, mutation_amplitude=1,
                  elite=1, metrics_interval=100, checkpoint_interval=1000, algorithm="classic",
                  migration_count=0, counter_rng=1, diagnostics=0, verification_interval=1000,
                  experiment=0, fitness_layout=0, tournament_win_probability=0.8)
    save(Path("classic/full.cfg"), common)
    modified = dict(common, algorithm="modified", elite=0, crossover_probability=1,
                    mutation_probability=0.05, seed=20270001, experiment=1)
    quick = dict(modified, dimensions=32, island_size=16, generations=200,
                 migration_interval=20, metrics_interval=10, checkpoint_interval=100,
                 verification_interval=1, diagnostics=1, experiment=0)
    save(Path("modified/quick.cfg"), quick)
    variations = [
        ("01_base", {}), ("02_dt25", {"migration_interval": 25}),
        ("03_dt50", {"migration_interval": 50}), ("04_dt200", {"migration_interval": 200}),
        ("05_dt500", {"migration_interval": 500}),
        ("06_migration10", {"migration_count": small_migrants}),
        ("07_migration50", {"migration_count": 128}),
        ("08_pm01", {"mutation_probability": 0.01}), ("09_pm10", {"mutation_probability": 0.1}),
        ("10_pm20", {"mutation_probability": 0.2}), ("11_a01", {"mutation_amplitude": 0.1}),
        ("12_a5", {"mutation_amplitude": 5}), ("13_a10", {"mutation_amplitude": 10}),
        ("14_pc50", {"crossover_probability": 0.5}), ("15_pc75", {"crossover_probability": 0.75}),
        ("16_combined", {"migration_interval": 50, "migration_count": 128, "mutation_amplitude": 5}),
    ]
    for number, (name, changes) in enumerate(variations, 1):
        if number == 6 and small_migrants is None:
            print("Configuration 06 pending approval of integer migration count for 10%")
            continue
        save(Path(f"modified/{name}.cfg"), dict(modified, **dict(changes, seed=20270000 + number, experiment=number)))
    benchmark = dict(modified, generations=300, seed=20278888, experiment=0)
    save(Path("benchmarks/modified_300.cfg"), benchmark)
    save(Path("benchmarks/classic_300.cfg"), dict(common, generations=300))
    for threads in (16, 32, 64, 128, 256):
        save(Path(f"benchmarks/threads_{threads}.cfg"), dict(modified, seed=20279999, experiment=0, threads=threads))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--ten-percent-migrants", type=int, choices=(24, 26))
    arguments = parser.parse_args()
    generate(arguments.ten_percent_migrants)
