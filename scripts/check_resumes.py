import csv
import json

from experiments import ROOT, run_one
from verify_results import verify


def compare(original, resumed):
    first_metrics, first_summary, first_solution = verify(original)
    second_metrics, second_summary, second_solution = verify(resumed)
    assert first_solution == second_solution
    fields = ("final_best", "final_mean", "seed", "end_generation")
    if "best_found" in first_summary:
        fields += ("best_found", "best_generation")
    for field in fields:
        assert first_summary[field] == second_summary[field], field
    reference = {row["generation"]: row for row in first_metrics}
    for row in second_metrics:
        for field, value in row.items():
            if field in reference[row["generation"]] and (field in ("generation", "seed", "best", "mean", "best_found") or field.startswith("island_")):
                assert reference[row["generation"]][field] == value, field
    print(f"PASS exact resume: {original.name}", flush=True)


def main():
    directory = ROOT / "results/verification/resumes"
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / "manifest.json"
    manifest = json.loads(path.read_text()) if path.exists() else {}
    sources = []
    for tag, source in (("classic_full", "results/experiments/classic_full/manifest.json"),
                        ("modified_full", "results/experiments/modified_suite/manifest.json")):
        original_manifest = json.loads((ROOT / source).read_text())
        entry = original_manifest["classic_full" if tag == "classic_full" else "01_base"]
        original = ROOT / entry["result"]
        sources.append((tag, original, original / "config.cfg", 9000))
    sources.append(("legacy_v1", ROOT / "results/classic/run_1797968812494533_seed_20261223", ROOT / "configs/classic/quick.cfg", 100))
    results = []
    for tag, original, config, generation in sources:
        checkpoint = original / "checkpoints" / f"generation_{generation}.bin"
        run_one(directory, manifest, tag, config, ("--resume", str(checkpoint.relative_to(ROOT))))
        resumed = ROOT / manifest[tag]["result"]
        compare(original, resumed)
        results.append(dict(check=tag, source=str(original.relative_to(ROOT)), resumed=str(resumed.relative_to(ROOT)), checkpoint_generation=generation, exact_match=1))
    with (directory / "checks.csv").open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(results[0])); writer.writeheader(); writer.writerows(results)


if __name__ == "__main__":
    main()
