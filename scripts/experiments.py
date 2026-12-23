import argparse
import csv
import json
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.stdout.reconfigure(encoding="utf-8", errors="replace")


def config(path):
    return dict(line.split("=", 1) for line in path.read_text(encoding="utf-8").splitlines() if line)


def rows(path):
    with path.open(encoding="utf-8", newline="") as file:
        return list(csv.DictReader(file))


def store(path, value):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(value, indent=2), encoding="utf-8")
    temporary.replace(path)


def run_one(directory, manifest, tag, configuration, extra=()):
    if tag in manifest:
        if manifest[tag]["status"] == "completed":
            print(f"SKIP completed {tag}", flush=True)
            return
        summaries = list((directory / tag).glob("run_*/summary.csv"))
        if len(summaries) == 1:
            summary = rows(summaries[0])[0]
            if summary.get("completed") == "1" and summary["seed"] == config(configuration)["seed"]:
                manifest[tag].update(status="completed", result=str(summaries[0].parent.relative_to(ROOT)), summary=summary, finished=time.time())
                store(directory / "manifest.json", manifest)
                print(f"RECOVER completed result without rerunning: {tag}", flush=True)
                return
        raise RuntimeError(f"{tag} was already attempted; resume its checkpoint explicitly, do not repeat automatically")
    cfg = config(configuration)
    executable = ROOT / "build" / "Release" / f"{cfg.get('algorithm', 'classic')}_ga.exe"
    command = [str(executable), "--config", str(configuration.relative_to(ROOT)), "--output", str((directory / tag).relative_to(ROOT)), *extra]
    manifest[tag] = dict(status="running", config=str(configuration.relative_to(ROOT)), command=command, started=time.time())
    store(directory / "manifest.json", manifest)
    result = None
    with (directory / f"{tag}.log").open("x", encoding="utf-8", buffering=1) as log:
        with subprocess.Popen(command, cwd=ROOT, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, encoding="utf-8", errors="replace", bufsize=1) as process:
            for line in process.stdout:
                log.write(line)
                print(f"[{tag}] {line}", end="", flush=True)
                if line.startswith("RESULTS="):
                    result = Path(line.strip().split("=", 1)[1])
            code = process.wait()
    if code or result is None:
        manifest[tag].update(status="failed", exit_code=code)
        store(directory / "manifest.json", manifest)
        raise RuntimeError(f"Run failed: {tag}; see log and last checkpoint")
    if not result.is_absolute():
        result = ROOT / result
    summary = rows(result / "summary.csv")[0]
    if summary["completed"] != "1":
        raise RuntimeError(f"Incomplete result: {tag}")
    manifest[tag].update(status="completed", result=str(result.relative_to(ROOT)), summary=summary, finished=time.time())
    store(directory / "manifest.json", manifest)


def execute(mode, directory):
    directory.mkdir(parents=True, exist_ok=True)
    manifest_path = directory / "manifest.json"
    manifest = json.loads(manifest_path.read_text()) if manifest_path.exists() else {}
    if mode == "benchmark":
        run_one(directory, manifest, "classic_300", ROOT / "configs/benchmarks/classic_300.cfg")
        run_one(directory, manifest, "modified_300", ROOT / "configs/benchmarks/modified_300.cfg")
        run_one(directory, manifest, "modified_serial_300", ROOT / "configs/benchmarks/modified_300.cfg", ("--fitness-layout", "1"))
        comparison = []
        for name, result in manifest.items():
            summary = result["summary"]
            gpu = sum(float(summary[key]) for key in ("fitness_gpu_ms", "selection_gpu_ms", "variation_gpu_ms", "migration_gpu_ms"))
            comparison.append(dict(run=name, generations=summary["end_generation"], wall_ms=summary["session_wall_ms"],
                                   gpu_ms=gpu, fitness_gpu_ms=summary["fitness_gpu_ms"],
                                   linear_projection_10000_wall_ms=float(summary["session_wall_ms"]) * 10000 / int(summary["end_generation"])))
        with (directory / "benchmark.csv").open("w", encoding="utf-8", newline="") as file:
            writer = csv.DictWriter(file, fieldnames=comparison[0].keys()); writer.writeheader(); writer.writerows(comparison)
    elif mode == "classic":
        run_one(directory, manifest, "classic_full", ROOT / "configs/classic/full.cfg")
    elif mode == "suite":
        configurations = sorted((ROOT / "configs/modified").glob("[0-9][0-9]_*.cfg"))
        if len(configurations) != 16:
            raise RuntimeError("Exactly 16 configurations required; configuration 06 needs migration rounding approval")
        seeds = [config(path)["seed"] for path in configurations]
        if len(set(seeds)) != 16:
            raise RuntimeError("Experiment seeds must all differ")
        for path in configurations:
            run_one(directory, manifest, path.stem, path)
    elif mode == "repeats":
        original = json.loads((ROOT / "results/experiments/modified_suite/manifest.json").read_text())
        if len(original) != 16 or any(item["status"] != "completed" for item in original.values()):
            raise RuntimeError("The original 16 completed runs are required")
        for repeat in (2, 3):
            snapshots = directory / "configs" / f"repeat_{repeat}"
            snapshots.mkdir(parents=True, exist_ok=True)
            for tag, item in sorted(original.items()):
                values = config(ROOT / item["result"] / "config.cfg")
                values["seed"] = str(20260000 + repeat * 10000 + int(values["experiment"]))
                path = snapshots / f"{tag}.cfg"
                text = "".join(f"{key}={value}\n" for key, value in values.items())
                if path.exists():
                    if path.read_text() != text:
                        raise RuntimeError(f"Existing repeat configuration differs: {path}")
                else:
                    path.write_text(text, encoding="utf-8")
                run_one(directory, manifest, f"repeat_{repeat}_{tag}", path)
    elif mode == "threads":
        for threads in (16, 32, 64, 128, 256):
            run_one(directory, manifest, f"threads_{threads}", ROOT / f"configs/benchmarks/threads_{threads}.cfg")
        fingerprints = {rows(ROOT / item["result"] / "environment.csv")[0]["starting_population_fingerprint"] for item in manifest.values()}
        if len(fingerprints) != 1:
            raise RuntimeError("Thread comparison initial populations differ")
    print(f"MANIFEST={manifest_path}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=("benchmark", "classic", "suite", "threads", "repeats"))
    parser.add_argument("--directory", type=Path, required=True)
    args = parser.parse_args()
    execute(args.mode, args.directory.resolve())
