"""Run from assignment1: venv/bin/python -m experiments.run_baseline"""

from pathlib import Path

from scheduler.experiments import run_experiment, save_result
from scheduler.parsing import parse_inputs


def main():
    root = Path(__file__).resolve().parents[1]
    inputs = parse_inputs(root / "sem1_files")

    # Change these values to run another experiment.
    label = "baseline_long"
    seeds = [42]
    generations = 6000
    population_size = 60

    for seed in seeds:
        result = run_experiment(
            inputs,
            label=label,
            seed=seed,
            num_generations=generations,
            population_size=population_size,
        )
        filename = root / "results" / f"{label}_seed{seed}_g{generations}_p{population_size}.json"
        save_result(result, filename)
        print("Seed:", seed)
        print("Best fitness:", result["best_fitness"])
        print("Hard penalty:", result["hard_penalty"])
        print("Total seconds:", result["total_seconds"])
        print("Saved to:", filename)


if __name__ == "__main__":
    main()
