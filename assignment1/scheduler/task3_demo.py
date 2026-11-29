"""Run Task 3: soft constraints (preferences + balance) with
single-objective and multi-objective fitness."""

from pathlib import Path

from .chromosome import decode
from .constraints import hard_penalty
from .display import show_schedule
from .ga_runner import baseline_fitness, run_ga
from .preferences_parsing import parse_inputs
from .soft_constraints import (
    balance_cost,
    make_multi_fitness,
    make_single_fitness,
    preference_cost,
    teacher_hours,
)
import time

def report(name, inputs, schedule, seconds=None):
    """Print raw costs so the three variants can be compared."""
    print(f"\n=== {name} ===")
    if seconds is not None:
        print(f"time              : {seconds:.1f}s")
    print(f"hard_penalty      : {hard_penalty(inputs, schedule)}")
    print(f"preference_cost   : {preference_cost(inputs, schedule)}")
    print(f"balance_cost (std): {balance_cost(inputs, schedule):.3f}")
    print(f"hours per teacher : {teacher_hours(inputs, schedule)}")
    show_schedule(inputs, schedule)


def main():

    folder = Path(__file__).resolve().parents[1] / "sem1_files"
    inputs = parse_inputs(folder)  

    # 1. Baseline (Task 1): hard constraints only
    t = time.perf_counter()
    ga = run_ga(inputs, random_seed=42, num_generations=6000, stop_criteria="reach_0")
    chrom, _, _ = ga.best_solution(ga.last_generation_fitness)
    report("Baseline (hard only)", inputs, decode(chrom), time.perf_counter() - t)

    # 2. Single objective
    t = time.perf_counter()
    ga_single = run_ga(inputs, fitness_fn=make_single_fitness(inputs),
                       random_seed=42, num_generations=6000)
    chrom, _, _ = ga_single.best_solution(ga_single.last_generation_fitness)
    report("Single objective", inputs, decode(chrom), time.perf_counter() - t)

    # 3. Multi objective (NSGA-II)

    #TODO: Make sure that its correct!!! I removed the pareto front part.
    t = time.perf_counter()
    ga_multi = run_ga(inputs, fitness_fn=make_multi_fitness(inputs),
                      parent_selection_type="nsga2",
                      random_seed=42, num_generations=6000)
    elapsed = time.perf_counter() - t
    chrom, _, _ = ga_multi.best_solution(ga_multi.last_generation_fitness)

    report("Multi objective (best sum of normalized costs)", inputs, decode(chrom), elapsed)


if __name__ == "__main__":
    main()