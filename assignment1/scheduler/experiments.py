"""Basic Task 2 experiments using the Task 1 fitness function."""

import json
from pathlib import Path
from time import perf_counter

from .chromosome import decode
from .constraints import hard_penalty
from .ga_runner import run_ga


def run_experiment(
    inputs,
    label="baseline",
    seed=42,
    num_generations=150,
    population_size=60,
    initial_population=None,
    crossover_type="single_point",
    mutation_type="random",
):
    history = []
    times = {"fitness": 0.0, "selection": 0.0, "crossover": 0.0, "mutation": 0.0}
    timer = {"start": 0.0}

    # Measure the constraint calculation each time fitness is evaluated.
    def fitness(inputs, schedule):
        start = perf_counter()
        score = -hard_penalty(inputs, schedule)
        times["fitness"] += perf_counter() - start
        return score

    # Save the best fitness at the end of each generation.
    def record_generation(ga):
        history.append({
            "generation": ga.generations_completed,
            "best_fitness": float(max(ga.last_generation_fitness)),
            "elapsed_seconds": perf_counter() - start_time,
        })

    # Record the initial population once, then start timing selection.
    def on_fitness(ga, fitness_values):
        if ga.generations_completed == 0:
            record_generation(ga)
        timer["start"] = perf_counter()

    # Each callback ends one stage and starts the next stage's timer.
    def on_parents(ga, parents):
        times["selection"] += perf_counter() - timer["start"]
        timer["start"] = perf_counter()

    def on_crossover(ga, offspring):
        times["crossover"] += perf_counter() - timer["start"]
        timer["start"] = perf_counter()

    def on_mutation(ga, offspring):
        times["mutation"] += perf_counter() - timer["start"]


    # Run the GA
    # Keep the same generation limit when comparing methods.
    start_time = perf_counter()
    ga = run_ga(
        inputs,
        fitness_fn=fitness,
        initial_population=initial_population,
        crossover_type=crossover_type,
        mutation_type=mutation_type,
        random_seed=seed,
        num_generations=num_generations,
        sol_per_pop=population_size,
        on_fitness=on_fitness,
        on_parents=on_parents,
        on_crossover=on_crossover,
        on_mutation=on_mutation,
        on_generation=record_generation,
    )
    total_seconds = perf_counter() - start_time

    # Read the final best solution and convert Numpy values for JSON.
    chromosome, best_fitness, _ = ga.best_solution(ga.last_generation_fitness)
    schedule = decode(chromosome)
    result = {
        "label": label,
        "seed": seed,
        "generations": ga.generations_completed,
        "population_size": ga.sol_per_pop,
        "total_seconds": total_seconds,
        "stage_seconds": times,
        "best_fitness": float(best_fitness),
        "hard_penalty": hard_penalty(inputs, schedule),
        "chromosome": chromosome.tolist(),
        "schedule": schedule,
        "history": history,
        "inputs": inputs,
    }
    return result


def save_result(result, filename):
    """Save one JSON file, Choose a new filename for each experiment."""
    path = Path(filename)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8") as file:
        json.dump(result, file, indent=2)
    return path
