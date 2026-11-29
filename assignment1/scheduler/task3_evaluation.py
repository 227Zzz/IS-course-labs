"""Runner de experimentos (Task 3 y Task 4). Configuraciones y experimentos: scheduler/configs.py

Guarda en results/<experimento>/:  runs<tag>.csv, history<tag>.csv
Reanudable: salta lo que ya esta en runs*.csv.  Desde assignment1/:

  python -m scheduler.task3_evaluation --exp datasets --max-time 600
  python -m scheduler.task3_evaluation --exp datasets --folders large_easy large_hard --tag large
  python -m scheduler.task3_evaluation --folders small_hard --configs baseline pop120 --generations 500
"""

import argparse
import csv
import inspect
import time
from importlib import import_module
from pathlib import Path
from statistics import mean

import numpy as np

from .chromosome import decode
from .configs import (CONFIGS, DEFAULT_SEEDS, HARD_WEIGHT, HISTORY_EVERY, TASK2_INTERFACE,
                      get_experiment)
from .constraints import hard_penalty
from .ga_runner import baseline_fitness, run_ga
from .preferences_parsing import parse_inputs
from .soft_constraints import (balance_cost, make_multi_fitness, make_single_fitness,
                               preference_cost)

ROOT = Path(__file__).resolve().parents[1]
STAGES = ("fitness", "selection", "crossover", "mutation")

RUN_COLS = ["experiment", "input_set", "algorithm", "seed", "generations_run", "time_s",
            "first_feasible_generation", "first_feasible_time_s", "reached_feasible", "feasible",
            "hard_penalty", "preference_cost", "balance_cost", "stopped_by_time",
            "t_fitness_ms", "t_selection_ms", "t_crossover_ms", "t_mutation_ms"]
HISTORY_COLS = ["experiment", "input_set", "algorithm", "seed", "generation", "time_s",
                "best_1", "best_2"]


class Tracker:
    """Callbacks de PyGAD: historial, primera solucion factible y tiempo de cada etapa."""

    def __init__(self, threshold, max_time):
        self.threshold, self.max_time = threshold, max_time   # mejor fitness > threshold <=> factible
        self.t0 = self.mark = time.perf_counter()
        self.first_gen = self.first_time = None
        self.stopped_by_time = False
        self.history = []
        self.stage = {s: [] for s in STAGES}

    def lap(self, stage):
        now = time.perf_counter()
        self.stage[stage].append(now - self.mark)
        self.mark = now

    def on_start(self, ga):
        # Keep t0: initialization and GA construction belong to total time.
        self.mark = time.perf_counter()

    def on_fitness(self, ga, fitness):
        self.lap("fitness")
        if ga.generations_completed == 0:
            self.record(ga)
            self.mark = time.perf_counter()

    def on_parents(self, ga, parents):
        self.lap("selection")

    def on_crossover(self, ga, offspring):
        self.lap("crossover")

    def on_mutation(self, ga, offspring):
        self.lap("mutation")

    def record(self, ga, save=True):
        elapsed = time.perf_counter() - self.t0
        gen = ga.generations_completed
        fit = np.asarray(ga.last_generation_fitness, dtype=float)
        best = fit.reshape(len(fit), -1).max(axis=0)           # mejor valor de cada objetivo
        if self.first_gen is None and best[0] > self.threshold:
            self.first_gen, self.first_time = gen, elapsed
        if save and (not self.history or self.history[-1][0] != gen):
            self.history.append((gen, elapsed, best[0], best[1] if len(best) > 1 else None))

    def on_generation(self, ga):
        # Check feasibility every generation, but save history at fixed intervals.
        gen = ga.generations_completed
        self.record(ga, save=gen == 1 or gen % HISTORY_EVERY == 0)
        self.mark = time.perf_counter()
        if self.max_time is not None and self.mark - self.t0 > self.max_time:
            self.stopped_by_time = True
            return "stop"

    def on_stop(self, ga, fitness):
        # Include the final generation even when it is not a multiple of 10.
        self.record(ga)

    def callbacks(self):
        return {name: getattr(self, name) for name in
                ("on_start", "on_fitness", "on_parents", "on_crossover", "on_mutation", "on_generation", "on_stop")}


def make_fitness(cfg, inputs):
    if cfg["kind"] == "baseline":
        return baseline_fitness
    if cfg["kind"] == "single":
        return make_single_fitness(inputs, cfg["w_pref"], cfg["w_balance"], HARD_WEIGHT)
    return make_multi_fitness(inputs, HARD_WEIGHT)


def task2_options(cfg, inputs, seed, pop_size, module):
    """Poblacion inicial / cruce / mutacion de scheduler/task2.py, segun cfg["task2"]."""
    use, options = cfg["task2"], {}
    if use.get("init"):
        make_pop = getattr(module, TASK2_INTERFACE["init"])
        extra = {"seed": seed} if "seed" in inspect.signature(make_pop).parameters else {}
        options["initial_population"] = [[int(g) for g in c] for c in make_pop(inputs, pop_size, **extra)]
    if use.get("crossover"):
        options["crossover_type"] = getattr(module, TASK2_INTERFACE["crossover"])
    if use.get("mutation"):
        options["mutation_type"] = getattr(module, TASK2_INTERFACE["mutation"])
    return options


def run_one(exp, folder, name, seed, generations, max_time, task2_module):
    cfg = CONFIGS[name]
    inputs = parse_inputs(folder)
    fitness_fn = make_fitness(cfg, inputs)
    tracker = Tracker(-0.5 if cfg["kind"] == "baseline" else -HARD_WEIGHT, max_time)

    options = dict(cfg["ga_kwargs"], fitness_fn=fitness_fn, random_seed=seed,
                   num_generations=generations, **tracker.callbacks())
    if cfg["stop_at_feasible"]:
        options["stop_criteria"] = "reach_0"
    if cfg["kind"] == "multi":
        options["parent_selection_type"] = "nsga2"
    if cfg.get("task2"):
        options.update(task2_options(cfg, inputs, seed, options.get("sol_per_pop", 60), task2_module))

    ga = run_ga(inputs, **options)
    elapsed = time.perf_counter() - tracker.t0

    # Se re-puntua la poblacion final (last_generation_fitness puede no coincidir con ga.population)
    population = [[int(g) for g in ind] for ind in ga.population]
    scores = [fitness_fn(inputs, decode(c)) for c in population]
    if cfg["kind"] == "multi":
        scores = [sum(s) for s in scores]            # mejor compromiso entre los 2 objetivos
    best = decode(population[scores.index(max(scores))])
    hard = hard_penalty(inputs, best)

    stage_ms = {f"t_{s}_ms": round(1000 * mean(v), 3) if v else None for s, v in tracker.stage.items()}
    base = {"experiment": exp, "input_set": Path(folder).name, "algorithm": name, "seed": seed}
    row = dict(base, generations_run=ga.generations_completed, time_s=round(elapsed, 2),
               first_feasible_generation=tracker.first_gen,
               first_feasible_time_s=None if tracker.first_time is None else round(tracker.first_time, 2),
               reached_feasible=tracker.first_gen is not None,   # aparecio alguna vez uno factible
               feasible=hard == 0,                               # el mejor de la poblacion FINAL lo es
               hard_penalty=hard, preference_cost=preference_cost(inputs, best),
               balance_cost=round(balance_cost(inputs, best), 4),
               stopped_by_time=tracker.stopped_by_time, **stage_ms)
    history = [dict(base, generation=g, time_s=round(t, 3), best_1=b1, best_2=b2)
               for g, t, b1, b2 in tracker.history]
    return row, history


def append_csv(path, rows, columns):
    new = not path.exists()
    with path.open("a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=columns)
        if new:
            writer.writeheader()
        writer.writerows({c: ("" if r.get(c) is None else r[c]) for c in columns} for r in rows)


def find_folder(name):
    for path in (Path(name), ROOT / "inputs" / name, ROOT / name):
        if path.is_dir():
            return path
    raise FileNotFoundError(f"No encuentro el dataset '{name}'")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--exp", help="experimento de configs.py (datasets, task3_weights, params, failures, task2)")
    parser.add_argument("--folders", nargs="+", help="datasets; con --exp filtra, sin --exp los define")
    parser.add_argument("--configs", nargs="+", help="configs; con --exp filtra, sin --exp las define")
    parser.add_argument("--seeds", type=int, nargs="+", default=DEFAULT_SEEDS)
    parser.add_argument("--generations", type=int, default=None)
    parser.add_argument("--max-time", type=float, default=None, help="segundos maximos por ejecucion")
    parser.add_argument("--tag", default="", help="sufijo de los CSV (distinto en cada proceso paralelo)")
    parser.add_argument("--out", type=Path, default=None, help="carpeta de salida (defecto results/<exp>)")
    args = parser.parse_args()

    # 1. lista de (dataset, config)
    if args.exp:
        exp = get_experiment(args.exp)
        jobs = [(d, c) for g in exp["groups"] for d in g["datasets"] for c in g["configs"]]
        if args.folders:
            jobs = [(d, c) for d, c in jobs if d in {Path(f).name for f in args.folders}]
        if args.configs:
            jobs = [(d, c) for d, c in jobs if c in args.configs]
        generations = args.generations or exp["generations"]
    else:
        if not (args.folders and args.configs):
            parser.error("sin --exp hay que dar --folders y --configs")
        jobs = [(d, c) for d in args.folders for c in args.configs]
        generations = args.generations or 3000
    jobs = list(dict.fromkeys(jobs))

    # 2. Task 2 (opcional): si no existe scheduler/task2.py se saltan las configs task2_*
    task2_module = None
    if any(CONFIGS[c].get("task2") for _, c in jobs):
        try:
            task2_module = import_module(".task2", package=__package__)
        except ImportError:
            print("AVISO: no existe scheduler/task2.py; se saltan las configs task2_*")
            jobs = [(d, c) for d, c in jobs if not CONFIGS[c].get("task2")]

    # 3. quitar lo ya hecho (reanudar) y ejecutar; seeds en el bucle exterior
    name = args.exp or "custom"
    out = args.out or ROOT / "results" / name
    done = set()
    for path in out.glob("runs*.csv"):
        with path.open(newline="", encoding="utf-8") as f:
            done |= {(r["input_set"], r["algorithm"], int(r["seed"])) for r in csv.DictReader(f)}
    pending = [(s, d, c) for s in args.seeds for d, c in jobs if (Path(d).name, c, s) not in done]
    print(f"{name}: {len(pending)} ejecuciones pendientes ({generations} generaciones) -> {out}")

    out.mkdir(parents=True, exist_ok=True)
    for i, (seed, folder, config) in enumerate(pending, start=1):
        try:
            row, history = run_one(name, find_folder(folder), config, seed,
                                           generations, args.max_time, task2_module)
        except Exception as error:
            print(f"[{i}/{len(pending)}] ERROR {folder} {config} seed={seed}: {error!r}")
            continue
        append_csv(out / f"history{args.tag}.csv", history, HISTORY_COLS)
        append_csv(out / f"runs{args.tag}.csv", [row], RUN_COLS)   # la fila de runs = "hecho"
        print(f"[{i}/{len(pending)}] {row['input_set']} {config} seed={seed} gens={row['generations_run']} "
              f"t={row['time_s']}s 1a_factible={row['first_feasible_time_s']}s "
              f"hard={row['hard_penalty']} pref={row['preference_cost']} bal={row['balance_cost']}", flush=True)


if __name__ == "__main__":
    main()