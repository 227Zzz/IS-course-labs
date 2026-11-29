"""Algorithm settings and experiment definitions (Task 4).

Everything that can be varied lives HERE. The runner (task4_evaluation.py) only reads this file.

A CONFIGURATION describes ONE algorithm:
kind: "baseline" (only hard constraints, Task 1)
"single" (one fitness = hard constraints + preferences + balance)
"multi" (NSGA-II with 2 objectives [preferences, balance])
w_pref, w_balance: weights for the "single" fitness
ga_kwargs: any parameter of pygad.GA / run_ga (sol_per_pop, num_parents_mating, parent_selection_type, crossover_type, mutation_percent_genes, keep_elitism...)
stop_at_feasible: stop as soon as a feasible schedule appears (default True only for baseline)
task2: TODO: add!!!

An EXPERIMENT is a list of "groups": each group = (datasets x configurations). 
This way, you can, for example, run NSGA-II only on the small datasets.
"""

HARD_WEIGHT = 1000  # weight of a hard violation; it must far outweigh any soft cost
HISTORY_EVERY = 10  # save the best fitness every N generations
DEFAULT_SEEDS = [42, 43, 44, 45, 46]


# ----------------------------------------------------------------------------------------
# Task 2 Interface TODO: CHANGE !!! or remove 
# ----------------------------------------------------------------------------------------
# make_initial_population(inputs, n)            -> lista de n cromosomas (listas de ints)
#                                                  (puede aceptar tambien un argumento `seed`)
# custom_crossover(parents, offspring_size, ga_instance) -> np.ndarray de hijos   (firma de PyGAD)
# custom_mutation(offspring, ga_instance)                -> np.ndarray mutado     (firma de PyGAD)
TASK2_INTERFACE = {
    "init": "make_initial_population",
    "crossover": "custom_crossover",
    "mutation": "custom_mutation",
}


# ----------------------------------------------------------------------------------------
# Configuraciones
# ----------------------------------------------------------------------------------------
CONFIGS = {
    # ---- Task 1 and Task 3 (basic algorithms) ---------------------------------------
    "baseline":    {"kind": "baseline"},
    "single_1_1":  {"kind": "single", "w_pref": 1, "w_balance": 1},
    "single_5_1":  {"kind": "single", "w_pref": 5, "w_balance": 1},
    "single_1_5":  {"kind": "single", "w_pref": 1, "w_balance": 5},
    "multi_nsga2": {"kind": "multi"},


    # ---- pygad.GA parameter sweep (one parameter changed at a time) ----

    # Population size (parents kept at ~20% of the population)
    "pop30":    {"kind": "baseline", "ga_kwargs": {"sol_per_pop": 30,  "num_parents_mating": 6}},
    "pop120":   {"kind": "baseline", "ga_kwargs": {"sol_per_pop": 120, "num_parents_mating": 24}},
    # Mutation rate: % of genes mutated in each offspring (lower and higher than the default 10)
    "mut5":     {"kind": "baseline", "ga_kwargs": {"mutation_percent_genes": 5}},
    "mut25":    {"kind": "baseline", "ga_kwargs": {"mutation_percent_genes": 25}},
    # Parent selection: rank selection instead of tournament
    "sel_rank": {"kind": "baseline", "ga_kwargs": {"parent_selection_type": "rank"}},
    # Elitism: no best individual is copied to the next generation (default is 1)
    "elit0":    {"kind": "baseline", "ga_kwargs": {"keep_elitism": 0}},

    # ---- Task 2 TODO: change or remove !!! -------------------------------------------
    "task2_init": {"kind": "baseline", "task2": {"init": True}},
    "task2_ops":  {"kind": "baseline", "task2": {"crossover": True, "mutation": True}},
    "task2_full": {"kind": "baseline", "task2": {"init": True, "crossover": True, "mutation": True}},
    "task2_full_single": {"kind": "single", "w_pref": 1, "w_balance": 1,
                          "task2": {"init": True, "crossover": True, "mutation": True}},
}

# Default values, according to the configuration type. 
for _name, _cfg in CONFIGS.items():
    _cfg.setdefault("ga_kwargs", {})
    _cfg.setdefault("stop_at_feasible", _cfg["kind"] == "baseline")


# ----------------------------------------------------------------------------------------
# Experiments
# ----------------------------------------------------------------------------------------
SMALL = ["small_easy", "small_hard"]
LARGE = ["large_easy", "large_hard"]
FAILS = ["fail_capacity", "fail_teacher", "fail_soft_conflict"]

PARAM_CONFIGS = ["baseline", "pop30", "pop120", "mut5", "mut25", "sel_rank", "elit0"]

EXPERIMENTS = {
    # Task 4 - compare small/large and easy/hard (and Task 1 vs Task 3) TODO: Add task 2 on different sizes
    "datasets": {
        "generations": 6000,
        "groups": [
            {"datasets": SMALL + LARGE, "configs": ["baseline", "single_1_1", "multi_nsga2"]},
        ],
    },
    # Task 3 - single fitness weights versus NSGA-II
    "task3_weights": {
        "generations": 6000,
        "groups": [
            {"datasets": ["small_easy", "small_hard", "large_easy"], "configs": ["single_1_1", "single_5_1", "single_1_5", "multi_nsga2"]},
        ],
    },
    # Task 4 - effect of pygad.GA parameters
    "params": {
        "generations": 6000,
        "groups": [
            {"datasets": ["small_easy", "small_hard", "large_easy"], "configs": PARAM_CONFIGS},
        ],
    },
    # Task 4 - GA failure cases
    "failures": {
        "generations": 6000,
        "groups": [
            {"datasets": FAILS, "configs": ["baseline", "single_1_1", "multi_nsga2"]},
        ],
},
    # Task 4 - Task 2 (initial population + own operators) compared to Task 1 / Task 3 TODO: change or remove
    "task2": {
        "generations": 6000,
        "groups": [
            {"datasets": ["small_hard", "large_easy", "large_hard"],
             "configs": ["baseline", "task2_init", "task2_ops", "task2_full",
                         "single_1_1", "task2_full_single"]},
        ],
    },
}


def get_experiment(name):
    if name not in EXPERIMENTS:
        raise KeyError(f"Experimento desconocido '{name}'. Disponibles: {', '.join(EXPERIMENTS)}")
    return EXPERIMENTS[name]