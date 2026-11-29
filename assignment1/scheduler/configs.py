"""Configuraciones de algoritmos y definicion de experimentos (Task 4).

Todo lo que se puede variar vive AQUI. El runner (task3_evaluation.py) solo lee este fichero.

Una CONFIGURACION describe UN algoritmo:
    kind     : "baseline" (solo restricciones duras, Task 1)
               "single"   (un fitness = duras + preferencias + balance)
               "multi"    (NSGA-II con 2 objetivos [preferencias, balance])
    w_pref, w_balance : pesos del fitness "single"
    ga_kwargs : cualquier parametro de pygad.GA / run_ga (sol_per_pop, num_parents_mating,
                parent_selection_type, crossover_type, mutation_percent_genes, keep_elitism...)
    stop_at_feasible : parar en cuanto aparece un horario factible (por defecto True solo en baseline)
    task2    : {"init": bool, "crossover": bool, "mutation": bool} -> usa scheduler/task2.py
               (el fichero de tu companera; ver TASK2_INTERFACE mas abajo)

Un EXPERIMENTO es una lista de "grupos": cada grupo = (datasets x configuraciones).
Asi se puede, por ejemplo, correr NSGA-II solo en los datasets pequenos.
"""

HARD_WEIGHT = 1000  # peso de una violacion dura; debe superar con creces cualquier coste blando
HISTORY_EVERY = 10  # guardar el mejor fitness cada N generaciones
DEFAULT_SEEDS = [42, 43, 44, 45, 46]


# ----------------------------------------------------------------------------------------
# Interfaz esperada del fichero scheduler/task2.py (companera)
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
    # ---- Task 1 y Task 3 (algoritmos principales) ---------------------------------------
    "baseline":    {"kind": "baseline"},
    "single_1_1":  {"kind": "single", "w_pref": 1, "w_balance": 1},
    "single_5_1":  {"kind": "single", "w_pref": 5, "w_balance": 1},
    "single_1_5":  {"kind": "single", "w_pref": 1, "w_balance": 5},
    "multi_nsga2": {"kind": "multi"},

    # ---- Barrido de parametros de pygad.GA (todos con fitness baseline = solo duras) -----
    # La referencia es "baseline": sol_per_pop=60, num_parents_mating=12, tournament,
    # single_point, mutacion "random" por defecto, keep_elitism=1.
    "pop30":         {"kind": "baseline", "ga_kwargs": {"sol_per_pop": 30,  "num_parents_mating": 6}},
    "pop120":        {"kind": "baseline", "ga_kwargs": {"sol_per_pop": 120, "num_parents_mating": 24}},
    "mut5":          {"kind": "baseline", "ga_kwargs": {"mutation_percent_genes": 5}},
    "mut25":         {"kind": "baseline", "ga_kwargs": {"mutation_percent_genes": 25}},
    "mut_adaptive":  {"kind": "baseline", "ga_kwargs": {"mutation_type": "adaptive",
                                                        "mutation_percent_genes": [25, 5]}},
    "sel_rws":       {"kind": "baseline", "ga_kwargs": {"parent_selection_type": "rws"}},
    "sel_rank":      {"kind": "baseline", "ga_kwargs": {"parent_selection_type": "rank"}},
    "cx_two_points": {"kind": "baseline", "ga_kwargs": {"crossover_type": "two_points"}},
    "cx_uniform":    {"kind": "baseline", "ga_kwargs": {"crossover_type": "uniform"}},
    "elit0":         {"kind": "baseline", "ga_kwargs": {"keep_elitism": 0}},
    "elit5":         {"kind": "baseline", "ga_kwargs": {"keep_elitism": 5}},

    # ---- Task 2 (necesitan scheduler/task2.py) -------------------------------------------
    "task2_init": {"kind": "baseline", "task2": {"init": True}},
    "task2_ops":  {"kind": "baseline", "task2": {"crossover": True, "mutation": True}},
    "task2_full": {"kind": "baseline", "task2": {"init": True, "crossover": True, "mutation": True}},
    "task2_full_single": {"kind": "single", "w_pref": 1, "w_balance": 1,
                          "task2": {"init": True, "crossover": True, "mutation": True}},
}

# Valores por defecto segun el tipo de configuracion
for _name, _cfg in CONFIGS.items():
    _cfg.setdefault("ga_kwargs", {})
    _cfg.setdefault("stop_at_feasible", _cfg["kind"] == "baseline")


# ----------------------------------------------------------------------------------------
# Experimentos
# ----------------------------------------------------------------------------------------
SMALL = ["small_easy", "small_hard"]
LARGE = ["large_easy", "large_hard"]
FAILS = ["fail_capacity", "fail_teacher", "fail_soft_conflict"]

PARAM_CONFIGS = ["baseline", "pop30", "pop120", "mut5", "mut25", "mut_adaptive",
                 "sel_rws", "sel_rank", "cx_two_points", "cx_uniform", "elit0", "elit5"]

EXPERIMENTS = {
    # Task 4 - comparar small/large y easy/hard (y Task 1 frente a Task 3)
    "datasets": {
        "generations": 6000,
        "groups": [
            {"datasets": SMALL + LARGE, "configs": ["baseline", "single_1_1", "multi_nsga2"]},
        ],
    },
    # Task 3 - pesos del fitness unico frente a NSGA-II (+ frente de Pareto)
    "task3_weights": {
        "generations": 6000,
        "groups": [
            {"datasets": SMALL, "configs": ["single_1_1", "single_5_1", "single_1_5", "multi_nsga2"]},
        ],
    },
    # Task 4 - efecto de los parametros de pygad.GA
    "params": {
        "generations": 6000,
        "groups": [
            {"datasets": ["small_hard", "large_easy"], "configs": PARAM_CONFIGS},
        ],
    },
    # Task 4 - donde falla el GA
    "failures": {
        "generations": 6000,
        "groups": [
            {"datasets": FAILS, "configs": ["baseline", "single_1_1", "multi_nsga2"]},
        ],
},
    # Task 4 - Task 2 (poblacion inicial + operadores propios) frente a Task 1 / Task 3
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