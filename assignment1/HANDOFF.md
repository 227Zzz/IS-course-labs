# Handoff for Tasks 3 and 4

The Task 1 baseline GA and an experiment recorder are ready to build on. Task 2 (the improved GA) is not included yet. Its code and an execution example will follow in a separate update so the Task 4 author can run comparisons. All included JSON files are Task 1 baseline results.

## Start here

- **Run it:** Section 1.
- **Task 3 (soft constraints):** Sections 3–5 (data model, functions, fitness examples).
- **Task 4 (experiments):** Sections 6–7 (recorder and sample results).

Status:

- [x] Task 1 baseline GA and experiment recording are implemented.
- [x] Three 150-generation baseline samples are included. All three still end with hard-constraint violations (Section 7).
- [x] A separate 6,000-generation baseline sample with seed 42 ends with zero hard penalty. It provides a feasible timetable example (Section 7).
- [ ] Task 2: custom initial populations, crossover and mutation. `run_ga()` already accepts them as arguments.

## 1. Quick start

Run everything from the `assignment1/` folder, in an environment with PyGAD installed (`pip install pygad`). The samples were tested with PyGAD 3.9.2.

```python
from scheduler.parsing import parse_inputs
from scheduler.chromosome import decode
from scheduler.constraints import hard_penalty
from scheduler.display import show_schedule
from scheduler.ga_runner import run_ga

inputs = parse_inputs("sem1_files")      # read the input files
ga = run_ga(inputs)                      # baseline GA (fitness = -hard_penalty)

solution, fitness, _ = ga.best_solution(ga.last_generation_fitness)
schedule = decode(solution)
show_schedule(inputs, schedule)
```

`run_ga(inputs)` uses 150 generations by default and may finish with violations. Fitness is the negative hard penalty, so 0 means feasible under the encoding in Section 3.

Each module also has its own check, and the demo runs the whole pipeline on the sample files:

```bash
python -m scheduler.parsing
python -m scheduler.chromosome
python -m scheduler.constraints
python -m scheduler.ga_runner
python -m scheduler.task1_demo
```

## 2. Project structure

Local virtual environments and Python caches are not part of the handoff.

```text
assignment1/
├── HANDOFF.md                  this file
├── IS_Seminar_1_2026-1.pdf     the assignment text
├── sem1_files/                 sample input data
│   ├── Classes.txt
│   ├── Classrooms.txt
│   ├── Teachers.txt
│   └── Preferences.txt         not read by parse_inputs; Task 3 reads it
├── scheduler/
│   ├── parsing.py              input files -> `inputs`
│   ├── chromosome.py           build_gene_space() + decode()
│   ├── constraints.py          hard_penalty() (hard constraints only)
│   ├── display.py              show_schedule()
│   ├── ga_runner.py            run_ga()
│   ├── task1_demo.py           end-to-end demo
│   └── experiments.py          run_experiment() + save_result()
├── experiments/
│   ├── __init__.py             marks the folder as a Python package
│   └── run_baseline.py         runs the baseline for several seeds
└── results/                    one JSON file per experiment
    ├── baseline_seed7_g150_p60.json
    ├── baseline_seed19_g150_p60.json
    ├── baseline_seed42_g150_p60.json
    └── baseline_long_seed42_g6000_p60.json
```

## 3. Data model \[Task 3\]

`parse_inputs` returns an `inputs` dictionary:

| Key | Meaning |
| --- | --- |
| `lectures` | One `(course, duration_in_hours)` tuple per lecture, in input order. Repeated tuples are separate lectures. |
| `classrooms` | Room name -> opening and closing hours. |
| `teachers` | Teacher name -> courses they can teach. |

Course names are lowercase. Room and teacher IDs are integers starting at 0, in the order they appear in their input files. `parse_inputs` reads only `Classes.txt`, `Classrooms.txt` and `Teachers.txt`; Task 3 must read `Preferences.txt` separately.

**Chromosome.** 3 genes per lecture, in lecture order: `[room_id, start_hour, teacher_id]` (length = `3 * len(lectures)`). A full chromosome assigns every lecture exactly once.

- The gene space restricts teacher candidates to teachers qualified for the course. Custom populations and operators must keep their values inside the gene spaces.
- Start-hour candidates include every hour at which the lecture fits in at least one room. Room and start are separate genes, so a lecture can still land in a room that is closed at that time. The hard penalty checks this.

**Decoded schedule.** `decode(chromosome)` returns a list of dictionaries, one per lecture, in the same order as `inputs["lectures"]`, each with the integer fields `room`, `start` and `teacher`:

```python
print(decode([0, 10, 1])[0])
# {'room': 0, 'start': 10, 'teacher': 1}
```

Use dictionary access such as `schedule[i]["teacher"]`. The course and duration are not in the decoded row; take them from `inputs["lectures"][i]`. Build teacher preferences and workload balance on this decoded schedule, and keep it in lecture order: sorting it separately breaks its correspondence with the input lectures.

## 4. Function reference \[Task 3\]

| Function | Purpose |
| --- | --- |
| `parse_inputs(folder)` | Reads `Classes.txt`, `Classrooms.txt` and `Teachers.txt` and returns `inputs`. Does not read `Preferences.txt`. |
| `build_gene_space(inputs)` | Three candidate lists per lecture: room ID, start hour, teacher ID. |
| `decode(chromosome)` | Chromosome -> decoded schedule (Section 3). |
| `hard_penalty(inputs, schedule)` | Number of hard-constraint violations; 0 = feasible. |
| `show_schedule(inputs, schedule)` | Prints one line per lecture: room, start-end, course, teacher. Sorted by room name, then start hour. |
| `run_ga(inputs, **kwargs)` | Runs the GA and returns the fitted PyGAD instance. |

### `hard_penalty`

These checks assume a full chromosome whose values follow the gene spaces. Under that contract, 0 means the schedule is feasible.

- +1 for each lecture outside its room's opening hours.
- For each hour, a room (or teacher) booked by *n* lectures adds *n - 1* points for that resource, so three lectures at once = 2 points.
- Back-to-back lectures may share a room and a teacher.
- Check: `python -m scheduler.constraints` prints `Hard penalty: 1` for the built-in example (one hour of room overlap).

### `run_ga`

- Default fitness is `-hard_penalty(inputs, schedule)` (higher is better).
- Task 2 hooks: `initial_population`, `crossover_type`, `mutation_type`. Every supplied chromosome must follow the gene spaces.
- Any other PyGAD setting (e.g. `on_generation`, `num_generations`, `random_seed`) can be passed by keyword.
- Best solution: `ga.best_solution(ga.last_generation_fitness)` returns `(solution, fitness, index)`; passing the last generation's fitness lets PyGAD reuse it instead of recomputing. The final population and its objective values are `ga.population` and `ga.last_generation_fitness`.

## 5. Task 3 extensions

For a single fitness, `fitness_fn(inputs, schedule)` receives the decoded schedule and returns the **entire** score, so include the hard penalty in it. Pick a hard-penalty weight larger than the possible total soft cost on your dataset (the examples use 1,000), so soft improvements can never compensate for a hard violation.

`preference_cost` and `balance_cost` are placeholders, not part of `scheduler`; the Task 3 author writes them. Lower cost = better schedule. For balance, sum the lecture durations per teacher, including teachers with zero hours.

```python
def my_score(inputs, schedule):
    return (-1000 * hard_penalty(inputs, schedule)
            - preference_cost(inputs, schedule)
            - balance_cost(inputs, schedule))

ga = run_ga(inputs, fitness_fn=my_score)
```

For multiple objectives, return a list and use NSGA-II parent selection:

```python
def my_scores(inputs, schedule):
    hard = 1000 * hard_penalty(inputs, schedule)
    return [-hard - preference_cost(inputs, schedule),
            -hard - balance_cost(inputs, schedule)]

ga = run_ga(inputs, fitness_fn=my_scores, parent_selection_type="nsga2")
```

Here the weight must exceed the cost range of each objective, so every feasible schedule beats every infeasible one on both objectives. Recheck that bound on larger inputs.

## 6. Experiment recorder \[Task 4\]

The recorder runs and saves the Task 1 baseline, so you can prepare result loading and plots now. It supports only the Task 1 score (`-hard_penalty`). It does not accept Task 3 fitness functions, although `run_ga()` does, so recording Task 3 runs needs a small extension of `experiments.py`.

### `scheduler/experiments.py`

`run_experiment()` runs one GA experiment and returns a JSON-compatible dictionary. It always runs the full generation limit, even if fitness reaches 0 earlier, and needs at least one generation.

| Input | Meaning / default |
| --- | --- |
| `inputs` | Dictionary returned by `parse_inputs()` |
| `label`, `seed` | Run label (`"baseline"`) and random seed (`42`) |
| `num_generations`, `population_size` | Generation limit (`150`) and population size (`60`) |
| `initial_population` | Optional prebuilt population; its length sets the actual population size |
| `crossover_type`, `mutation_type` | Built-in names or custom functions; defaults `"single_point"` and `"random"` |

| Returned field | Contents |
| --- | --- |
| `label`, `seed`, `generations`, `population_size` | Run identity and actual run size |
| `total_seconds`, `stage_seconds` | Total runtime and accumulated fitness, selection, crossover and mutation timings |
| `best_fitness`, `hard_penalty` | Final best candidate's score and penalty; 0 means feasible |
| `chromosome`, `schedule` | Final best candidate as genes and as decoded assignments |
| `history` | Rows with `generation`, `best_fitness`, `elapsed_seconds` |
| `inputs` | Input data used for the run |

`history` records the initial population as generation 0 (via `on_fitness`), then each completed generation (via `on_generation`). Each row stores the highest fitness in that population. `elapsed_seconds` is cumulative from the start of the run, not the duration of one generation.

**Timing caveats.**

- Timing covers GA construction, execution and recording. It excludes input parsing, building a supplied initial population, and saving JSON. Add the initial-population construction time yourself when comparing initialization methods.
- Fitness timing covers the hard-penalty calculation only, excluding decoding and cached fitness reuse.
- Other stage timings are measured between lifecycle callbacks and include bookkeeping in between. They are not isolated operator times and do not sum to the total runtime.

`save_result(result, filename)` writes the dictionary to one JSON file, creates parent folders if needed, returns the path, and refuses to overwrite an existing file.

### `experiments/`

`__init__.py` marks the folder as a Python package; it runs nothing. `run_baseline.py` reads `sem1_files/` once, runs one experiment per configured seed, then saves and prints each result. The current settings are `label = "baseline_long"`, `seeds = [42]`, `generations = 6000`, and `population_size = 60`. The three shorter samples were generated with seeds 42, 7 and 19 at 150 generations.

```bash
cd assignment1
python -m experiments.run_baseline
```

Run it from `assignment1/`, not from inside `experiments/`, using a Python environment with PyGAD. There are no command-line options: edit the settings in `main()`. Existing files are never overwritten, so change the label in `main()` before repeating a configuration. Outputs are named like `results/baseline_seed42_g150_p60.json`.

A single run from a notebook in `assignment1/`:

```python
from scheduler.parsing import parse_inputs
from scheduler.experiments import run_experiment, save_result

inputs = parse_inputs("sem1_files")
result = run_experiment(inputs, label="trial", seed=42, num_generations=150)
save_result(result, "results/trial_seed42_g150_p60.json")
```

## 7. Baseline samples \[Task 4\]

The four JSON files in `results/` are Task 1 baseline runs on the sample input files. All use 60 candidates, single-point crossover, random mutation, and fitness equal to negative hard penalty. Three runs use 150 generations; the separate longer run uses 6,000. None includes Task 2 improvements.

### 150-generation samples

| File in `results/` | Seed | Final fitness | Final hard penalty | Total seconds |
| --- | --: | --: | --: | --: |
| `baseline_seed7_g150_p60.json` | 7 | -2 | 2 | 0.659 |
| `baseline_seed19_g150_p60.json` | 19 | -1 | 1 | 0.750 |
| `baseline_seed42_g150_p60.json` | 42 | -2 | 2 | 3.346 |

None of these three runs reached a feasible timetable within 150 generations. These are valid experimental outcomes: keep the files, use them to prepare plots, and include unsuccessful runs in comparisons. They do not prove that the input has no feasible solution.

**Timing.** Seed 42 took 3.3 s against about 0.7 s for the other two, and the cause was not investigated. Treat wall-clock differences between single runs as noisy and compare timings over repeated runs.

**File contents.** Each file has the fields listed in Section 6. For these three short runs, `history` has 151 rows (generation 0 plus generations 1–150). Their saved schedules are the final best candidates and still have violations. Stage timings are accumulated totals, not per-generation values. The JSON does not store the full operator settings or library versions, so keep the execution script and environment details alongside the results.

### Successful 6,000-generation sample

`baseline_long_seed42_g6000_p60.json` uses the same baseline GA with seed 42 and a larger generation budget.

| Measurement | Value |
| --- | ---: |
| Completed generations | 6,000 |
| Population size | 60 |
| Final fitness | 0 |
| Final hard penalty | 0 |
| First recorded feasible generation | 5,758 |
| Time to first recorded feasible checkpoint | 26.388 s |
| Total runtime | 27.409 s |
| History rows, including generation 0 | 6,001 |

The final chromosome follows the gene spaces, and recalculating its hard penalty gives 0. The saved schedule is therefore feasible under the Task 1 constraints. The recorder continued to generation 6,000 after first recording fitness 0 at generation 5,758, so total runtime and time to the first feasible checkpoint are different measurements.

Use this file to inspect a successful timetable and test plots that reach fitness 0. Keep the three shorter unsuccessful samples too. This run uses a different budget and must not be presented as an equal-budget comparison with them or as evidence of a Task 2 improvement. The first-feasible figures above come from `history`; the JSON does not contain separate first-feasible fields.

### Reading the JSON files

Read a sample from `assignment1/`:

```python
import json
from pathlib import Path

path = Path("results/baseline_seed42_g150_p60.json")
result = json.loads(path.read_text())
history = result["history"]

generations = [row["generation"] for row in history]
fitness = [row["best_fitness"] for row in history]
elapsed = [row["elapsed_seconds"] for row in history]
print(result["seed"], result["hard_penalty"])
```

To read the successful sample, change the path to `results/baseline_long_seed42_g6000_p60.json`; its fields have the same structure.

Use these arrays for fitness-versus-generation and fitness-versus-time plots. For baseline runs, the first history row with fitness 0 is the first recorded feasible checkpoint. If no row reaches 0, leave the discovery time missing rather than setting it to zero. The three short samples have a final success rate of 0 out of 3 under the 150-generation budget. The longer sample is one successful run at 6,000 generations; it does not establish reliability across seeds. Keep the two budgets separate when reporting success rates.

**Comparing methods.** Use the same inputs, seed lists and generation budgets, report the budget for every comparison, and count unsuccessful runs in success rates. Longer runs can be saved under new filenames.

**Still to prepare:** larger, easier and harder datasets; comparisons with the Task 2 improvements; Task 3 objective recording; the analysis notebook.
