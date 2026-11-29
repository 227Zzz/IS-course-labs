# Task 4 — Input datasets
LOS LARGE SE HAN CAMBIADOOOO

Different input-file sets for evaluating the scheduling GA.

Teachers and courses use generic names (`TeacherX`, `CourseX`) because
the largest examples would otherwise get too verbose.

Each folder contains the four standard files:
`Classes.txt`, `Classrooms.txt`, `Teachers.txt`, `Preferences.txt`.

## Failure cases (GA cannot reach `hard_penalty = 0`)

| Folder | Why it fails |
|---|---|
| `fail_capacity` | **Infeasible by capacity.** 79 h of lectures > 62 h of available classroom time. No feasible solution exists. |
| `fail_large_tight` | **Teacher / temporal bottleneck.** Many long lectures but very few capable teachers; most classrooms also have short availability windows, so 3 h lectures can barely fit. |
| `fail_soft_conflict` | **Impossible preferences (soft).** Every teacher likes only the *same* 1 h slot and dislikes the rest. Demand (77 h) ≫ available "liked" hours (14 h). Hard is satisfiable; soft never is. |
| `fail_teacher` | **Single-teacher bottleneck.** `Course01` is 16 h long and only one teacher can teach it — that teacher also has another course. 16 h > the daily teaching window → unavoidable overlap. |

## Regular cases (used for convergence / parameter comparisons)

| Folder | Size | Difficulty | Notes |
|---|---|---|---|
| `small_easy` | few courses / rooms / teachers | easy | slack in rooms and teachers; preferences easy to satisfy |
| `small_hard` | few courses / rooms / teachers | hard | tight on rooms or teachers; preferences conflict more |
| `large_easy` | many courses / rooms / teachers | easy | stress test for runtime, but feasible and soft-friendly |
| `large_hard` | many courses / rooms / teachers | hard | large *and* tight; tests where the GA struggles |

## How they are used

- **Failure cases** → show that the GA stops at `hard_penalty > 0`, and
  explain *why* (capacity, teacher bottleneck, soft impossibility).
- **Regular cases** → compare convergence speed, final `preference_cost`
  and `balance_std`, and timing between `small` / `large` and
  `easy` / `hard`.
