"""Task 2 initialization, crossover, and mutation for lecture triples."""

from random import Random
import numpy as np

from .chromosome import build_gene_space


def random_assignment(inputs, gene_space, lecture_index, rng):
    """Choose a qualified teacher and a room/time combination that fits."""
    duration = inputs["lectures"][lecture_index][1]
    room = rng.choice(gene_space[3 * lecture_index])
    opening, closing = list(inputs["classrooms"].values())[room]
    start = rng.randint(opening, closing - duration)
    teacher = rng.choice(gene_space[3 * lecture_index + 2])
    return [room, start, teacher]


def has_conflict(inputs, lecture_index, assignment, placed):
    """Check this assignment against the lectures already placed."""
    room, start, teacher = assignment
    end = start + inputs["lectures"][lecture_index][1]
    for other_index, other in placed:
        other_room, other_start, other_teacher = other
        other_end = other_start + inputs["lectures"][other_index][1]
        if start < other_end and other_start < end:
            if room == other_room or teacher == other_teacher:
                return True
    return False


def make_initial_population(inputs, n, seed=None):
    """Place lectures in input order; try up to 20 assignments per lecture.

    If all attempts conflict, keep the last assignment and let the GA improve it.
    This avoids an endless search when a conflict-free placement is unavailable.
    """
    rng = Random(seed)
    gene_space = build_gene_space(inputs)
    population = []
    for _ in range(n):
        chromosome = []
        placed = []
        for i in range(len(inputs["lectures"])):
            for _ in range(20):
                assignment = random_assignment(inputs, gene_space, i, rng)
                if not has_conflict(inputs, i, assignment, placed):
                    break
            chromosome.extend(assignment)
            placed.append((i, assignment))
        population.append(chromosome)
    return population


def custom_crossover(parents, offspring_size, ga_instance):
    """Use single-point crossover, cutting only between whole lectures.

    Parental assignments stay together, but conflicts between lectures can remain.
    """
    rng = ga_instance.python_random_generator
    lecture_count = offspring_size[1] // 3
    children = []
    for _ in range(offspring_size[0]):
        parent1 = parents[rng.randrange(len(parents))]
        parent2 = parents[rng.randrange(len(parents))]
        child = parent1.copy()
        if lecture_count > 1:
            cut = 3 * rng.randint(1, lecture_count - 1)
            child[cut:] = parent2[cut:]
        children.append(child)
    return np.array(children, dtype=int).reshape(offspring_size)


def custom_mutation(offspring, ga_instance):
    """Reassign one randomly chosen lecture per child.

    The replacement fits room hours and teacher qualifications. It can still
    conflict with other lectures. Built-in mutation percentages do not apply.
    """
    rng = ga_instance.python_random_generator
    inputs = ga_instance.scheduling_inputs
    gene_space = ga_instance.gene_space
    mutated = offspring.copy()
    for child in mutated:
        i = rng.randrange(len(inputs["lectures"]))
        child[3 * i:3 * i + 3] = random_assignment(inputs, gene_space, i, rng)
    return mutated
