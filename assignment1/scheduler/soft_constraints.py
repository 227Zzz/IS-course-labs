"""Task 3: Soft constraint funcions concidering teacher preferences and teacher balance, 
single and multi-objective fitness.
"""
from pathlib import Path
from statistics import pstdev
import math

from .constraints import hard_penalty

DISLIKE_COST = 2    # cost per lecture-hour inside a "dislikes" interval
NOT_LIKED_COST = 1  # cost per lecture-hour outside the "likes" interval


"""Constraint functions"""

def preference_cost(inputs, schedule):
    """Teacher preferences constraint. Lower is better. We calculate the penalty per lecture-hour: +2 if disliked, +1 if outside likes, else 0.
"""
    preferences = inputs["preferences"]
    cost = 0
    for (_, duration), assignment in zip(inputs["lectures"], schedule):
        pref = preferences[assignment["teacher"]]
        start = assignment["start"]
        for hour in range(start, start + duration):
            if pref.dislikes and pref.dislikes.start <= hour < pref.dislikes.end:
                cost += DISLIKE_COST
            elif pref.likes and not (pref.likes.start <= hour < pref.likes.end):
                cost += NOT_LIKED_COST
    return cost


def teacher_hours(inputs, schedule):
    """Total teaching hours per teacher."""
    hours = [0] * len(inputs["teachers"]) # Each teacher 0 hours at the start
    for (_, duration), assignment in zip(inputs["lectures"], schedule):
        hours[assignment["teacher"]] += duration
    return hours


def balance_cost(inputs, schedule):
    """Lower is better: standard deviation of hours per teacher (0 = perfectly balanced)."""
    return pstdev(teacher_hours(inputs, schedule))

""""""


"""Normalization: so soft constraints doesn't affect hard contsraint"""

def max_preference_cost(inputs):
    """Worst possible preference cost: every lecture-hour pays the largest per-hour cost."""
    total_hours = sum(duration for _, duration in inputs["lectures"])
    return max(DISLIKE_COST, NOT_LIKED_COST) * total_hours


def max_balance_cost(inputs):
    """Worst possible std: one teacher gets all H hours, the other n-1 get 0.

    mean = H/n, variance = H^2 (n-1) / n^2, so std = H * sqrt(n-1) / n.
    """
    total_hours = sum(duration for _, duration in inputs["lectures"])
    n = len(inputs["teachers"])
    return total_hours * math.sqrt(n - 1) / n

""""""

"""Fitness"""


def make_single_fitness(inputs, w_pref=1.0, w_balance=1.0, hard_weight=1000):
    """One scalar fitness. Use: run_ga(inputs, fitness_fn=make_single_fitness(inputs))."""
    if hard_weight <= w_pref + w_balance:
        raise ValueError("hard_weight must be larger than w_pref + w_balance")

    max_pref = max_preference_cost(inputs) or 1   # "or 1" avoids dividing by 0
    max_bal = max_balance_cost(inputs) or 1

    def fitness(inputs, schedule):
        hard = hard_penalty(inputs, schedule)
        pref = preference_cost(inputs, schedule) / max_pref      # in [0, 1]
        bal = balance_cost(inputs, schedule) / max_bal           # in [0, 1]
        return -(hard_weight * hard + w_pref * pref + w_balance * bal)

    return fitness


def make_multi_fitness(inputs, hard_weight=1000):
    """[preferences, balance] objectives.

    Use: run_ga(inputs, fitness_fn=make_multi_fitness(inputs), parent_selection_type="nsga2").
    """
    if hard_weight <= 1:
        raise ValueError("hard_weight must be larger than 1 (the max of each normalized objective)")

    max_pref = max_preference_cost(inputs) or 1
    max_bal = max_balance_cost(inputs) or 1

    def fitness(inputs, schedule):
        hard = hard_weight * hard_penalty(inputs, schedule)
        pref = preference_cost(inputs, schedule) / max_pref
        bal = balance_cost(inputs, schedule) / max_bal
        return [-hard - pref, -hard - bal] #returns a list with two values depending on the objective

    return fitness
