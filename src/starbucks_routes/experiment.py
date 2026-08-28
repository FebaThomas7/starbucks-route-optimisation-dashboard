import math
import random
import time

import pandas as pd

from .algorithms import (
    ant_colony_optimisation,
    brute_force,
    forest_algorithm,
    genetic_algorithm,
)
from .metrics import RouteEvaluator


def route_to_text(route, stores):
    """Convert a route index list into a readable store-to-store path."""
    route_names = [stores[index].name for index in route]
    route_names.append(stores[route[0]].name)
    return " -> ".join(route_names)


def enrich_convergence_history(history, evaluator, final_route, final_objective_value):
    """Standardise algorithm history so result exports have the same columns."""
    if not history:
        history = [{
            "iteration": 1,
            "objective_value": final_objective_value,
            "route": final_route,
        }]

    enriched_history = []
    for index, entry in enumerate(history, start=1):
        if isinstance(entry, dict):
            route = entry.get("route") or final_route
            iteration = int(entry.get("iteration", index))
            objective_value = float(entry.get("objective_value", final_objective_value))
        else:
            route = final_route
            iteration = index
            objective_value = float(entry)

        enriched_history.append({
            "iteration": iteration,
            "best_distance_km": evaluator.route_distance(route),
            "best_cost_gbp": evaluator.route_cost(route),
            "best_objective_value": objective_value,
            "route": route[:],
        })

    return enriched_history


def run_algorithm(
    dataset_name,
    objective_name,
    algorithm_name,
    algorithm_function,
    objective_function,
    evaluator,
    depot_index,
    random_seed=42,
):
    """Run one algorithm/objective pair and collect route metrics."""
    random.seed(int(random_seed))
    start_time = time.time()
    route, value, history = algorithm_function(
        objective_function=objective_function,
        number_of_stops=len(evaluator.stores),
        depot_index=depot_index,
        distance_matrix=evaluator.distance_matrix,
    )
    end_time = time.time()
    history = enrich_convergence_history(history, evaluator, route, value)

    return {
        "Dataset": dataset_name,
        "Objective": objective_name,
        "Algorithm": algorithm_name,
        "Objective Value": value,
        "Distance km": evaluator.route_distance(route),
        "Cost GBP": evaluator.route_cost(route),
        "Runtime s": end_time - start_time,
        "Number of Stops": len(evaluator.stores),
        "Possible Brute Force Routes": math.factorial(len(evaluator.stores) - 1),
        "Route": route,
        "History": history,
        "Route Text": route_to_text(route, evaluator.stores),
    }


def run_dataset(dataset_name, stores, depot_index=0, include_brute_force=False):
    """Run all configured objectives and algorithms for a dataset."""
    evaluator = RouteEvaluator(stores)
    algorithms = []

    if include_brute_force:
        algorithms.append(("Brute Force", brute_force))

    algorithms.extend([
        ("Genetic Algorithm", genetic_algorithm),
        ("Ant Colony Optimisation", ant_colony_optimisation),
        ("Forest-inspired Algorithm", forest_algorithm),
    ])

    objectives = [
        ("Minimise Distance", evaluator.route_distance),
        ("Minimise Cost", evaluator.route_cost),
    ]

    results = []
    for objective_name, objective_function in objectives:
        for algorithm_name, algorithm_function in algorithms:
            results.append(
                run_algorithm(
                    dataset_name,
                    objective_name,
                    algorithm_name,
                    algorithm_function,
                    objective_function,
                    evaluator,
                    depot_index,
                )
            )

    return pd.DataFrame(results)
