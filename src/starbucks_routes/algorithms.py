import itertools
import random


def create_random_route(number_of_stops, depot_index):
    """Create a shuffled route that always starts from the depot."""
    route = list(range(number_of_stops))
    route.remove(depot_index)
    random.shuffle(route)
    return [depot_index] + route


def brute_force(objective_function, number_of_stops, depot_index, distance_matrix=None):
    """Try every possible route order. Only use this for small datasets."""
    store_indexes = list(range(number_of_stops))
    store_indexes.remove(depot_index)
    best_route = None
    best_value = float("inf")

    for order in itertools.permutations(store_indexes):
        route = [depot_index] + list(order)
        value = objective_function(route)
        if value < best_value:
            best_value = value
            best_route = route

    return best_route, best_value, [{"iteration": 1, "objective_value": best_value, "route": best_route[:]}]


def crossover(parent_1, parent_2, depot_index):
    """Combine two parent routes while keeping the depot in the first position."""
    start = random.randint(1, len(parent_1) - 3)
    end = random.randint(start + 1, len(parent_1) - 1)
    child = [None] * len(parent_1)
    child[0] = depot_index
    child[start:end] = parent_1[start:end]
    position = 1

    for store in parent_2:
        if store not in child:
            while child[position] is not None:
                position += 1
            child[position] = store

    return child


def mutate(route, mutation_rate):
    """Randomly swap two stops to keep the search from getting stuck."""
    if random.random() < mutation_rate:
        i = random.randint(1, len(route) - 1)
        j = random.randint(1, len(route) - 1)
        route[i], route[j] = route[j], route[i]
    return route


def genetic_algorithm(
    objective_function,
    number_of_stops,
    depot_index,
    distance_matrix=None,
    population_size=180,
    generations=600,
    mutation_rate=0.2,
    crossover_rate=0.9,
):
    """Optimise routes using selection, crossover, and mutation."""
    if number_of_stops <= 3:
        route = list(range(number_of_stops))
        if route[0] != depot_index:
            route.remove(depot_index)
            route.insert(0, depot_index)
        value = objective_function(route)
        return route, value, [{"iteration": 1, "objective_value": value, "route": route[:]}]

    population = [
        create_random_route(number_of_stops, depot_index)
        for _ in range(population_size)
    ]
    history = []

    for iteration in range(1, generations + 1):
        population.sort(key=objective_function)
        best_candidate = population[0]
        history.append({
            "iteration": iteration,
            "objective_value": objective_function(best_candidate),
            "route": best_candidate[:],
        })
        new_population = population[:20]

        while len(new_population) < population_size:
            parent_1 = random.choice(population[:50])
            parent_2 = random.choice(population[:50])
            child = (
                crossover(parent_1, parent_2, depot_index)
                if random.random() < crossover_rate
                else parent_1[:]
            )
            new_population.append(mutate(child, mutation_rate))

        population = new_population

    best_route = min(population, key=objective_function)
    return best_route, objective_function(best_route), history


def ant_colony_optimisation(
    objective_function,
    number_of_stops,
    depot_index,
    distance_matrix,
    number_of_ants=90,
    iterations=350,
    alpha=1,
    beta=3,
    evaporation_rate=0.5,
    pheromone_strength=1.0,
):
    """Optimise routes by reinforcing stop-to-stop links found by better ants."""
    if number_of_stops <= 2:
        route = list(range(number_of_stops))
        if route[0] != depot_index:
            route.remove(depot_index)
            route.insert(0, depot_index)
        value = objective_function(route)
        return route, value, [{"iteration": 1, "objective_value": value, "route": route[:]}]

    pheromone = [[1 for _ in range(number_of_stops)] for _ in range(number_of_stops)]
    best_route = None
    best_value = float("inf")
    history = []

    for _ in range(iterations):
        all_routes = []

        for _ in range(number_of_ants):
            route = [depot_index]
            unvisited = list(range(number_of_stops))
            unvisited.remove(depot_index)
            current_store = depot_index

            while unvisited:
                weights = []
                for next_store in unvisited:
                    distance = distance_matrix[current_store][next_store] or 0.0001
                    pheromone_value = pheromone[current_store][next_store] ** alpha
                    distance_value = (1 / distance) ** beta
                    weights.append(pheromone_value * distance_value)

                total = sum(weights)
                next_store = (
                    random.choice(unvisited)
                    if total == 0
                    else random.choices(unvisited, weights=[w / total for w in weights])[0]
                )
                route.append(next_store)
                unvisited.remove(next_store)
                current_store = next_store

            value = objective_function(route)
            all_routes.append((route, value))
            if value < best_value:
                best_value = value
                best_route = route

        history.append({
            "iteration": len(history) + 1,
            "objective_value": best_value,
            "route": best_route[:] if best_route else [],
        })

        for i in range(number_of_stops):
            for j in range(number_of_stops):
                pheromone[i][j] *= 1 - evaporation_rate

        for route, value in all_routes:
            pheromone_amount = pheromone_strength / max(value, 0.0001)
            for index, current_store in enumerate(route):
                next_store = route[(index + 1) % len(route)]
                pheromone[current_store][next_store] += pheromone_amount
                pheromone[next_store][current_store] += pheromone_amount

    return best_route, best_value, history


def create_nearby_route(route):
    """Create a nearby solution by swapping two non-depot stops."""
    new_route = route[:]
    i = random.randint(1, len(new_route) - 1)
    j = random.randint(1, len(new_route) - 1)
    new_route[i], new_route[j] = new_route[j], new_route[i]
    return new_route


def forest_algorithm(
    objective_function,
    number_of_stops,
    depot_index,
    distance_matrix=None,
    forest_size=150,
    iterations=500,
):
    """Optimise routes by growing small variations around the best candidates."""
    if number_of_stops <= 2:
        route = list(range(number_of_stops))
        if route[0] != depot_index:
            route.remove(depot_index)
            route.insert(0, depot_index)
        value = objective_function(route)
        return route, value, [{"iteration": 1, "objective_value": value, "route": route[:]}]

    forest = [
        create_random_route(number_of_stops, depot_index)
        for _ in range(forest_size)
    ]
    history = []

    for iteration in range(1, iterations + 1):
        forest.sort(key=objective_function)
        best_candidate = forest[0]
        history.append({
            "iteration": iteration,
            "objective_value": objective_function(best_candidate),
            "route": best_candidate[:],
        })
        best_trees = forest[:30]
        new_forest = best_trees[:]

        for tree in best_trees:
            for _ in range(3):
                new_forest.append(create_nearby_route(tree))

        while len(new_forest) < forest_size:
            new_forest.append(create_random_route(number_of_stops, depot_index))

        forest = new_forest

    best_route = min(forest, key=objective_function)
    return best_route, objective_function(best_route), history
