def recommend_route(results_df, objective_name):
    """Pick the best recommendation using objective quality plus runtime."""
    objective_df = results_df[results_df["Objective"] == objective_name].copy()
    if objective_df.empty:
        objective_df = results_df.copy()
    if objective_df.empty:
        return None

    main_column = "Distance km" if objective_name == "Minimise Distance" else "Cost GBP"
    best_value = objective_df[main_column].min()
    slowest_runtime = objective_df["Runtime s"].max()
    objective_df["Value Score"] = objective_df[main_column] / best_value if best_value else 1.0
    objective_df["Runtime Score"] = objective_df["Runtime s"] / slowest_runtime if slowest_runtime else 1.0
    objective_df["Recommendation Score"] = (
        0.80 * objective_df["Value Score"]
        + 0.20 * objective_df["Runtime Score"]
    )
    return objective_df.sort_values("Recommendation Score").iloc[0]


def print_recommendation(row, objective_name):
    """Print a readable command-line recommendation summary."""
    print("=" * 80)
    print("ROUTE ADVISOR")
    print("=" * 80)
    print("Objective:", objective_name)
    print("Recommended algorithm:", row["Algorithm"])
    print("Distance:", round(row["Distance km"], 2), "km")
    print("Cost: GBP", round(row["Cost GBP"], 2))
    print("Runtime:", round(row["Runtime s"], 4), "seconds")
    print()
    print("Reason:")
    print("This algorithm is recommended because it balances route quality and runtime.")
    print()
    print("Recommended route:")
    print(row["Route Text"])
