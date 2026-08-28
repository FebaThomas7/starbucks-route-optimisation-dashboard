from pathlib import Path

import pandas as pd

from src.starbucks_routes.advisor import print_recommendation, recommend_route
from src.starbucks_routes.data import DEPOT_INDEX, FULL_DATASET, SMALL_VALIDATION_DATASET
from src.starbucks_routes.experiment import run_dataset


OUTPUT_DIR = Path("outputs")
OUTPUT_DIR.mkdir(exist_ok=True)


def main():
    """Run the command-line experiment and export a CSV summary."""
    print("Running small validation dataset...")
    small_results_df = run_dataset(
        "Small Abu Dhabi validation subset",
        SMALL_VALIDATION_DATASET,
        depot_index=DEPOT_INDEX,
        include_brute_force=True,
    )

    print("Running full Abu Dhabi dataset...")
    full_results_df = run_dataset(
        "Full Abu Dhabi mall dataset",
        FULL_DATASET,
        depot_index=DEPOT_INDEX,
        include_brute_force=False,
    )

    all_results_df = pd.concat([small_results_df, full_results_df], ignore_index=True)
    all_results_df.to_csv(OUTPUT_DIR / "algorithm_results.csv", index=False)

    summary_columns = [
        "Dataset",
        "Objective",
        "Algorithm",
        "Objective Value",
        "Distance km",
        "Cost GBP",
        "Runtime s",
        "Number of Stops",
        "Possible Brute Force Routes",
    ]
    print(all_results_df[summary_columns])

    best_distance = recommend_route(all_results_df, "Minimise Distance")
    best_cost = recommend_route(all_results_df, "Minimise Cost")
    print_recommendation(best_distance, "Minimise Distance")
    print_recommendation(best_cost, "Minimise Cost")


if __name__ == "__main__":
    main()
