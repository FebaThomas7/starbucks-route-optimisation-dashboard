import math

import matplotlib.pyplot as plt
import pandas as pd


def plot_comparison(results_df, dataset_name, objective_name, value_column, title, ylabel):
    """Draw a bar chart for one dataset/objective comparison."""
    graph_df = results_df[
        (results_df["Dataset"] == dataset_name)
        & (results_df["Objective"] == objective_name)
    ].copy()
    graph_df = graph_df.sort_values(value_column)

    plt.figure(figsize=(11, 5))
    bars = plt.bar(graph_df["Algorithm"], graph_df[value_column])
    plt.title(title)
    plt.xlabel("Algorithm")
    plt.ylabel(ylabel)
    plt.xticks(rotation=20)
    plt.grid(axis="y", linestyle="--", alpha=0.5)

    for bar in bars:
        height = bar.get_height()
        plt.text(
            bar.get_x() + bar.get_width() / 2,
            height,
            round(height, 2),
            ha="center",
            va="bottom",
            fontsize=9,
        )

    plt.tight_layout()
    plt.show()


def plot_history(results_df, dataset_name, objective_name):
    """Draw convergence lines for algorithms in one dataset/objective pair."""
    graph_df = results_df[
        (results_df["Dataset"] == dataset_name)
        & (results_df["Objective"] == objective_name)
    ]

    plt.figure(figsize=(11, 5))
    for _, row in graph_df.iterrows():
        if len(row["History"]) > 0:
            plt.plot(row["History"], label=row["Algorithm"])

    plt.title(dataset_name + " - " + objective_name)
    plt.xlabel("Iteration / Generation")
    plt.ylabel("Best objective value")
    plt.legend()
    plt.grid(True, linestyle="--", alpha=0.5)
    plt.tight_layout()
    plt.show()


def build_route_growth_table(max_stops=25):
    """Show how brute-force route combinations grow as stops increase."""
    rows = []
    for number_of_stores in range(4, max_stops + 1):
        rows.append({
            "Number of Stops": number_of_stores,
            "Possible Brute Force Routes": math.factorial(number_of_stores - 1),
        })
    return pd.DataFrame(rows)
