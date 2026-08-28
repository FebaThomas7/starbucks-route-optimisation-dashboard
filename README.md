# Starbucks Route Optimisation Dashboard

This project is a Streamlit dashboard for comparing delivery route optimisation algorithms on Starbucks store datasets. It evaluates different routing methods using distance, estimated delivery cost, runtime, convergence behaviour, and stability across trials.

## Features

- Interactive dashboard for UAE emirate delivery scenarios and a Stirling toy benchmark.
- Regional hub routing model for Abu Dhabi and Dubai warehouse dispatch.
- Algorithm comparison across:
  - Genetic Algorithm
  - Ant Colony Optimisation
  - Forest-inspired Algorithm
  - Brute Force for small validation scenarios
  - Nearest Neighbour and Original Order baselines
- Folium route maps with numbered delivery stops.
- Performance charts for route distance, cost, runtime, convergence, and stability.
- Export options for route tables, algorithm summaries, parameter evidence, and findings.

## Project Structure

```text
.
├── dashboard.py
├── main.py
├── requirements.txt
├── README.md
└── src/
    └── starbucks_routes/
        ├── advisor.py
        ├── algorithms.py
        ├── dashboard_utils.py
        ├── data.py
        ├── experiment.py
        ├── metrics.py
        ├── models.py
        └── plots.py
```

## Setup

Install the required Python packages:

```powershell
pip install -r requirements.txt
```

## Run the Dashboard

Start the Streamlit app from the project folder:

```powershell
streamlit run dashboard.py
```

Then open the local URL shown in the terminal, usually:

```text
http://localhost:8501
```

## Method Summary

The dashboard calculates route distance with the Haversine formula using store latitude and longitude coordinates. Delivery cost is estimated from distance, average travel speed, driver cost, vehicle cost, and fixed stop cost. Each selected algorithm is run under the same dataset, hub, objective function, and parameter settings so that the comparison is consistent.

Brute Force is used only for small scenarios because the number of possible routes grows factorially. For larger store sets, the dashboard focuses on scalable heuristic and bio-inspired optimisation methods.

## Notes

This is an academic prototype for route optimisation analysis. It uses coordinate-based routing and estimated delivery costs. Live traffic, delivery time windows, driver capacity, and road restrictions are outside the current scope and can be added in future work.
