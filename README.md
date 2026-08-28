# Starbucks Toy Dataset

Local working repository for the Starbucks route optimisation project originally built in Google Colab.

## What Is In This Project

- `notebooks/Starbucks Toy dataset.ipynb` keeps the original Colab notebook.
- `src/scotland_route_optimization.py` contains the first Scotland route optimisation code.
- `src/abu_dhabi_route_optimization.py` contains the Abu Dhabi mall dataset work from the notebook marker `integrating ai and using abu dhabi data` onward.
- `reports/project_understanding.md` summarises what has been done so far.

## Project Summary

The project compares route optimisation approaches for Starbucks store visits. It begins with a Scotland toy dataset, then extends the same idea to an Abu Dhabi mall dataset.

The main techniques used are:

- Haversine distance calculations between latitude/longitude points.
- Route cost estimation using distance, average speed, driver cost, and stop cost.
- Brute force search for small validation problems.
- Genetic algorithm search for larger route options.
- Ant colony optimisation.
- Tree/forest style local search.
- Runtime and result comparison using Pandas and Matplotlib.
- Abu Dhabi map visualisation using Folium.
- A route advisor that scores algorithm results and recommends a route.

## Setup

Install the Python packages used by the notebook:

```powershell
pip install pandas matplotlib folium ipython
```

## Notes

The extracted Python scripts preserve the notebook order. They are useful for editing and version control, but the notebook remains the safest file to run exactly as originally written.

Git was not available on this machine when the project folder was created, so this is prepared as a local project folder. Once Git is installed, run this inside the folder:

```powershell
git init
git add .
git commit -m "Initial local version of Starbucks toy dataset project"
```
