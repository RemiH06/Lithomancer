![Made with Python](https://raw.githubusercontent.com/RemiH06/ReadMyWidgets/main/badges/made-with-python.svg)
![Build with Love](http://ForTheBadge.com/images/badges/built-with-love.svg)

```ascii
██╗     ██╗████████╗██╗  ██╗ ██████╗ ███╗   ███╗ █████╗ ███╗   ██╗ ██████╗███████╗██████╗ 
██║     ██║╚══██╔══╝██║  ██║██╔═══██╗████╗ ████║██╔══██╗████╗  ██║██╔════╝██╔════╝██╔══██╗
██║     ██║   ██║   ███████║██║   ██║██╔████╔██║███████║██╔██╗ ██║██║     █████╗  ██████╔╝
██║     ██║   ██║   ██╔══██║██║   ██║██║╚██╔╝██║██╔══██║██║╚██╗██║██║     ██╔══╝  ██╔══██╗
███████╗██║   ██║   ██║  ██║╚██████╔╝██║ ╚═╝ ██║██║  ██║██║ ╚████║╚██████╗███████╗██║  ██║
╚══════╝╚═╝   ╚═╝   ╚═╝  ╚═╝ ╚═════╝ ╚═╝     ╚═╝╚═╝  ╚═╝╚═╝  ╚═══╝ ╚═════╝╚══════╝╚═╝  ╚═╝
       by RemLam (@RemiH06)          version 1.2
```

### General Description
My approach for earthquake prediction using ML models (Random Forest, SVM, CNN 1D) trained on Mexico's historical seismic data from the SSN/UNAM catalog. Includes geospatial clustering, feature engineering, and forward projections.

```diff
- This is not concluded and due to stochasticity most likely be inaccurate.
- Predicting earthquakes is one of the hardest problems in geophysics. This is a demo pipeline, not an early-warning system.
```

## Installation

1. Clone the repo and navigate to the project folder
2. Install requirements:
   ```bash
   pip install -r requirements.txt
   ```
3. Place `groudon.xlsx` (SSN/UNAM seismic catalog) in the root directory
4. Run the notebook:
   ```bash
   jupyter notebook earthquake_pipeline.ipynb
   ```
   > To convert the `.py` to `.ipynb`: `pip install jupytext && jupytext --to notebook earthquake_pipeline.py`

## Features

- **Interactive maps** — historical seismic events visualized with Plotly + Mapbox (magnitude, depth, clustering)
- **KMeans zoning** — groups earthquake locations into seismic zones automatically
- **Feature engineering** — temporal lags, rolling averages, and trigonometric month encoding per zone
- **Multiple models** — Random Forest, SVM, and optional CNN 1D for time-series prediction
- **Model persistence** — models are saved to `models/` on first run and reloaded automatically on subsequent runs
- **Future projections** — 90-day forward predictions per seismic zone, plotted on a map
- **Evaluation dashboard** — MAE, RMSE, R², scatter plots and geospatial error maps

## Project Structure

```
lithomancer/
├── earthquake_pipeline.ipynb   # Main notebook (convert to .ipynb)
├── funky.py                 # Utility functions (cleaning, models, metrics)
├── groudon.xlsx             # Seismic dataset (SSN/UNAM)
├── models/                  # Saved models (auto-generated on first run)
│   ├── rf_model.joblib
│   ├── svm_model.joblib
│   └── cnn_model.keras
└── requirements.txt
```

## Data Source

Catalog from Mexico's [Servicio Sismológico Nacional (SSN)](http://www.ssn.unam.mx/) — UNAM.