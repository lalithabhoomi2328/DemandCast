# DemandCast
Multi-Horizon Demand Forecasting & Inventory Intelligence Platform.

## Features
- Generates a reproducible sample retail dataset
- Trains a forecasting baseline using lag features and Random Forest
- Produces 1-, 7-, and 30-day demand forecasts
- Estimates reorder quantity using forecast demand and current stock
- Streamlit dashboard for exploring forecasts

## Quick start
```bash
pip install -r requirements.txt
python src/generate_data.py
python train.py
streamlit run app.py
```

The included data is synthetic demonstration data, not real company/customer data. Forecast accuracy must be evaluated on a relevant real dataset before operational use.

## Project structure
- `app.py` - Streamlit dashboard
- `train.py` - model training and forecast generation
- `src/generate_data.py` - sample dataset generator
- `data/` - generated CSV dataset
- `models/` - trained model output
- `outputs/` - forecast CSV output
