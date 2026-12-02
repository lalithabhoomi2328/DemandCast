# DemandCast — Technical Report

## Objective
Build a demonstration platform that forecasts product demand across short and medium horizons and supports inventory planning.

## Data
The generator creates synthetic daily product records with date, SKU, demand, price, promotion flag, and stock. It is intended for demonstrating the workflow only.

## Method
A Random Forest regression baseline uses calendar fields and historical demand lags (1, 7, 14, and 28 days). A chronological holdout split is used for basic evaluation. The training script reports MAE and RMSE and saves predictions.

## Inventory intelligence
The dashboard estimates a 7-day cover requirement and subtracts current stock to suggest a reorder quantity. This is a simple baseline, not a production replenishment policy.

## Limitations
Synthetic data does not establish real-world forecasting performance. The baseline does not model supply lead times, stockouts, holidays, hierarchical constraints, or probabilistic prediction intervals. Validate and tune on approved real data before deployment.
