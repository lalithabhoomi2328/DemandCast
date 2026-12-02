import os
import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error
from src.generate_data import generate

DATA="data/demand_data.csv"
os.makedirs("models", exist_ok=True)
os.makedirs("outputs", exist_ok=True)
if not os.path.exists(DATA):
    generate(DATA)
df=pd.read_csv(DATA, parse_dates=["date"])
df=df.sort_values(["product_id","date"])
for lag in [1,7,14,28]:
    df[f"lag_{lag}"]=df.groupby("product_id")["demand"].shift(lag)
df["dayofweek"]=df.date.dt.dayofweek
df["month"]=df.date.dt.month
df=df.dropna().copy()
features=["price","promotion","stock","dayofweek","month","lag_1","lag_7","lag_14","lag_28"]
train=df.groupby("product_id", group_keys=False).apply(lambda x:x.iloc[:-30], include_groups=False)
# Use chronological global split for a transparent baseline.
cut=int(len(df)*0.8)
train=df.iloc[:cut]
test=df.iloc[cut:]
model=RandomForestRegressor(n_estimators=120, random_state=42, min_samples_leaf=2, n_jobs=-1)
model.fit(train[features], train["demand"])
pred=np.maximum(0, model.predict(test[features]))
mae=mean_absolute_error(test["demand"], pred)
rmse=float(np.sqrt(mean_squared_error(test["demand"], pred)))
joblib.dump({"model":model,"features":features}, "models/demandcast_model.joblib")
result=test[["date","product_id","demand"]].copy()
result["predicted_demand"]=pred
result.to_csv("outputs/holdout_predictions.csv", index=False)
print(f"Baseline holdout MAE: {mae:.2f}")
print(f"Baseline holdout RMSE: {rmse:.2f}")
print("Saved models/demandcast_model.joblib and outputs/holdout_predictions.csv")
