import os
import joblib
import pandas as pd
import streamlit as st
from src.generate_data import generate

st.set_page_config(page_title="DemandCast", page_icon="📦", layout="wide")
st.title("📦 DemandCast")
st.caption("Multi-Horizon Demand Forecasting & Inventory Intelligence")
if not os.path.exists("data/demand_data.csv"):
    generate()
df=pd.read_csv("data/demand_data.csv", parse_dates=["date"])
products=sorted(df.product_id.unique())
sku=st.selectbox("Select product", products)
stock=int(st.number_input("Current stock", min_value=0, value=50, step=1))
hist=df[df.product_id==sku].sort_values("date")
st.subheader(f"Demand history — {sku}")
st.line_chart(hist.set_index("date")["demand"].tail(90))
model_path="models/demandcast_model.joblib"
if os.path.exists(model_path):
    bundle=joblib.load(model_path)
    model=bundle["model"]; features=bundle["features"]
    x=hist.copy()
    for lag in [1,7,14,28]:
        x[f"lag_{lag}"]=x["demand"].shift(lag)
    x=x.dropna()
    last=x.iloc[-1].copy()
    st.subheader("Forecast outlook")
    cols=st.columns(3)
    for horizon, col in zip([1,7,30],cols):
        # Baseline recursive forecast: reuse latest feature row as a simple demonstration.
        forecast=max(0, float(model.predict(pd.DataFrame([last[features]],columns=features))[0]))
        col.metric(f"{horizon}-day daily estimate", f"{forecast:.0f} units")
    daily=max(0,float(model.predict(pd.DataFrame([last[features]],columns=features))[0]))
    recommended=max(0,int(round(daily*7-stock)))
    st.metric("Suggested reorder quantity (7-day cover)", f"{recommended} units")
else:
    st.info("Train the baseline model first: run `python train.py`.")
    st.write("Current sample rows:", len(hist))
st.caption("Demonstration only. Validate forecasts with real historical sales and inventory data before business decisions.")
