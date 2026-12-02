import os
import numpy as np
import pandas as pd

def generate(path="data/demand_data.csv", days=730, products=5, seed=42):
    rng = np.random.default_rng(seed)
    dates = pd.date_range(end=pd.Timestamp.today().normalize(), periods=days, freq="D")
    rows = []
    for p in range(1, products + 1):
        base = rng.integers(15, 65)
        trend = rng.uniform(-0.01, 0.02)
        for i, date in enumerate(dates):
            weekly = 1 + 0.20 * np.sin(2*np.pi*date.dayofweek/7)
            annual = 1 + 0.15 * np.sin(2*np.pi*i/365)
            promo = int(rng.random() < 0.08)
            price = round(float(rng.uniform(8, 40)), 2)
            demand = max(0, int(base * weekly * annual * (1 + trend*i) * (1 + 0.35*promo) + rng.normal(0, 5)))
            stock = int(rng.integers(10, 180))
            rows.append([date, f"SKU-{p:03d}", demand, price, promo, stock])
    df = pd.DataFrame(rows, columns=["date","product_id","demand","price","promotion","stock"])
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    df.to_csv(path, index=False)
    return df

if __name__ == "__main__":
    df = generate()
    print(f"Created {len(df)} rows in data/demand_data.csv")
