import numpy as np
import pandas as pd

np.random.seed(42)

months = pd.date_range(start="2024-01-01", periods=24, freq="MS")
block_bases = {"A": 1800, "B": 2050, "C": 2300, "D": 2600}

rows = []
for month in months:
    for block, base_units in block_bases.items():
        seasonal_increase = 300 if month.month in (4, 5, 6) else 0
        noise = np.random.normal(0, 80)
        units = max(0, round(base_units + seasonal_increase + noise, 2))
        rows.append({
            "month": month,
            "block": block,
            "units_kwh": units,
            "bill_inr": round(units * 7.5, 2),
        })

df = pd.DataFrame(rows)
df.to_csv("society_power.csv", index=False)
print("Created society_power.csv with", len(df), "rows.")
