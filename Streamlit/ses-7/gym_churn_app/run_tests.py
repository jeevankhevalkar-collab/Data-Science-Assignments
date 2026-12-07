from pathlib import Path

import joblib
import pandas as pd

folder = Path(__file__).parent
model = joblib.load(folder / "gym_churn_model.joblib")


def churn_probability(age, visits, months, fee):
    X = pd.DataFrame(
        [[age, visits, months, fee]],
        columns=["age", "visits_per_week", "months_active", "monthly_fee_inr"],
    )
    return model.predict_proba(X)[0][1]


p1 = churn_probability(30, 0, 1, 1200)
p2 = churn_probability(30, 6, 24, 1200)
print("0 visits, 1 month ->", round(p1, 3))
print("6 visits, 24 months ->", round(p2, 3))

assert p1 > 0.60, "churn risk should be above 0.60 for 0 visits and 1 month"
assert p2 < 0.20, "churn risk should be below 0.20 for 6 visits and 24 months"
print("All tests passed")
