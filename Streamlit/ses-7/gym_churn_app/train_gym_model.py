from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix, f1_score, precision_score, recall_score
from sklearn.model_selection import train_test_split

folder = Path(__file__).parent
np.random.seed(42)
n = 600

df = pd.DataFrame({
    "age": np.random.randint(18, 61, n),
    "visits_per_week": np.random.randint(0, 8, n),
    "months_active": np.random.randint(1, 37, n),
    "monthly_fee_inr": np.random.choice([800, 1200, 1800], n),
})

# churn chance goes down when a member visits more and stays longer
z = 2.5 - 0.9 * df["visits_per_week"] - 0.04 * df["months_active"]
chance = 1 / (1 + np.exp(-z))
df["churned"] = (np.random.rand(n) < chance).astype(int)

df.to_csv(folder / "gym_members.csv", index=False)

features = ["age", "visits_per_week", "months_active", "monthly_fee_inr"]
X = df[features]
y = df["churned"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, stratify=y, random_state=42
)

model = LogisticRegression(max_iter=1000)
model.fit(X_train, y_train)

pred = model.predict(X_test)
print("Churn precision:", round(precision_score(y_test, pred), 3))
print("Churn recall:", round(recall_score(y_test, pred), 3))
print("Churn F1:", round(f1_score(y_test, pred), 3))
print("Confusion matrix:")
print(confusion_matrix(y_test, pred))

joblib.dump(model, folder / "gym_churn_model.joblib")
print("Saved gym_members.csv and gym_churn_model.joblib")
