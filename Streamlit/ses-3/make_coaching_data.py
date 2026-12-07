import numpy as np
import pandas as pd

# Reproducible random data
np.random.seed(42)

n = 150

df = pd.DataFrame({
    "student_id": [f"S{i:03d}" for i in range(1, n + 1)],
    "batch": np.random.choice(
        ["Morning", "Evening", "Weekend"],
        size=n
    ),
    "subject": np.random.choice(
        ["Maths", "Science", "English"],
        size=n
    ),
    "marks": np.random.normal(62, 15, size=n).clip(0, 100).astype(int),
    "attendance_pct": np.random.randint(50, 101, size=n),
    "fees_paid": np.random.choice(
        ["Yes", "No"],
        size=n,
        p=[0.8, 0.2]
    )
})

df.to_csv("coaching_marks.csv", index=False)
print("coaching_marks.csv created successfully!")
print(df.head())
print(f"Rows: {df.shape[0]}, Columns: {df.shape[1]}")
