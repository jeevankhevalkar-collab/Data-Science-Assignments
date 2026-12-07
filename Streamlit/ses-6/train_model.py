import pandas as pd  # noqa: I001
import joblib
from pathlib import Path
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error, r2_score

BASE_DIR = Path(__file__).resolve().parent
FEATURES = ["age", "km_driven", "engine_cc", "owner"]
TARGET = "price"

ALIASES = {
    "age": ["age", "years_old", "bike_age", "vehicle_age", "year_old"],
    "km_driven": ["km_driven", "kms_driven", "kilometers_driven", "kilometres_driven", "km", "kms"],
    "engine_cc": ["engine_cc", "engine", "cc", "engine_capacity", "engine_displacement"],
    "owner": ["owner", "owners", "number_of_owners", "no_of_owners", "owner_count"],
    "price": ["price", "selling_price", "sellingprice", "resale_price", "bike_price", "selling price"]
}

def normalize_columns(df):
    df = df.copy()
    df.columns = [str(c).strip().lower().replace(" ", "_") for c in df.columns]
    rename = {}
    for standard, options in ALIASES.items():
        for option in options:
            option = option.replace(" ", "_")
            if option in df.columns:
                rename[option] = standard
                break
    return df.rename(columns=rename)

def main():
    csv_files = [p for p in BASE_DIR.glob("*.csv") if p.name.lower() != "sample.csv"]
    if not csv_files:
        raise FileNotFoundError(
            "Project folder me training CSV nahi mili. Apni dataset CSV ko "
            "two_wheeler_price_app folder me rakhein."
        )

    data_path = next((p for p in csv_files if "two" in p.name.lower()), csv_files[0])
    print(f"Dataset: {data_path.name}")

    df = normalize_columns(pd.read_csv(data_path))
    missing = [c for c in FEATURES + [TARGET] if c not in df.columns]
    if missing:
        raise ValueError(
            f"Dataset me required columns nahi mile: {missing}. "
            f"Available columns: {list(df.columns)}"
        )

    df = df[FEATURES + [TARGET]].copy()
    for col in FEATURES + [TARGET]:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    df = df.dropna(subset=[TARGET])

    if len(df) < 5:
        raise ValueError("Training ke liye kam se kam 5 valid rows chahiye.")

    medians = df[FEATURES].median()
    X = df[FEATURES].fillna(medians)
    y = df[TARGET]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    model = RandomForestRegressor(
        n_estimators=200,
        random_state=42,
        n_jobs=-1
    )
    model.fit(X_train, y_train)
    predictions = model.predict(X_test)

    print(f"MAE: {mean_absolute_error(y_test, predictions):.2f}")
    if len(y_test) > 1:
        print(f"R2 Score: {r2_score(y_test, predictions):.3f}")

    joblib.dump(model, BASE_DIR / "two_wheeler_model.pkl")
    joblib.dump(FEATURES, BASE_DIR / "model_features.pkl")
    joblib.dump(medians.to_dict(), BASE_DIR / "feature_medians.pkl")
    print("Model and feature files saved successfully.")

if __name__ == "__main__":
    main()
