
import os  # noqa: I001
import numpy as np
import pandas as pd
import tensorflow as tf  # noqa: F401

from tensorflow import keras # type: ignore
from tensorflow.keras import layers # type: ignore

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, mean_absolute_error


# ==================================================
# TASK 1: LOAD OR GENERATE NBFC LOAN DATA
# ==================================================

np.random.seed(42)
keras.utils.set_random_seed(42)

if os.path.exists("nbfc_loans.csv"):

    df = pd.read_csv("nbfc_loans.csv")
    print("Existing nbfc_loans.csv loaded.")

else:

    print("CSV not found. Generating 1500 loan applications.")

    n = 1500

    df = pd.DataFrame({
        "age": np.random.randint(21, 61, n),
        "monthly_income_inr": np.random.randint(15000, 150001, n),
        "loan_amount_inr": np.random.randint(50000, 1500001, n),
        "tenure_months": np.random.randint(12, 61, n),
        "credit_score": np.random.randint(300, 901, n),
        "existing_emis": np.random.randint(0, 6, n)
    })

    risk_score = (
        -1.0
        + 0.000002 * (df["loan_amount_inr"] - 500000)
        - 0.000015 * (df["monthly_income_inr"] - 75000)
        - 0.006 * (df["credit_score"] - 600)
        + 0.35 * df["existing_emis"]
        - 0.012 * (df["age"] - 40)
        + 0.008 * (df["tenure_months"] - 36)
        + np.random.normal(0, 0.8, n)
    )

    probability = 1 / (1 + np.exp(-risk_score))
    threshold = np.quantile(probability, 0.78)

    df["defaulted"] = (
        probability >= threshold
    ).astype(int)

    df.to_csv("nbfc_loans.csv", index=False)


# Create approved_limit_inr if not already present
if "approved_limit_inr" not in df.columns:

    noise = np.random.normal(
        0,
        20000,
        len(df)
    )

    df["approved_limit_inr"] = (
        0.35
        * df["monthly_income_inr"]
        * df["tenure_months"]
        * (df["credit_score"] / 900)
        + noise
    )

    df["approved_limit_inr"] = (
        df["approved_limit_inr"].clip(lower=0)
    )

    df.to_csv("nbfc_loans.csv", index=False)


print("\nDataset Shape:", df.shape)
print("Default Rate:", df["defaulted"].mean())


# ==================================================
# TRAIN / VALIDATION / TEST SPLIT
# ==================================================

applicant_cols = [
    "age",
    "monthly_income_inr",
    "credit_score",
    "existing_emis"
]

loan_cols = [
    "loan_amount_inr",
    "tenure_months"
]

X_applicant = df[applicant_cols]
X_loan = df[loan_cols]

y_default = df["defaulted"].astype("float32")
y_limit = df["approved_limit_inr"].astype("float32")

# First split: 70% train, 30% temporary
(
    app_train,
    app_temp,
    loan_train,
    loan_temp,
    default_train,
    default_temp,
    limit_train,
    limit_temp
) = train_test_split(
    X_applicant,
    X_loan,
    y_default,
    y_limit,
    test_size=0.30,
    stratify=y_default,
    random_state=42
)

# Second split: 15% validation, 15% test
(
    app_val,
    app_test,
    loan_val,
    loan_test,
    default_val,
    default_test,
    limit_val,
    limit_test
) = train_test_split(
    app_temp,
    loan_temp,
    default_temp,
    limit_temp,
    test_size=0.50,
    stratify=default_temp,
    random_state=42
)


# ==================================================
# STANDARDIZATION: TRAINING DATA ONLY
# ==================================================

app_scaler = StandardScaler()
loan_scaler = StandardScaler()
limit_scaler = StandardScaler()

app_train = app_scaler.fit_transform(app_train)
app_val = app_scaler.transform(app_val)
app_test = app_scaler.transform(app_test)

loan_train = loan_scaler.fit_transform(loan_train)
loan_val = loan_scaler.transform(loan_val)
loan_test = loan_scaler.transform(loan_test)

limit_train = limit_scaler.fit_transform(
    limit_train.to_numpy().reshape(-1, 1)
)

limit_val = limit_scaler.transform(
    limit_val.to_numpy().reshape(-1, 1)
)

limit_test = limit_scaler.transform(
    limit_test.to_numpy().reshape(-1, 1)
)

default_train = default_train.to_numpy()
default_val = default_val.to_numpy()
default_test = default_test.to_numpy()

print("\nTrain Size:", len(app_train))
print("Validation Size:", len(app_val))
print("Test Size:", len(app_test))


# Model input dictionaries
train_inputs = {
    "applicant_input": app_train,
    "loan_input": loan_train
}

val_inputs = {
    "applicant_input": app_val,
    "loan_input": loan_val
}

test_inputs = {
    "applicant_input": app_test,
    "loan_input": loan_test
}

train_targets = {
    "defaulted_out": default_train,
    "limit_out": limit_train
}

val_targets = {
    "defaulted_out": default_val,
    "limit_out": limit_val
}


# ==================================================
# MODEL BUILDING FUNCTION
# ==================================================

def build_model(skip=False, two_outputs=True):

    # Applicant input branch
    applicant_input = keras.Input(
        shape=(4,),
        name="applicant_input"
    )

    applicant_branch = layers.Dense(
        8,
        activation="relu"
    )(applicant_input)

    # Loan input branch
    loan_input = keras.Input(
        shape=(2,),
        name="loan_input"
    )

    loan_branch = layers.Dense(
        8,
        activation="relu"
    )(loan_input)

    # Join both branches
    merged = layers.Concatenate()([
        applicant_branch,
        loan_branch
    ])

    # Plain or skip-connection trunk
    first_dense = layers.Dense(
        16,
        activation="relu"
    )(merged)

    if skip:

        second_dense = layers.Dense(
            16,
            activation="relu"
        )(first_dense)

        trunk = layers.Add()([
            first_dense,
            second_dense
        ])

    else:

        trunk = first_dense

    # Default prediction head
    default_output = layers.Dense(
        1,
        activation="sigmoid",
        name="defaulted_out"
    )(trunk)

    if two_outputs:

        # Approved limit prediction head
        limit_output = layers.Dense(
            1,
            activation="linear",
            name="limit_out"
        )(trunk)

        model = keras.Model(
            inputs=[applicant_input, loan_input],
            outputs=[default_output, limit_output]
        )

        model.compile(
            optimizer="adam",
            loss={
                "defaulted_out": "binary_crossentropy",
                "limit_out": "mse"
            },
            loss_weights={
                "defaulted_out": 1.0,
                "limit_out": 0.5
            },
            metrics={
                "defaulted_out": ["accuracy"],
                "limit_out": ["mae"]
            }
        )

    else:

        model = keras.Model(
            inputs=[applicant_input, loan_input],
            outputs=default_output
        )

        model.compile(
            optimizer="adam",
            loss="binary_crossentropy",
            metrics=["accuracy"]
        )

    return model


# ==================================================
# TASK 1: SINGLE OUTPUT FUNCTIONAL MODEL
# ==================================================

keras.utils.set_random_seed(42)

single_model = build_model(
    skip=False,
    two_outputs=False
)

print("\nSingle Output Functional Model:")
single_model.summary()

single_history = single_model.fit(
    {
        "applicant_input": app_train,
        "loan_input": loan_train
    },
    default_train,
    validation_data=(
        {
            "applicant_input": app_val,
            "loan_input": loan_val
        },
        default_val
    ),
    epochs=30,
    batch_size=32,
    verbose=1
)

print(
    "\nSingle Model Best Validation Loss:",
    min(single_history.history["val_loss"])
)


# ==================================================
# TASK 2: TWO OUTPUT MODEL
# ==================================================

keras.utils.set_random_seed(42)

plain_model = build_model(
    skip=False,
    two_outputs=True
)

print("\nTwo Output Functional Model:")
plain_model.summary()

plain_history = plain_model.fit(
    train_inputs,
    train_targets,
    validation_data=(val_inputs, val_targets),
    epochs=40,
    batch_size=32,
    verbose=1
)

print("\nTwo Output Model Validation Metrics:")

plain_val_results = plain_model.evaluate(
    val_inputs,
    val_targets,
    return_dict=True,
    verbose=0
)

for metric, value in plain_val_results.items():
    print(metric, ":", value)


# ==================================================
# TASK 3: PLAIN VS SKIP CONNECTION
# ==================================================

designs = ["Plain", "Skip"]
seed_values = [0, 1, 2]

comparison_results = []

for design in designs:

    total_val_losses = []

    for seed in seed_values:

        print("\nDesign:", design, "| Seed:", seed)

        keras.utils.set_random_seed(seed)

        if design == "Plain":
            model = build_model(
                skip=False,
                two_outputs=True
            )

        else:
            model = build_model(
                skip=True,
                two_outputs=True
            )

        history = model.fit(
            train_inputs,
            train_targets,
            validation_data=(val_inputs, val_targets),
            epochs=40,
            batch_size=32,
            verbose=0
        )

        best_val_loss = min(
            history.history["val_loss"]
        )

        total_val_losses.append(best_val_loss)

        print("Best Total Validation Loss:", best_val_loss)

    mean_val_loss = np.mean(total_val_losses)

    comparison_results.append({
        "design": design,
        "mean_total_val_loss": mean_val_loss
    })


comparison_df = pd.DataFrame(comparison_results)

comparison_df.to_csv(
    "skip_vs_plain.csv",
    index=False
)

print("\nSkip vs Plain Results:")
print(comparison_df)


# ==================================================
# TASK 4: SELECT THE BETTER DESIGN
# ==================================================

best_design = comparison_df.loc[
    comparison_df["mean_total_val_loss"].idxmin(),
    "design"
]

print("\nBest Design:", best_design)


# Retrain selected design
keras.utils.set_random_seed(42)

if best_design == "Plain":

    final_model = build_model(
        skip=False,
        two_outputs=True
    )

else:

    final_model = build_model(
        skip=True,
        two_outputs=True
    )


final_history = final_model.fit(
    train_inputs,
    train_targets,
    validation_data=(val_inputs, val_targets),
    epochs=40,
    batch_size=32,
    verbose=1
)


# ==================================================
# TEST EVALUATION
# ==================================================

pred_default, pred_limit_scaled = final_model.predict(
    test_inputs,
    verbose=0
)

# Default probability and predicted labels
default_probability = pred_default.ravel()

pred_default_label = (
    default_probability >= 0.5
).astype(int)

# Convert approved limit predictions to rupees
pred_limit = limit_scaler.inverse_transform(
    pred_limit_scaled
).ravel()

# Actual approved limit in rupees
actual_limit = limit_scaler.inverse_transform(
    limit_test
).ravel()

# Test accuracy
test_accuracy = accuracy_score(
    default_test,
    pred_default_label
)

# Mean absolute error in rupees
limit_mae = mean_absolute_error(
    actual_limit,
    pred_limit
)

print("\nFinal Test Results")
print("Selected Design:", best_design)
print("Test Accuracy:", test_accuracy)
print("Approved Limit MAE (INR):", limit_mae)


# ==================================================
# SAVE TEST PREDICTIONS
# ==================================================

prediction_df = pd.DataFrame({
    "default_probability": default_probability,
    "actual_defaulted": default_test,
    "predicted_limit_inr": pred_limit,
    "actual_limit_inr": actual_limit
})

prediction_df.to_csv(
    "nbfc_multi_predictions.csv",
    index=False
)

print("\nTest predictions saved!")
print("All tasks completed successfully!")
