
import numpy as np  # noqa: I001
import pandas as pd
import matplotlib.pyplot as plt
import tensorflow as tf  # noqa: F401

from tensorflow import keras # type: ignore
from tensorflow.keras import layers # type: ignore

from sklearn.datasets import load_diabetes
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_squared_error, r2_score


# ==================================================
# TASK 1: NUMPY OPTIMIZER UPDATE RULES
# ==================================================

def function(x, y):
    return 0.5 * (x**2 + 20 * y**2)


def gradient(x, y):
    return np.array([x, 20 * y], dtype=float)


def run_optimizer(name, steps=100, lr=0.05):

    params = np.array([-4.0, 2.0])

    velocity = np.zeros(2)
    squared_grad = np.zeros(2)

    beta1 = 0.9
    beta2 = 0.999
    rho = 0.9
    epsilon = 1e-8

    m = np.zeros(2)
    v = np.zeros(2)

    path = [params.copy()]

    for t in range(1, steps + 1):

        grad = gradient(params[0], params[1])

        if name == "SGD":

            params -= lr * grad

        elif name == "Momentum":

            velocity = beta1 * velocity + grad
            params -= lr * velocity

        elif name == "RMSProp":

            squared_grad = (
                rho * squared_grad
                + (1 - rho) * grad**2
            )

            params -= lr * grad / (
                np.sqrt(squared_grad) + epsilon
            )

        elif name == "Adam":

            m = beta1 * m + (1 - beta1) * grad
            v = beta2 * v + (1 - beta2) * grad**2

            m_hat = m / (1 - beta1**t)
            v_hat = v / (1 - beta2**t)

            params -= lr * m_hat / (
                np.sqrt(v_hat) + epsilon
            )

        path.append(params.copy())

    return np.array(path)


optimizers = ["SGD", "Momentum", "RMSProp", "Adam"]

paths = {}
final_losses = []

for name in optimizers:

    path = run_optimizer(name)
    paths[name] = path

    loss = function(path[-1, 0], path[-1, 1])

    final_losses.append({
        "optimizer": name,
        "final_loss": loss,
        "final_x": path[-1, 0],
        "final_y": path[-1, 1]
    })

    print(name, "Final Loss:", loss)


# Contour plot
x_range = np.linspace(-5, 5, 200)
y_range = np.linspace(-3, 3, 200)

X_grid, Y_grid = np.meshgrid(x_range, y_range)
Z = function(X_grid, Y_grid)

plt.figure(figsize=(10, 7))

plt.contour(
    X_grid,
    Y_grid,
    Z,
    levels=30
)

for name, path in paths.items():
    plt.plot(
        path[:, 0],
        path[:, 1],
        marker=".",
        markersize=3,
        label=name
    )

plt.scatter(-4, 2, marker="x", s=100, label="Start")
plt.scatter(0, 0, marker="*", s=150, label="Minimum")

plt.title("Optimizer Paths")
plt.xlabel("x")
plt.ylabel("y")
plt.legend()
plt.grid()

plt.savefig("optimizer_paths.png")
plt.show()

pd.DataFrame(final_losses).to_csv(
    "optimizer_paths.csv",
    index=False
)


# ==================================================
# TASK 2: LOAD DIABETES DATASET
# ==================================================

data = load_diabetes()

X = data.data
y = data.target.reshape(-1, 1)

# 70 / 15 / 15 split
X_train, X_temp, y_train, y_temp = train_test_split(
    X, y,
    test_size=0.30,
    random_state=42
)

X_val, X_test, y_val, y_test = train_test_split(
    X_temp, y_temp,
    test_size=0.50,
    random_state=42
)

# Standardize using training data only
x_scaler = StandardScaler()
y_scaler = StandardScaler()

X_train = x_scaler.fit_transform(X_train)
X_val = x_scaler.transform(X_val)
X_test = x_scaler.transform(X_test)

y_train = y_scaler.fit_transform(y_train)
y_val = y_scaler.transform(y_val)
y_test = y_scaler.transform(y_test)


# ==================================================
# MODEL FUNCTION
# ==================================================

def build_regression_model(optimizer):

    model = keras.Sequential([
        layers.Input(shape=(X_train.shape[1],)),
        layers.Dense(32, activation="relu"),
        layers.Dense(16, activation="relu"),
        layers.Dense(1)
    ])

    model.compile(
        optimizer=optimizer,
        loss="mean_squared_error"
    )

    return model


# ==================================================
# TASK 2: OPTIMIZER COMPARISON
# ==================================================

optimizer_results = []

optimizer_names = [
    "SGD",
    "SGD_Momentum",
    "RMSprop",
    "Adam"
]

for optimizer_name in optimizer_names:

    best_losses = []
    best_epochs = []

    for seed in [0, 1, 2]:

        keras.utils.set_random_seed(seed)

        if optimizer_name == "SGD":
            opt = keras.optimizers.SGD(learning_rate=0.01)

        elif optimizer_name == "SGD_Momentum":
            opt = keras.optimizers.SGD(
                learning_rate=0.01,
                momentum=0.9
            )

        elif optimizer_name == "RMSprop":
            opt = keras.optimizers.RMSprop(learning_rate=0.001)

        else:
            opt = keras.optimizers.Adam(learning_rate=0.001)

        model = build_regression_model(opt)

        history = model.fit(
            X_train,
            y_train,
            validation_data=(X_val, y_val),
            epochs=100,
            batch_size=32,
            verbose=0
        )

        best_epoch = np.argmin(history.history["val_loss"]) + 1
        best_loss = min(history.history["val_loss"])

        best_losses.append(best_loss)
        best_epochs.append(best_epoch)

        print(
            optimizer_name,
            "Seed:", seed,
            "Best Loss:", best_loss,
            "Best Epoch:", best_epoch
        )

    optimizer_results.append({
        "optimizer": optimizer_name,
        "mean_best_val_loss": np.mean(best_losses),
        "std_best_val_loss": np.std(best_losses),
        "mean_best_epoch": np.mean(best_epochs)
    })


optimizer_df = pd.DataFrame(optimizer_results)

optimizer_df.to_csv(
    "optimizer_results.csv",
    index=False
)

print("\nOptimizer Results:")
print(optimizer_df)


# ==================================================
# TASK 3: LEARNING RATE SCHEDULES
# ==================================================

schedule_histories = {}
schedule_best_losses = {}

schedule_names = [
    "Constant LR",
    "Exponential Decay",
    "ReduceLROnPlateau"
]

for schedule_name in schedule_names:

    keras.utils.set_random_seed(42)

    if schedule_name == "Constant LR":

        opt = keras.optimizers.Adam(
            learning_rate=0.01
        )

        callbacks = []

    elif schedule_name == "Exponential Decay":

        lr_schedule = keras.optimizers.schedules.ExponentialDecay(
            initial_learning_rate=0.01,
            decay_steps=100,
            decay_rate=0.9
        )

        opt = keras.optimizers.Adam(
            learning_rate=lr_schedule
        )

        callbacks = []

    else:

        opt = keras.optimizers.Adam(
            learning_rate=0.01
        )

        reduce_lr = keras.callbacks.ReduceLROnPlateau(
            monitor="val_loss",
            factor=0.5,
            patience=5
        )

        callbacks = [reduce_lr]

    model = build_regression_model(opt)

    history = model.fit(
        X_train,
        y_train,
        validation_data=(X_val, y_val),
        epochs=100,
        batch_size=32,
        callbacks=callbacks,
        verbose=0
    )

    schedule_histories[schedule_name] = history

    best_loss = min(history.history["val_loss"])

    schedule_best_losses[schedule_name] = best_loss

    print(schedule_name, "Best Validation Loss:", best_loss)


# Plot validation loss curves
plt.figure(figsize=(11, 7))

for name, history in schedule_histories.items():

    plt.plot(
        history.history["val_loss"],
        label=name
    )

plt.title("Learning Rate Schedule Comparison")
plt.xlabel("Epochs")
plt.ylabel("Validation Loss")
plt.legend()
plt.grid()

plt.savefig("lr_schedules.png")
plt.show()


# ==================================================
# TASK 4: SELECT BEST OPTIMIZER AND SCHEDULE
# ==================================================

# Best optimizer from Task 2
best_optimizer_name = optimizer_df.loc[
    optimizer_df["mean_best_val_loss"].idxmin(),
    "optimizer"
]

# Best schedule from Task 3
best_schedule_name = min(
    schedule_best_losses,
    key=schedule_best_losses.get
)

print("\nBest Optimizer:", best_optimizer_name)
print("Best Schedule:", best_schedule_name)


def get_optimizer(name, learning_rate=0.01):

    if name == "SGD":
        return keras.optimizers.SGD(learning_rate=0.01)

    elif name == "SGD_Momentum":
        return keras.optimizers.SGD(
            learning_rate=0.01,
            momentum=0.9
        )

    elif name == "RMSprop":
        return keras.optimizers.RMSprop(
            learning_rate=0.001
        )

    else:
        return keras.optimizers.Adam(
            learning_rate=learning_rate
        )


def get_final_optimizer(optimizer_name, schedule_name):

    if optimizer_name == "SGD":
        return keras.optimizers.SGD(learning_rate=0.01)

    elif optimizer_name == "SGD_Momentum":
        return keras.optimizers.SGD(
            learning_rate=0.01,
            momentum=0.9
        )

    elif optimizer_name == "RMSprop":
        return keras.optimizers.RMSprop(
            learning_rate=0.001
        )

    # Adam with selected learning rate schedule
    if schedule_name == "Exponential Decay":

        schedule = keras.optimizers.schedules.ExponentialDecay(
            initial_learning_rate=0.01,
            decay_steps=100,
            decay_rate=0.9
        )

        return keras.optimizers.Adam(learning_rate=schedule)

    elif schedule_name == "ReduceLROnPlateau":
        return keras.optimizers.Adam(learning_rate=0.01)

    else:
        return keras.optimizers.Adam(learning_rate=0.01)


keras.utils.set_random_seed(42)

final_optimizer = get_final_optimizer(
    best_optimizer_name,
    best_schedule_name
)

final_model = build_regression_model(final_optimizer)

early_stopping = keras.callbacks.EarlyStopping(
    monitor="val_loss",
    patience=10,
    restore_best_weights=True
)

final_callbacks = [early_stopping]

if best_schedule_name == "ReduceLROnPlateau":
    final_callbacks.append(
        keras.callbacks.ReduceLROnPlateau(
            monitor="val_loss",
            factor=0.5,
            patience=5
        )
    )

final_history = final_model.fit(
    X_train,
    y_train,
    validation_data=(X_val, y_val),
    epochs=100,
    batch_size=32,
    callbacks=final_callbacks,
    verbose=1
)


# Test predictions
pred_scaled = final_model.predict(X_test)

# Convert predictions and target to original units
pred_original = y_scaler.inverse_transform(pred_scaled)
y_test_original = y_scaler.inverse_transform(y_test)

rmse = np.sqrt(
    mean_squared_error(y_test_original, pred_original)
)

r2 = r2_score(
    y_test_original,
    pred_original
)

metrics = pd.DataFrame([{
    "best_optimizer": best_optimizer_name,
    "best_schedule": best_schedule_name,
    "RMSE": rmse,
    "R2": r2
}])

metrics.to_csv(
    "diabetes_test_metrics.csv",
    index=False
)

print("\nFinal Test Metrics:")
print(metrics)

print("\nAll files saved successfully!")
