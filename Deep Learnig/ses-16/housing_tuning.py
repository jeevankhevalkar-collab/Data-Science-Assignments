import numpy as np  # noqa: F401, I001
import pandas as pd
import tensorflow as tf  # noqa: F401
import keras_tuner as kt # type: ignore
import json
import time

from sklearn.datasets import fetch_california_housing
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

from tensorflow.keras.models import Sequential # type: ignore
from tensorflow.keras.layers import Dense# type: ignore
from tensorflow.keras.optimizers import Adam# type: ignore

# ==========================================
# 1. LOAD DATA AND PREPROCESSING
# ==========================================

data = fetch_california_housing()

X = pd.DataFrame(data.data, columns=data.feature_names)
y = data.target

# Sample 8000 rows
X = X.sample(n=8000, random_state=42)
y = y[X.index]

# Split 70/15/15
X_train, X_temp, y_train, y_temp = train_test_split(
    X, y, test_size=0.30, random_state=42
)

X_val, X_test, y_val, y_test = train_test_split(
    X_temp, y_temp, test_size=0.50, random_state=42
)

# Standardization
scaler = StandardScaler()

X_train = scaler.fit_transform(X_train)
X_val = scaler.transform(X_val)
X_test = scaler.transform(X_test)


# ==========================================
# 2. BASELINE MODEL
# ==========================================

baseline = Sequential([
    Dense(32, activation='relu', input_shape=(X_train.shape[1],)),
    Dense(32, activation='relu'),
    Dense(1, activation='linear')
])

baseline.compile(
    optimizer='adam',
    loss='mse',
    metrics=['mae']
)

start = time.time()

baseline_history = baseline.fit(
    X_train, y_train,
    validation_data=(X_val, y_val),
    epochs=30,
    batch_size=64,
    verbose=1
)

baseline_time = time.time() - start

baseline_mae = min(baseline_history.history['val_mae'])

print("Baseline Validation MAE:", baseline_mae)
print("Baseline Training Seconds:", baseline_time)


# ==========================================
# 3. ARCHITECTURE SWEEP
# ==========================================

architecture_results = []

for layers in [1, 2, 3]:

    for neurons in [16, 64]:

        model = Sequential()

        model.add(Dense(
            neurons,
            activation='relu',
            input_shape=(X_train.shape[1],)
        ))

        for _ in range(layers - 1):
            model.add(Dense(neurons, activation='relu'))

        model.add(Dense(1, activation='linear'))

        model.compile(
            optimizer='adam',
            loss='mse',
            metrics=['mae']
        )

        start = time.time()

        history = model.fit(
            X_train, y_train,
            validation_data=(X_val, y_val),
            epochs=20,
            batch_size=64,
            verbose=0
        )

        training_seconds = time.time() - start

        val_mae = min(history.history['val_mae'])

        architecture_results.append({
            'layers': layers,
            'neurons': neurons,
            'val_mae': val_mae,
            'training_seconds': training_seconds
        })

architecture_df = pd.DataFrame(architecture_results)

architecture_df.to_csv(
    'architecture_sweep.csv',
    index=False
)

print("\nArchitecture Sweep Results:")
print(architecture_df)


# ==========================================
# 4. BATCH SIZE AND EPOCH SWEEP
# ==========================================

best_architecture = architecture_df.loc[
    architecture_df['val_mae'].idxmin()
]

best_layers = int(best_architecture['layers'])
best_neurons = int(best_architecture['neurons'])

batch_results = []

for batch_size in [16, 64, 256]:

    for epochs in [10, 30]:

        model = Sequential()

        for i in range(best_layers):
            if i == 0:
                model.add(Dense(
                    best_neurons,
                    activation='relu',
                    input_shape=(X_train.shape[1],)
                ))
            else:
                model.add(Dense(best_neurons, activation='relu'))

        model.add(Dense(1, activation='linear'))

        model.compile(
            optimizer='adam',
            loss='mse',
            metrics=['mae']
        )

        start = time.time()

        history = model.fit(
            X_train, y_train,
            validation_data=(X_val, y_val),
            epochs=epochs,
            batch_size=batch_size,
            verbose=0
        )

        training_seconds = time.time() - start

        val_mae = min(history.history['val_mae'])

        batch_results.append({
            'batch_size': batch_size,
            'epochs': epochs,
            'val_mae': val_mae,
            'training_seconds': training_seconds
        })

batch_df = pd.DataFrame(batch_results)

batch_df.to_csv(
    'batch_epoch_sweep.csv',
    index=False
)

print("\nBatch Epoch Sweep Results:")
print(batch_df)


# ==========================================
# 5. KERAS TUNER RANDOM SEARCH
# ==========================================

def build_model(hp):

    units = hp.Int(
        'units',
        min_value=16,
        max_value=128,
        step=16
    )

    learning_rate = hp.Float(
        'learning_rate',
        min_value=1e-4,
        max_value=1e-2,
        sampling='log'
    )

    initializer = hp.Choice(
        'initializer',
        values=[
            'glorot_uniform',
            'he_normal',
            'random_normal'
        ]
    )

    model = Sequential([
        Dense(
            units,
            activation='relu',
            kernel_initializer=initializer,
            input_shape=(X_train.shape[1],)
        ),

        Dense(
            units,
            activation='relu',
            kernel_initializer=initializer
        ),

        Dense(1, activation='linear')
    ])

    model.compile(
        optimizer=Adam(learning_rate=learning_rate),
        loss='mse',
        metrics=['mae']
    )

    return model


tuner = kt.RandomSearch(
    build_model,
    objective='val_mae',
    max_trials=8,
    executions_per_trial=1,
    directory='housing_tuner',
    project_name='random_search',
    overwrite=True
)

tuner.search(
    X_train, y_train,
    validation_data=(X_val, y_val),
    epochs=10,
    batch_size=64,
    verbose=1
)


# ==========================================
# 6. BEST HYPERPARAMETERS
# ==========================================

best_hp = tuner.get_best_hyperparameters(1)[0]

best_values = best_hp.values

with open('best_hparams.json', 'w') as f:
    json.dump(best_values, f, indent=4)

best_model = tuner.get_best_models(1)[0]

best_val_mae = min(
    tuner.oracle.get_trial(trial_id).metrics
    .get_history('val_mae')[0].value
    for trial_id in tuner.oracle.end_order
)

print("\nBest Hyperparameters:")
print(best_values)

print("\nBaseline Validation MAE:", baseline_mae)

print("Best Tuner Validation MAE:", best_val_mae)