# AI's original draft (intentionally contains issues for the test-and-debug exercise).
# Issues: sigmoid output is not ideal for mutually exclusive classes; labels are not one-hot
# encoded; MSE is not the appropriate classification loss; no validation split is used.
import numpy as np
from tensorflow.keras import Sequential
from tensorflow.keras.layers import Dense

X = np.random.rand(500, 3)
y = np.random.randint(0, 3, 500)

model = Sequential([
    Dense(32, activation="relu", input_shape=(3,)),
    Dense(3, activation="sigmoid")
])
model.compile(optimizer="adam", loss="mean_squared_error", metrics=["accuracy"])
model.fit(X, y, epochs=20, verbose=1)
model.save("food_priority_model.keras")
