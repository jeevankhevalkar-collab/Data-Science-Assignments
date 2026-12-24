import numpy as np  # noqa: I001 # type: ignore
import pandas as pd # type: ignore
import matplotlib.pyplot as plt # type: ignore
import tensorflow as tf # type: ignore
import time  # noqa: F401

from tensorflow import keras # type: ignore
from tensorflow.keras import layers # pyright: ignore[reportMissingModuleSource]
from tensorflow.keras.preprocessing.image import ImageDataGenerator # type: ignore

from image_prep import prepare, reverse_prepare


keras.utils.set_random_seed(42)


# 1. Load Fashion-MNIST

(X_train, y_train), (X_test, y_test) = keras.datasets.fashion_mnist.load_data()

X_train = X_train[:3000]
y_train = y_train[:3000]

x = prepare(X_train, size=32, to_rgb=True)

assert x.shape == (3000, 32, 32, 3)
assert float(tf.reduce_min(x)) >= 0
assert float(tf.reduce_max(x)) <= 1

gray = reverse_prepare(x)

assert gray.shape == (3000, 32, 32, 1)

print("Prepared Shape:", x.shape)
print("Reverse Shape:", gray.shape)


# 2. Image Augmentation Grid

augmenter = ImageDataGenerator(
    rotation_range=20,
    zoom_range=0.15,
    horizontal_flip=True,
    brightness_range=(0.6, 1.4),
    shear_range=10
)

single_image = x[:1]

generator = augmenter.flow(
    single_image,
    batch_size=1,
    shuffle=False,
    seed=42
)

plt.figure(figsize=(12, 8))

for i in range(12):
    augmented_image = next(generator)[0]

    plt.subplot(3, 4, i + 1)
    plt.imshow(np.clip(augmented_image, 0, 1))
    plt.axis("off")
    plt.title(f"Augmented {i + 1}")

plt.tight_layout()
plt.savefig("augmentation_grid.png", dpi=300)
plt.show()


# 3. Prepare Training and Validation Data

X_train_6000 = prepare(
    keras.datasets.fashion_mnist.load_data()[0][0][:6000],
    size=32,
    to_rgb=True
)

y_train_6000 = keras.datasets.fashion_mnist.load_data()[0][1][:6000]

X_val = prepare(
    keras.datasets.fashion_mnist.load_data()[0][0][6000:7000],
    size=32,
    to_rgb=True
)

y_val = keras.datasets.fashion_mnist.load_data()[0][1][6000:7000]


# Prepare Test Data

X_test_prepared = prepare(X_test, size=32, to_rgb=True)


# CNN Model

def build_model():

    model = keras.Sequential([
        layers.Input(shape=(32, 32, 3)),

        layers.Conv2D(32, 3, activation="relu"),
        layers.MaxPooling2D(),

        layers.Conv2D(64, 3, activation="relu"),
        layers.MaxPooling2D(),

        layers.Flatten(),
        layers.Dense(10, activation="softmax")
    ])

    model.compile(
        optimizer="adam",
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"]
    )

    return model


# Plain CNN

keras.utils.set_random_seed(42)

plain_model = build_model()

plain_history = plain_model.fit(
    X_train_6000,
    y_train_6000,
    validation_data=(X_val, y_val),
    epochs=8,
    batch_size=64,
    verbose=1
)


# Augmented CNN

train_augmenter = ImageDataGenerator(
    rotation_range=20,
    zoom_range=0.15,
    horizontal_flip=True,
    brightness_range=(0.6, 1.4),
    shear_range=10
)

keras.utils.set_random_seed(42)

aug_model = build_model()

train_generator = train_augmenter.flow(
    X_train_6000.numpy(),
    y_train_6000,
    batch_size=64,
    seed=42
)

aug_history = aug_model.fit(
    train_generator,
    validation_data=(X_val, y_val),
    epochs=8,
    verbose=1
)


# 4. Test Both Models on Original Test Data

plain_test_loss, plain_test_acc = plain_model.evaluate(
    X_test_prepared,
    y_test,
    verbose=0
)

aug_test_loss, aug_test_acc = aug_model.evaluate(
    X_test_prepared,
    y_test,
    verbose=0
)


# Create Harder Test Set

test_augmenter = ImageDataGenerator(
    rotation_range=20,
    brightness_range=(0.6, 1.4)
)

hard_test_generator = test_augmenter.flow(
    X_test_prepared.numpy(),
    y_test,
    batch_size=64,
    shuffle=False,
    seed=42
)

hard_test_images = []
hard_test_labels = []

for i in range(len(hard_test_generator)):
    batch_images, batch_labels = hard_test_generator[i]
    hard_test_images.append(batch_images)
    hard_test_labels.append(batch_labels)

hard_test_images = np.concatenate(hard_test_images, axis=0)[:len(y_test)]
hard_test_labels = np.concatenate(hard_test_labels, axis=0)[:len(y_test)]


# Evaluate on Hard Test Set

plain_hard_loss, plain_hard_acc = plain_model.evaluate(
    hard_test_images,
    hard_test_labels,
    verbose=0
)

aug_hard_loss, aug_hard_acc = aug_model.evaluate(
    hard_test_images,
    hard_test_labels,
    verbose=0
)


# Save Results

results = pd.DataFrame({
    "Model": ["Plain CNN", "Augmented CNN"],
    "Original Test Accuracy": [
        plain_test_acc,
        aug_test_acc
    ],
    "Hard Test Accuracy": [
        plain_hard_acc,
        aug_hard_acc
    ]
})

results.to_csv("augmentation_results.csv", index=False)

print("\nAugmentation Results:")
print(results)


# Save Better Model

if aug_test_acc >= plain_test_acc:
    best_model = aug_model
else:
    best_model = plain_model

best_model.save("fashion_aug.keras")

print("\nBest model saved as fashion_aug.keras")