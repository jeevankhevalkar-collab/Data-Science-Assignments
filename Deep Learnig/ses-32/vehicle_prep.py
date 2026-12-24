import numpy as np  # noqa: I001
import tensorflow as tf
from tensorflow import keras # type: ignore


def prep_cnn(x):
    x = np.asarray(x, dtype=np.float32)
    return x / 255.0


def prep_vgg(x):
    x = tf.convert_to_tensor(x, dtype=tf.float32)

    x = tf.image.resize(x, (64, 64))

    x = keras.applications.vgg16.preprocess_input(x)

    return x.numpy()
