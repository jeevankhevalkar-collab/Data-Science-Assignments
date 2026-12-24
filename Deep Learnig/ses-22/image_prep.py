import tensorflow as tf   # type: ignore # noqa: I001



def prepare(images, size=32, to_rgb=True):
    images = tf.convert_to_tensor(images, dtype=tf.float32)
    images = images / 255.0

    if len(images.shape) == 3:
        images = tf.expand_dims(images, axis=-1)

    images = tf.image.resize(images, (size, size))

    if to_rgb and images.shape[-1] == 1:
        images = tf.image.grayscale_to_rgb(images)

    return images


def reverse_prepare(images):
    images = tf.convert_to_tensor(images, dtype=tf.float32)

    if images.shape[-1] == 3:
        images = tf.image.rgb_to_grayscale(images)

    return images