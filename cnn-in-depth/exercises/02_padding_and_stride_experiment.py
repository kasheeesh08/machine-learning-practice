import tensorflow as tf
import numpy as np

image = tf.constant(np.arange(25, dtype=np.float32).reshape(1, 5, 5, 1))
kernel = tf.ones((3, 3, 1, 1), dtype=tf.float32)
for padding in ["VALID", "SAME"]:
    for stride in [1, 2]:
        output = tf.nn.conv2d(image, kernel,
            strides=[1, stride, stride, 1], padding=padding)
        print(f"padding={padding}, stride={stride}")
        print("Output shape:", output.shape)
        print(output.numpy()[0, :, :, 0], "\n")
