"""Load ImageNet-pretrained MobileNetV2 and inspect its predictions on CIFAR-10 images."""
import numpy as np
import matplotlib.pyplot as plt
import tensorflow as tf
from tensorflow.keras.applications.mobilenet_v2 import MobileNetV2, preprocess_input, decode_predictions

(x_train, y_train), _ = tf.keras.datasets.cifar10.load_data()
images = tf.image.resize(x_train[:8], (224, 224)).numpy()
model = MobileNetV2(weights="imagenet", include_top=True)
inputs = preprocess_input(images.copy())
predictions = model.predict(inputs, verbose=0)
labels = decode_predictions(predictions, top=3)
fig, axes = plt.subplots(2, 4, figsize=(14, 7))
for ax, image, result in zip(axes.flat, x_train[:8], labels):
    ax.imshow(image)
    ax.set_title("\n".join(f"{name}: {score:.2f}" for _, name, score in result), fontsize=8)
    ax.axis("off")
plt.suptitle("ImageNet MobileNetV2 predictions (CIFAR-10 images)")
plt.tight_layout()
plt.show()
