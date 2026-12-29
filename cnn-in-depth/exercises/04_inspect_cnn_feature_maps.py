import matplotlib.pyplot as plt
from tensorflow import keras
from tensorflow.keras import layers

(x_train, _), _ = keras.datasets.mnist.load_data()
image = x_train[0].astype("float32") / 255.0
image = image[None, ..., None]

inputs = keras.Input(shape=(28, 28, 1))
conv1 = layers.Conv2D(8, 3, activation="relu", name="conv1")(inputs)
pool1 = layers.MaxPooling2D(name="pool1")(conv1)
conv2 = layers.Conv2D(16, 3, activation="relu", name="conv2")(pool1)
model = keras.Model(inputs, [conv1, pool1, conv2])
maps = model.predict(image, verbose=0)

fig, axes = plt.subplots(1, 9, figsize=(14, 3))
axes[0].imshow(image[0, :, :, 0], cmap="gray")
axes[0].set_title("Input"); axes[0].axis("off")
for i in range(8):
    axes[i+1].imshow(maps[0][0, :, :, i], cmap="viridis")
    axes[i+1].set_title(f"Map {i+1}"); axes[i+1].axis("off")
plt.tight_layout(); plt.show()
