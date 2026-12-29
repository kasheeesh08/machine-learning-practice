"""Compare a small CNN trained from scratch with a frozen MobileNetV2 feature extractor."""
import tensorflow as tf
from tensorflow.keras import layers, Model
from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input

(x_train, y_train), (x_test, y_test) = tf.keras.datasets.cifar10.load_data()
x_train, y_train = x_train[:4000], y_train[:4000]
x_test, y_test = x_test[:1000], y_test[:1000]
y_train_cat = tf.keras.utils.to_categorical(y_train, 10)
y_test_cat = tf.keras.utils.to_categorical(y_test, 10)

scratch = tf.keras.Sequential([
    layers.Input((32, 32, 3)), layers.Rescaling(1./255),
    layers.Conv2D(32, 3, activation="relu"), layers.MaxPooling2D(),
    layers.Conv2D(64, 3, activation="relu"), layers.MaxPooling2D(),
    layers.Flatten(), layers.Dense(64, activation="relu"),
    layers.Dense(10, activation="softmax")
])
scratch.compile(optimizer="adam", loss="categorical_crossentropy", metrics=["accuracy"])
print("Training scratch CNN")
scratch.fit(x_train, y_train_cat, validation_split=0.2, epochs=3, batch_size=32, verbose=1)
print("Scratch CNN test metrics:", scratch.evaluate(x_test, y_test_cat, verbose=0))

# Transfer model: resize images and use ImageNet preprocessing.
train_resized = preprocess_input(tf.image.resize(tf.cast(x_train, tf.float32), (96, 96)))
test_resized = preprocess_input(tf.image.resize(tf.cast(x_test, tf.float32), (96, 96)))
base = MobileNetV2(weights="imagenet", include_top=False, input_shape=(96, 96, 3))
base.trainable = False
inputs = layers.Input((96, 96, 3))
x = base(inputs, training=False)
x = layers.GlobalAveragePooling2D()(x)
outputs = layers.Dense(10, activation="softmax")(x)
transfer = Model(inputs, outputs)
transfer.compile(optimizer="adam", loss="categorical_crossentropy", metrics=["accuracy"])
print("Training frozen MobileNetV2 classifier")
transfer.fit(train_resized, y_train_cat, validation_split=0.2, epochs=3, batch_size=32, verbose=1)
print("Transfer model test metrics:", transfer.evaluate(test_resized, y_test_cat, verbose=0))
print("Compare results cautiously: this is a small subset and a teaching experiment, not a benchmark.")
