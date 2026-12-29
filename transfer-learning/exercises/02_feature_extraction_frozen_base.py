"""Train a CIFAR-10 classifier while keeping pretrained MobileNetV2 frozen."""
import tensorflow as tf
from tensorflow.keras import layers, Model
from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input

(x_train, y_train), (x_test, y_test) = tf.keras.datasets.cifar10.load_data()
# Small subset keeps this learning exercise manageable on a typical laptop.
x_train, y_train = x_train[:5000], y_train[:5000]
x_test, y_test = x_test[:1000], y_test[:1000]

def prepare(images, labels):
    images = tf.image.resize(tf.cast(images, tf.float32), (96, 96))
    images = preprocess_input(images)
    return images, tf.keras.utils.to_categorical(labels, 10)

train_x, train_y = prepare(x_train, y_train)
test_x, test_y = prepare(x_test, y_test)
base = MobileNetV2(weights="imagenet", include_top=False, input_shape=(96, 96, 3))
base.trainable = False
inputs = layers.Input((96, 96, 3))
x = base(inputs, training=False)
x = layers.GlobalAveragePooling2D()(x)
x = layers.Dropout(0.2)(x)
outputs = layers.Dense(10, activation="softmax")(x)
model = Model(inputs, outputs)
model.compile(optimizer="adam", loss="categorical_crossentropy", metrics=["accuracy"])
model.summary()
model.fit(train_x, train_y, validation_split=0.2, epochs=3, batch_size=32)
print("Test metrics:", model.evaluate(test_x, test_y, verbose=0))
