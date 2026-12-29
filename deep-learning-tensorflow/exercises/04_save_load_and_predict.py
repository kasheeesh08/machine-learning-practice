"""Save a trained Keras model, reload it, and inspect predictions."""
import numpy as np
import tensorflow as tf
from sklearn.datasets import make_moons
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

X, y = make_moons(n_samples=1000, noise=0.2, random_state=7)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=7, stratify=y
)
scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

model = tf.keras.Sequential([
    tf.keras.layers.Input(shape=(2,)),
    tf.keras.layers.Dense(16, activation="relu"),
    tf.keras.layers.Dense(1, activation="sigmoid"),
])
model.compile(optimizer="adam", loss="binary_crossentropy", metrics=["accuracy"])
model.fit(X_train, y_train, epochs=25, batch_size=32, verbose=0)

model.save("moons_classifier.keras")
loaded_model = tf.keras.models.load_model("moons_classifier.keras")
loss, accuracy = loaded_model.evaluate(X_test, y_test, verbose=0)
probabilities = loaded_model.predict(X_test[:5], verbose=0).ravel()
predictions = (probabilities >= 0.5).astype(int)

print(f"Reloaded model test accuracy: {accuracy:.4f}")
print("First five probabilities:", np.round(probabilities, 3))
print("First five predicted classes:", predictions)
print("First five actual classes:", y_test[:5])
