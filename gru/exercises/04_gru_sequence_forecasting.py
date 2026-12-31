"""Forecast a synthetic time series using a GRU."""
import numpy as np
import tensorflow as tf
import matplotlib.pyplot as plt

tf.keras.utils.set_random_seed(42)
rng = np.random.default_rng(42)
t = np.arange(1200)
series = (np.sin(2 * np.pi * t / 48) + 0.25 * np.sin(2 * np.pi * t / 11)
          + rng.normal(0, 0.1, len(t))).astype("float32")

window = 40
X = np.array([series[i:i + window] for i in range(len(series) - window)])[..., None]
y = series[window:]
split = int(len(X) * 0.8)
X_train, X_test, y_train, y_test = X[:split], X[split:], y[:split], y[split:]

model = tf.keras.Sequential([
    tf.keras.layers.Input(shape=(window, 1)),
    tf.keras.layers.GRU(32),
    tf.keras.layers.Dense(1)
])
model.compile(optimizer="adam", loss="mse", metrics=["mae"])
model.fit(X_train, y_train, validation_split=0.2, epochs=8, batch_size=32)
pred = model.predict(X_test, verbose=0).ravel()
print("Test MAE:", round(float(np.mean(np.abs(pred - y_test))), 4))

plt.plot(y_test[:200], label="Actual")
plt.plot(pred[:200], label="Predicted")
plt.title("GRU next-step forecast")
plt.xlabel("Test time step")
plt.ylabel("Value")
plt.legend()
plt.tight_layout()
plt.show()
