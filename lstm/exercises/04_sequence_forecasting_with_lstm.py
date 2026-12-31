"""Use an LSTM to forecast the next point in a synthetic time series."""
import numpy as np
import tensorflow as tf
import matplotlib.pyplot as plt

tf.keras.utils.set_random_seed(42)
rng = np.random.default_rng(42)
t = np.arange(0, 1200)
series = np.sin(2 * np.pi * t / 50) + 0.35 * np.sin(2 * np.pi * t / 13)
series += rng.normal(0, 0.12, size=len(t))
series = series.astype("float32")

window = 40
X, y = [], []
for i in range(len(series) - window):
    X.append(series[i:i + window])
    y.append(series[i + window])
X = np.asarray(X)[..., np.newaxis]
y = np.asarray(y)

split = int(len(X) * 0.8)
X_train, X_test = X[:split], X[split:]
y_train, y_test = y[:split], y[split:]

model = tf.keras.Sequential([
    tf.keras.layers.Input(shape=(window, 1)),
    tf.keras.layers.LSTM(32),
    tf.keras.layers.Dense(1)
])
model.compile(optimizer="adam", loss="mse", metrics=["mae"])
model.fit(X_train, y_train, validation_split=0.2, epochs=8, batch_size=32, verbose=1)

pred = model.predict(X_test, verbose=0).ravel()
print("Test MAE:", round(float(np.mean(np.abs(pred - y_test))), 4))

plt.figure(figsize=(11, 4))
plt.plot(y_test[:200], label="Actual")
plt.plot(pred[:200], label="Predicted")
plt.title("LSTM next-step time-series forecast")
plt.xlabel("Test time step")
plt.ylabel("Value")
plt.legend()
plt.tight_layout()
plt.show()
