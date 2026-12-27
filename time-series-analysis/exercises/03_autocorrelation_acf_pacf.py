"""Visualize autocorrelation and partial autocorrelation."""
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from statsmodels.graphics.tsaplots import plot_acf, plot_pacf

rng = np.random.default_rng(21)
n = 250
noise = rng.normal(0, 1, n)
values = np.zeros(n)
for t in range(1, n):
    values[t] = 0.65 * values[t - 1] + noise[t]
series = pd.Series(values, index=pd.date_range("2022-01-01", periods=n, freq="D"))

fig, axes = plt.subplots(3, 1, figsize=(10, 8))
series.plot(ax=axes[0], title="Simulated AR(1) time series")
plot_acf(series, lags=30, ax=axes[1])
plot_pacf(series, lags=30, method="ywm", ax=axes[2])
plt.tight_layout()
plt.show()
