"""Explore trend, seasonality and residual components in a synthetic series."""
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from statsmodels.tsa.seasonal import seasonal_decompose

rng = np.random.default_rng(42)
periods = 120
index = pd.date_range("2015-01-01", periods=periods, freq="MS")
trend = np.linspace(30, 80, periods)
seasonal_pattern = np.array([0, 4, 8, 10, 7, 3, -2, -5, -7, -5, -2, 2])
seasonality = np.tile(seasonal_pattern, periods // 12)
series = pd.Series(trend + seasonality + rng.normal(0, 2, periods), index=index, name="sales")

result = seasonal_decompose(series, model="additive", period=12)
print("First observations:\n", series.head())
result.plot()
plt.suptitle("Trend, seasonality and residual decomposition", y=1.02)
plt.tight_layout()
plt.show()
