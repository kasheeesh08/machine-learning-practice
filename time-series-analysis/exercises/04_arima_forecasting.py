"""Fit a simple ARIMA model and evaluate forecasts on a chronological holdout."""
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.metrics import mean_absolute_error, mean_squared_error
from statsmodels.tsa.arima.model import ARIMA

rng = np.random.default_rng(42)
n = 180
index = pd.date_range("2010-01-01", periods=n, freq="MS")
trend = np.linspace(50, 90, n)
seasonal = 6 * np.sin(2 * np.pi * np.arange(n) / 12)
series = pd.Series(trend + seasonal + rng.normal(0, 2, n), index=index, name="value")

split = int(len(series) * 0.8)
train, test = series.iloc[:split], series.iloc[split:]
model = ARIMA(train, order=(2, 1, 2))
fit = model.fit()
forecast = fit.forecast(steps=len(test))

print(f"MAE:  {mean_absolute_error(test, forecast):.3f}")
print(f"RMSE: {np.sqrt(mean_squared_error(test, forecast)):.3f}")
print("\nModel summary:\n", fit.summary())

plt.figure(figsize=(11, 5))
train.plot(label="Train")
test.plot(label="Actual test")
forecast.index = test.index
forecast.plot(label="ARIMA forecast")
plt.title("ARIMA forecast on chronological holdout")
plt.legend()
plt.tight_layout()
plt.show()
