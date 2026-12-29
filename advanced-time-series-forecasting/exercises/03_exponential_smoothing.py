import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.metrics import mean_absolute_error, mean_squared_error
from statsmodels.tsa.holtwinters import ExponentialSmoothing

rng = np.random.default_rng(21)
n = 96
dates = pd.date_range('2017-01-01', periods=n, freq='MS')
t = np.arange(n)
y = 50 + 0.35 * t + 9 * np.sin(2 * np.pi * t / 12) + rng.normal(0, 2, n)
series = pd.Series(y, index=dates, name='demand')
train, test = series.iloc[:-12], series.iloc[-12:]

model = ExponentialSmoothing(
    train,
    trend='add',
    seasonal='add',
    seasonal_periods=12,
    initialization_method='estimated'
)
fit = model.fit(optimized=True)
forecast = fit.forecast(len(test))

print('MAE:', round(mean_absolute_error(test, forecast), 3))
print('RMSE:', round(np.sqrt(mean_squared_error(test, forecast)), 3))

plt.figure(figsize=(10, 5))
plt.plot(train.index, train, label='Train')
plt.plot(test.index, test, label='Actual test')
plt.plot(forecast.index, forecast, label='Holt-Winters forecast')
plt.title('Exponential Smoothing with trend and seasonality')
plt.legend()
plt.tight_layout()
plt.show()
