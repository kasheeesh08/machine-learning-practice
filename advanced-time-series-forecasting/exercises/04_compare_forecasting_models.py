import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error
from statsmodels.tsa.arima.model import ARIMA
from statsmodels.tsa.holtwinters import ExponentialSmoothing
from statsmodels.tsa.statespace.sarimax import SARIMAX

rng = np.random.default_rng(100)
n = 108
dates = pd.date_range('2016-01-01', periods=n, freq='MS')
t = np.arange(n)
y = 100 + 0.2 * t + 10 * np.sin(2 * np.pi * t / 12) + rng.normal(0, 2.5, n)
series = pd.Series(y, index=dates, name='metric')
train, test = series.iloc[:-12], series.iloc[-12:]

forecasts = {}
forecasts['ARIMA'] = ARIMA(train, order=(1, 1, 1)).fit().forecast(12)
forecasts['SARIMA'] = SARIMAX(
    train, order=(1, 1, 1), seasonal_order=(1, 1, 1, 12),
    enforce_stationarity=False, enforce_invertibility=False
).fit(disp=False).forecast(12)
forecasts['Holt-Winters'] = ExponentialSmoothing(
    train, trend='add', seasonal='add', seasonal_periods=12,
    initialization_method='estimated'
).fit(optimized=True).forecast(12)

rows = []
for name, prediction in forecasts.items():
    rows.append({
        'Model': name,
        'MAE': mean_absolute_error(test, prediction),
        'RMSE': np.sqrt(mean_squared_error(test, prediction))
    })

results = pd.DataFrame(rows).sort_values('RMSE')
print('Held-out 12-month comparison (lower is better):')
print(results.round(3).to_string(index=False))
print('\nReminder: this is one synthetic holdout, not proof that one model is universally best.')
