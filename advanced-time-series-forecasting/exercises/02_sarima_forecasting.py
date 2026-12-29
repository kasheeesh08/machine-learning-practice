import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.metrics import mean_absolute_error, mean_squared_error
from statsmodels.tsa.statespace.sarimax import SARIMAX

rng = np.random.default_rng(7)
n = 120
dates = pd.date_range('2015-01-01', periods=n, freq='MS')
t = np.arange(n)
y = 80 + 0.25 * t + 12 * np.sin(2 * np.pi * t / 12) + rng.normal(0, 3, n)
series = pd.Series(y, index=dates, name='sales')
train, test = series.iloc[:-12], series.iloc[-12:]

# (p,d,q)=(1,1,1); seasonal (P,D,Q,s)=(1,1,1,12)
model = SARIMAX(
    train,
    order=(1, 1, 1),
    seasonal_order=(1, 1, 1, 12),
    enforce_stationarity=False,
    enforce_invertibility=False
)
fit = model.fit(disp=False)
forecast = fit.get_forecast(steps=len(test)).predicted_mean

print('MAE:', round(mean_absolute_error(test, forecast), 3))
print('RMSE:', round(np.sqrt(mean_squared_error(test, forecast)), 3))
print(fit.summary())

plt.figure(figsize=(10, 5))
plt.plot(train.index, train, label='Train')
plt.plot(test.index, test, label='Actual test')
plt.plot(forecast.index, forecast, label='SARIMA forecast')
plt.title('SARIMA: 12-month forecast')
plt.legend()
plt.tight_layout()
plt.show()
