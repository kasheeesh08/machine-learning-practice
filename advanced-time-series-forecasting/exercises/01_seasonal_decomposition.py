import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from statsmodels.tsa.seasonal import seasonal_decompose

rng = np.random.default_rng(42)
dates = pd.date_range('2018-01-01', periods=72, freq='MS')
trend = np.linspace(100, 160, len(dates))
seasonal = 15 * np.sin(2 * np.pi * np.arange(len(dates)) / 12)
noise = rng.normal(0, 3, len(dates))
series = pd.Series(trend + seasonal + noise, index=dates, name='value')

result = seasonal_decompose(series, model='additive', period=12)
result.plot()
plt.suptitle('Additive seasonal decomposition', y=1.02)
plt.tight_layout()
plt.show()

print('Observed values:', len(series))
print('Trend component (first 5):')
print(result.trend.dropna().head())
print('\nSeasonal component (first 12):')
print(result.seasonal.head(12).round(2))
