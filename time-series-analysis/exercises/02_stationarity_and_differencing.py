"""Test stationarity with ADF and see how differencing changes a series."""
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from statsmodels.tsa.stattools import adfuller

rng = np.random.default_rng(7)
index = pd.date_range("2020-01-01", periods=180, freq="D")
series = pd.Series(np.cumsum(rng.normal(0, 1, len(index))) + np.linspace(0, 8, len(index)), index=index)
differenced = series.diff().dropna()

def report(name, values):
    statistic, p_value, *_ = adfuller(values)
    print(f"{name}: ADF statistic={statistic:.3f}, p-value={p_value:.4f}")
    print("Interpretation:", "evidence of stationarity (reject unit-root null)" if p_value < 0.05 else "insufficient evidence of stationarity")

report("Original series", series)
report("First difference", differenced)

fig, axes = plt.subplots(2, 1, figsize=(10, 6))
series.plot(ax=axes[0], title="Original series")
differenced.plot(ax=axes[1], title="First-differenced series")
plt.tight_layout()
plt.show()
