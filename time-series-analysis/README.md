# Time Series Analysis

Four practical exercises covering foundational time-series analysis and forecasting.

## Exercises
1. `01_trend_seasonality_decomposition.py` — additive decomposition into trend, seasonal and residual components.
2. `02_stationarity_and_differencing.py` — Augmented Dickey-Fuller (ADF) test and first differencing.
3. `03_autocorrelation_acf_pacf.py` — interpret ACF and PACF plots using a simulated AR(1) process.
4. `04_arima_forecasting.py` — fit ARIMA and evaluate forecasts on a chronological holdout using MAE and RMSE.

## Install
```powershell
python -m pip install numpy pandas matplotlib scikit-learn statsmodels
```

## Run from repository root
```powershell
python .\time-series-analysis\exercises\01_trend_seasonality_decomposition.py
python .\time-series-analysis\exercises\02_stationarity_and_differencing.py
python .\time-series-analysis\exercises\03_autocorrelation_acf_pacf.py
python .\time-series-analysis\exercises\04_arima_forecasting.py
```

All exercises generate synthetic data; no external dataset is required.

## Important notes
- Preserve chronological order when splitting time-series data. Do not randomly shuffle it.
- ADF's null hypothesis is that the series has a unit root (non-stationarity).
- ACF measures correlation with lagged values; PACF measures the relationship at a lag after accounting for shorter lags.
- The ARIMA exercise is a basic non-seasonal baseline. The synthetic series contains seasonality, so a seasonal model such as SARIMA may be a useful extension.
- Evaluate forecasts on data not used to fit the model.
