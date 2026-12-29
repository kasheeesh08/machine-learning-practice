# Advanced Time Series Forecasting

Additional practice beyond the original CampusX ZIP.

## Exercises
1. `01_seasonal_decomposition.py` — additive trend, seasonal and residual decomposition.
2. `02_sarima_forecasting.py` — seasonal ARIMA with a 12-period seasonal cycle.
3. `03_exponential_smoothing.py` — Holt-Winters additive trend and seasonality.
4. `04_compare_forecasting_models.py` — compare ARIMA, SARIMA and Holt-Winters on a chronological holdout.

## Install
```bash
python -m pip install numpy pandas matplotlib scikit-learn statsmodels
```

## Run
Run each script from the repository root, for example:
```bash
python .\\advanced-time-series-forecasting\\exercises\\01_seasonal_decomposition.py
```

All exercises generate synthetic monthly data; no external CSV is required.

## Important practice notes
- Preserve chronological order; do not randomly shuffle time-series observations.
- Fit models on training observations only and evaluate on a later holdout.
- Seasonal period `12` here represents monthly data with yearly seasonality.
- Compare forecasts using more than one metric and, in real projects, rolling-origin validation.
- Prophet is not included in this starter because it is an optional third-party package; these exercises focus on statsmodels implementations.
