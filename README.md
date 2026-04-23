# E-Commerce Demand Forecasting — Olist Dataset

End-to-end time-series forecasting pipeline for daily sales and multi-category product demand using the [Olist Brazilian E-Commerce dataset](https://www.kaggle.com/datasets/olistbr/brazilian-ecommerce).

---

## Overview

| Task | Model | RMSE |
|------|-------|------|
| Daily Sales Forecast | SARIMAX | ~15,000 |
| Daily Sales Forecast | **XGBoost** | **~3,000** |
| Category-Level Demand (35 categories) | Global XGBoost (multi-output) | Per-category |

---

## Pipeline

```
Raw CSVs → Preprocessing → Feature Engineering → Modeling → 7-Day Forecast
```

1. **Preprocessing** — Filter to `delivered` orders; compute `value = (price + freight) × quantity`; merge related product categories; flag Brazilian public holidays + Black Friday.
2. **Stationarity & Decomposition** — ADF test confirms stationarity; ETS decomposition reveals strong weekly seasonality (period = 7).
3. **SARIMAX** — `auto_arima` selects optimal order; `is_holiday` included as exogenous variable.
4. **XGBoost** — Lag features (lag-1, lag-2), rolling mean, day-of-week, month, is_weekend, is_holiday. Outperforms SARIMAX by ~5×.
5. **Multi-Category Forecast** — Single global XGBoost trained on a date × category pivot table; 7-day autoregressive rolling forecast.

---

## Quickstart

```bash
pip install pandas numpy matplotlib statsmodels pmdarima xgboost scikit-learn holidays joblib

# Download data
kaggle datasets download -d olistbr/brazilian-ecommerce
unzip brazilian-ecommerce.zip

# Load saved model
import joblib
model = joblib.load('sales_forecast_model.pkl')
```

---

## Key Design Decisions

- **Delivered orders only** — models real fulfilled demand, not noise from cancellations.
- **Black Friday manually added** — not captured in standard holiday libraries but drives the largest sales spike.
- **Global multi-output XGBoost** — one model for all categories; simpler to deploy than N individual models.
- **Chronological train/test split** — prevents data leakage in time-series evaluation.

---

## Dataset

Source: [Kaggle — Olist Brazilian E-Commerce](https://www.kaggle.com/datasets/olistbr/brazilian-ecommerce) · License: CC BY-NC-SA 4.0
