# E-Commerce Demand Forecasting — Olist Dataset
A time series forecasting project that predicts daily sales and category-level demand using the Brazilian Olist e-commerce dataset. Two approaches are explored: a classical statistical model (SARIMAX) and a machine learning model (XGBoost).

# Project Structure
ecommerce-demand-forecasting/
│
├── notebooks/
│   └── demand_forecasting.ipynb       # End-to-end analysis and modelling
│
├── models/
│   └── sales_forecast_model.pkl       # Serialized XGBoost model
│
├── data/                              # Raw CSVs (not tracked — see setup)
│   └── .gitkeep
│
├── requirements.txt
├── .gitignore
└── README.md
