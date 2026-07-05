# Demand Forecasting using ARIMA and XGBoost

## Project Overview

This project predicts future product demand using historical sales data. Two forecasting approaches were implemented and compared:

- ARIMA (Time Series Forecasting)
- XGBoost (Machine Learning Forecasting)

The goal was to identify the best-performing model for demand prediction.

---

## Dataset

Source: Kaggle Store Item Demand Forecasting Challenge

Features:
- Date
- Store
- Item
- Sales

Dataset Size:
- 913,000 records

---

## Project Structure

demand-forecasting-arima/

├── api/
│   └── main.py
│
├── data/
│   ├── train.csv
│   └── daily_sales.csv
│
├── models/
│   ├── arima_model.pkl
│   └── xgboost_model.pkl
│
├── src/
│   ├── eda.py
│   ├── preprocess.py
│   ├── train_arima.py
│   ├── train_xgboost.py
│   ├── evaluate.py
│   └── forecast.py
│
├── Dockerfile
├── requirements.txt
└── README.md

---

## Technologies Used

- Python
- Pandas
- NumPy
- Statsmodels
- Scikit-Learn
- XGBoost
- FastAPI
- Docker

---

## Workflow

1. Data Analysis (EDA)
2. Data Preprocessing
3. ARIMA Forecasting
4. XGBoost Forecasting
5. Model Evaluation
6. Model Comparison
7. Deployment

---

## Feature Engineering

For XGBoost:

- Lag Features
  - lag_1
  - lag_7

- Rolling Features
  - rolling_mean_7

- Date Features
  - Day
  - Month
  - Year
  - Day of Week

---

## Model Performance

| Model | MAE |
|---------|---------|
| ARIMA | 5356.52 |
| XGBoost | 561.50 |

### Best Model

XGBoost achieved significantly better performance and reduced forecasting error by approximately 90%.

---

## How to Run

### Install Dependencies

```bash
pip install -r requirements.txt
```

### Train ARIMA

```bash
python src/train_arima.py
```

### Train XGBoost

```bash
python src/train_xgboost.py
```

### Generate Forecasts

```bash
python src/forecast.py
```

### Evaluate Models

```bash
python src/evaluate.py
```

---

## Results

- Built a complete demand forecasting pipeline.
- Compared traditional time-series forecasting with machine learning.
- Improved forecasting accuracy from MAE 5356 to MAE 561 using XGBoost.

---

