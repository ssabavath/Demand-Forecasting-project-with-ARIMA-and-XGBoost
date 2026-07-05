import pandas as pd
import joblib

from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error

from xgboost import XGBRegressor

df = pd.read_csv("data/daily_sales.csv")

df["date"] = pd.to_datetime(df["date"])

df["day"] = df["date"].dt.day
df["month"] = df["date"].dt.month
df["year"] = df["date"].dt.year
df["dayofweek"] = df["date"].dt.dayofweek

df["lag_1"] = df["sales"].shift(1)
df["lag_7"] = df["sales"].shift(7)

df["rolling_mean_7"] = df["sales"].rolling(7).mean()

df.dropna(inplace=True)

X = df[
    [
        "day",
        "month",
        "year",
        "dayofweek",
        "lag_1",
        "lag_7",
        "rolling_mean_7"
    ]
]

y = df["sales"]

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    shuffle=False
)

model = XGBRegressor(
    n_estimators=200,
    max_depth=5,
    learning_rate=0.05
)

model.fit(X_train, y_train)

predictions = model.predict(X_test)

mae = mean_absolute_error(
    y_test,
    predictions
)

print("XGBoost MAE:", mae)

joblib.dump(
    model,
    "models/xgboost_model.pkl"
)

print("Model Saved")