import pandas as pd
import joblib

from statsmodels.tsa.arima.model import ARIMA

sales = pd.read_csv(
    "data/daily_sales.csv",
    index_col=0,
    parse_dates=True
)

model = ARIMA(sales, order=(5,1,0))

model_fit = model.fit()

joblib.dump(model_fit, "models/arima_model.pkl")

print("ARIMA Model Saved Successfully")