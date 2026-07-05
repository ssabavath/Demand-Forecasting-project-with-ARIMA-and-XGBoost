import pandas as pd

from sklearn.metrics import mean_absolute_error
from statsmodels.tsa.arima.model import ARIMA

sales = pd.read_csv(
    "data/daily_sales.csv",
    index_col=0,
    parse_dates=True
)

train = sales[:-30]
test = sales[-30:]

model = ARIMA(train, order=(5,1,0))

model_fit = model.fit()

predictions = model_fit.forecast(steps=30)

mae = mean_absolute_error(test, predictions)

print("MAE:", mae)