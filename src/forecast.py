import joblib

model = joblib.load("models/arima_model.pkl")

forecast = model.forecast(steps=30)

print(forecast)