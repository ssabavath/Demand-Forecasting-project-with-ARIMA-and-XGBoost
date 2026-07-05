from fastapi import FastAPI
import joblib

app = FastAPI()

model = joblib.load("models/arima_model.pkl")

@app.get("/")
def home():
    return {"message": "Demand Forecasting API"}

@app.get("/forecast")
def forecast():
    result = model.forecast(steps=30)

    return {
        "forecast": result.tolist()
    }