import pandas as pd

df = pd.read_csv("data/train.csv")

df["date"] = pd.to_datetime(df["date"])

daily_sales = df.groupby("date")["sales"].sum()

daily_sales.to_csv("data/daily_sales.csv")

print("Daily Sales Dataset Created")