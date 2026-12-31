import pandas as pd

df = pd.read_csv("data/churn.csv")

print(df.shape)
print(df.head())
print(df.columns.tolist())
print(df["Churn"].value_counts())

print(df.info())
print(df.isnull().sum())
print(df.describe())

print(df["TotalCharges"].dtype)
df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")
print(df["TotalCharges"].isnull().sum())