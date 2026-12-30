import pandas as pd

df = pd.read_csv("Telco-Customer-Churn.csv")

df.columns = df.columns.str.strip()

df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")

df.drop_duplicates(inplace=True)

df.dropna(subset=["TotalCharges"], inplace=True)

df.drop(columns=["customerID"], inplace=True)

print(df.info())
print(df.isnull().sum())