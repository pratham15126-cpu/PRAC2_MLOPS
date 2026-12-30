import pandas as pd

df = pd.read_csv("Telco-Customer-Churn.csv")

df.columns = df.columns.str.strip()

df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")

df.drop_duplicates(inplace=True)

df.dropna(subset=["TotalCharges"], inplace=True)

df.drop(columns=["customerID"], inplace=True)

print(df.info())
print(df.isnull().sum())

binary_columns = ["gender", "Partner", "Dependents", "PhoneService",
                  "PaperlessBilling", "Churn"]

for col in binary_columns:
    df[col] = df[col].map({
        "Female": 0, "Male": 1,
        "No": 0, "Yes": 1
    })

df = pd.get_dummies(df, drop_first=True, dtype=int)

df.to_csv("02_encoded_data.csv", index=False)

from sklearn.preprocessing import StandardScaler

df = pd.read_csv("02_encoded_data.csv")

columns = ["tenure", "MonthlyCharges", "TotalCharges"]

scaler = StandardScaler()

df[columns] = scaler.fit_transform(df[columns])

df.to_csv("03_scaled_data.csv", index=False)

import pandas as pd
from sklearn.model_selection import train_test_split

df = pd.read_csv("03_scaled_data.csv")

X = df.drop("Churn", axis=1)
y = df["Churn"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

print("Training data:", X_train.shape)
print("Testing data:", X_test.shape)

X_train.to_csv("X_train.csv", index=False)
X_test.to_csv("X_test.csv", index=False)

y_train.to_csv("y_train.csv", index=False)
y_test.to_csv("y_test.csv", index=False)
