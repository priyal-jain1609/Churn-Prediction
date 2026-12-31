import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler


def load_data():
    df = pd.read_csv("data/churn.csv")

    df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")
    df = df.dropna(subset=["TotalCharges"])
    df = df.drop(columns=["customerID"])
    df["Churn"] = (df["Churn"] == "Yes").astype(int)

    X = df.drop(columns=["Churn"])
    y = df["Churn"]
    X = pd.get_dummies(X, drop_first=True, dtype=int)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    return X_train, X_test, X_train_scaled, X_test_scaled, y_train, y_test, scaler


if __name__ == "__main__":
    X_train, X_test, X_train_scaled, X_test_scaled, y_train, y_test, scaler = load_data()
    print(X_train.shape, X_test.shape)
    print(y_train.mean(), y_test.mean())





# import pandas as pd

# df = pd.read_csv("data/churn.csv")

# df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")
# print("Missing TotalCharges:", df["TotalCharges"].isnull().sum())

# df = df.dropna(subset=["TotalCharges"])
# print("Rows after cleaning:", len(df))

# df = df.drop(columns=["customerID"])
# df["Churn"] = (df["Churn"] == "Yes").astype(int)

# print(df.shape)
# print(df["Churn"].value_counts())

# X = df.drop(columns=["Churn"])
# y = df["Churn"]

# X = pd.get_dummies(X, drop_first=True, dtype=int)

# print(X.shape)
# print(X.columns.tolist())

# from sklearn.model_selection import train_test_split
# from sklearn.preprocessing import StandardScaler

# X_train, X_test, y_train, y_test = train_test_split(
#     X, y, test_size=0.2, random_state=42, stratify=y
# )

# scaler = StandardScaler()
# X_train_scaled = scaler.fit_transform(X_train)
# X_test_scaled = scaler.transform(X_test)

# print(X_train.shape, X_test.shape)
# print(y_train.mean(), y_test.mean())