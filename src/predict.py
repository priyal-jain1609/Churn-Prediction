import joblib
import pandas as pd

model = joblib.load("models/churn_model.pkl")
feature_columns = joblib.load("models/feature_columns.pkl")

customer = {
    "gender": "Female",
    "SeniorCitizen": 0,
    "Partner": "No",
    "Dependents": "No",
    "tenure": 2,
    "PhoneService": "Yes",
    "MultipleLines": "No",
    "InternetService": "Fiber optic",
    "OnlineSecurity": "No",
    "OnlineBackup": "No",
    "DeviceProtection": "No",
    "TechSupport": "No",
    "StreamingTV": "Yes",
    "StreamingMovies": "Yes",
    "Contract": "Month-to-month",
    "PaperlessBilling": "Yes",
    "PaymentMethod": "Electronic check",
    "MonthlyCharges": 95.0,
    "TotalCharges": 190.0
}

df = pd.DataFrame([customer])
df = pd.get_dummies(df, drop_first=True, dtype=int)
df = df.reindex(columns=feature_columns, fill_value=0)

prediction = model.predict(df)[0]
probability = model.predict_proba(df)[0][1]

print("Prediction:", prediction)
print("Churn probability:", round(probability, 3))