import joblib
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score

from preprocess import load_data

X_train, X_test, X_train_scaled, X_test_scaled, y_train, y_test, scaler = load_data()

model = RandomForestClassifier(
    n_estimators=100,
    max_depth=5,
    min_samples_leaf=1,
    random_state=42,
    class_weight="balanced"
)
model.fit(X_train, y_train)

y_pred = model.predict(X_test)
print("Accuracy:", accuracy_score(y_test, y_pred))
print("Precision:", precision_score(y_test, y_pred))
print("Recall:", recall_score(y_test, y_pred))

joblib.dump(model, "models/churn_model.pkl")
joblib.dump(list(X_train.columns), "models/feature_columns.pkl")
print("Model saved")