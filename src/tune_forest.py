from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import GridSearchCV
from sklearn.metrics import accuracy_score, precision_score, recall_score, confusion_matrix

from preprocess import load_data

X_train, X_test, X_train_scaled, X_test_scaled, y_train, y_test, scaler = load_data()

param_grid = {
    "n_estimators": [100, 200],
    "max_depth": [None, 5, 10],
    "min_samples_leaf": [1, 5]
}

grid = GridSearchCV(
    RandomForestClassifier(random_state=42, class_weight="balanced"),
    param_grid,
    cv=5,
    scoring="recall"
)
grid.fit(X_train, y_train)

print("Best settings:", grid.best_params_)
print("Best recall (train):", grid.best_score_)

best_model = grid.best_estimator_
y_pred = best_model.predict(X_test)

print("\nTest result:")
print("Accuracy:", accuracy_score(y_test, y_pred))
print("Precision:", precision_score(y_test, y_pred))
print("Recall:", recall_score(y_test, y_pred))
print(confusion_matrix(y_test, y_pred))