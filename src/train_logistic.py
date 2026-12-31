from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, precision_score, recall_score, confusion_matrix

from preprocess import load_data

X_train, X_test, X_train_scaled, X_test_scaled, y_train, y_test, scaler = load_data()

model = LogisticRegression(max_iter=1000)
model.fit(X_train_scaled, y_train)

y_pred = model.predict(X_test_scaled)

print("Accuracy:", accuracy_score(y_test, y_pred))
print("Precision:", precision_score(y_test, y_pred))
print("Recall:", recall_score(y_test, y_pred))
print(confusion_matrix(y_test, y_pred))

print("\nBalanced model:")
model2 = LogisticRegression(max_iter=1000, class_weight="balanced")
model2.fit(X_train_scaled, y_train)
y_pred2 = model2.predict(X_test_scaled)

print("Accuracy:", accuracy_score(y_test, y_pred2))
print("Precision:", precision_score(y_test, y_pred2))
print("Recall:", recall_score(y_test, y_pred2))
print(confusion_matrix(y_test, y_pred2))