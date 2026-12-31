from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, confusion_matrix

from preprocess import load_data

X_train, X_test, X_train_scaled, X_test_scaled, y_train, y_test, scaler = load_data()

tree = DecisionTreeClassifier(max_depth=5, random_state=42, class_weight="balanced")
tree.fit(X_train, y_train)
tree_pred = tree.predict(X_test)

print("Decision Tree")
print("Accuracy:", accuracy_score(y_test, tree_pred))
print("Precision:", precision_score(y_test, tree_pred))
print("Recall:", recall_score(y_test, tree_pred))
print(confusion_matrix(y_test, tree_pred))

forest = RandomForestClassifier(n_estimators=200, random_state=42, class_weight="balanced")
forest.fit(X_train, y_train)
forest_pred = forest.predict(X_test)

print("\nRandom Forest")
print("Accuracy:", accuracy_score(y_test, forest_pred))
print("Precision:", precision_score(y_test, forest_pred))
print("Recall:", recall_score(y_test, forest_pred))
print(confusion_matrix(y_test, forest_pred))

import pandas as pd

importance = pd.Series(forest.feature_importances_, index=X_train.columns)
print("\nTop features:")
print(importance.sort_values(ascending=False).head(8))