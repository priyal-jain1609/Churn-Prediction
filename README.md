# Customer Churn Prediction

Predicting whether a telecom customer will leave, using the IBM Telco Customer Churn dataset (7,043 customers, 21 columns).

## Problem
Churn prediction is supervised classification: past customer data has labels showing who left and who stayed.

## Status
Work in progress.

## Findings so far
- Churn rate is about 26.5% (1,869 of 7,043 customers).
- Month-to-month contract: 42.7% churn. Two-year contract: 2.8% churn.
- Fiber optic customers churn more (41.9%) than DSL (19%).
- Electronic check payment: 45.3% churn, the highest.
- Customers who churn have lower tenure (18 months average) and higher monthly charges (74.44 average).
- TotalCharges was stored as text with 11 blank values.

## First model: Logistic Regression
- Normal model: accuracy 0.804, precision 0.648, recall 0.575
- Balanced model (class_weight="balanced"): accuracy 0.726, precision 0.491, recall 0.797
- Recall matters more in churn, because missing a customer who leaves costs more than a false alarm.

## Decision Tree and Random Forest
- Decision Tree (balanced): accuracy 0.706, precision 0.469, recall 0.783
- Random Forest (balanced, 200 trees): accuracy 0.768, precision 0.555, recall 0.652
- Top features: TotalCharges, tenure, MonthlyCharges, Contract_Two year, InternetService_Fiber optic, PaymentMethod_Electronic check
- Logistic Regression balanced still has the best recall (0.797).

## Tuning with GridSearchCV
- Searched n_estimators, max_depth and min_samples_leaf with cv=5, scoring by recall.
- Best settings: max_depth=5, min_samples_leaf=1, n_estimators=100
- Tuned Random Forest: accuracy 0.724, precision 0.488, recall 0.824
- This is the final model, because it has the best recall and misses only 66 churners.