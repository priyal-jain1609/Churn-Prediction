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


# Customer Churn Prediction

Predicting which telecom customers are likely to leave, so the company can act before they go.

## Problem

About 26.5% of customers in this dataset churned. Missing a customer who is about to leave costs more than a false alarm, so this project optimises *recall* instead of accuracy.

## Dataset

IBM Telco Customer Churn dataset: 7,043 customers, 21 columns.
Churn: 5,174 stayed, 1,869 left.

## Key findings

- Month-to-month contract churn: 42.7%. Two-year contract: 2.8%.
- Fiber optic internet churn: 41.9%. DSL: 19.0%.
- Electronic check payment churn: 45.3%.
- Customers who churned averaged 18 months tenure and 74.44 monthly charges.
  Customers who stayed averaged 37.6 months and 61.27.
- Tenure and churn correlation: -0.35. MonthlyCharges and churn: 0.19.

## Approach

1. Explored the data (src/explore.py).
2. Cleaned and encoded it (src/preprocess.py):
   - TotalCharges was stored as text with 11 blank values. Converted it to numeric and dropped those rows.
   - Dropped customerID, encoded churn as 0/1, one-hot encoded the other columns (30 features).
   - Split 80/20 with stratify=y, then fitted StandardScaler only on the training data to avoid data leakage.
3. Trained and compared models, scoring mainly by recall.

## Model results (test data)

| Model | Accuracy | Precision | Recall | Missed churners |
|---|---|---|---|---|
| Logistic Regression | 0.804 | 0.648 | 0.575 | 159 |
| Logistic Regression (balanced) | 0.726 | 0.491 | 0.797 | 76 |
| Decision Tree (balanced) | 0.706 | 0.469 | 0.783 | 81 |
| Random Forest (balanced) | 0.768 | 0.555 | 0.652 | 130 |
| *Random Forest (tuned)* | *0.724* | *0.488* | *0.824* | *66* |

Tuning used GridSearchCV with cv=5 and scoring="recall" over n_estimators, max_depth and min_samples_leaf.
Best settings: n_estimators=100, max_depth=5, min_samples_leaf=1.

The tuned Random Forest is the final model because it has the best recall and misses only 66 churners.

Top features: TotalCharges, tenure, MonthlyCharges, Contract_Two year, InternetService_Fiber optic, PaymentMethod_Electronic check.

## How to run

powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
python src\train_final.py
python src\predict.py


`train_final.py` trains the final model and saves it to `models/churn_model.pkl`.
`predict.py` loads the saved model and predicts churn probability for a new customer.
Example output: prediction 1, churn probability 0.672 for a high-risk customer.

## Tech used

Python, pandas, NumPy, scikit-learn, joblib
