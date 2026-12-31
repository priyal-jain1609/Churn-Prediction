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