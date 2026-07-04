# Bank Customer Churn Prediction

Predicts whether a bank customer will churn (leave the bank) based on demographics, account details, and engagement behavior.

## Overview
Customer churn is costly for subscription-based and account-based businesses — retaining an existing customer is generally cheaper than acquiring a new one. This project builds a model that identifies customers at high risk of leaving, using their credit score, account balance, activity level, and demographic profile.

## Dataset
[Bank Customer Churn Prediction](https://www.kaggle.com/datasets/shantanudhakadd/bank-customer-churn-prediction)

- File used: `Churn_Modelling.csv`
- Binary `Exited` target (0 = retained, 1 = churned)

## Tools & Techniques
- **Preprocessing:** one-hot encoding (Geography), label encoding (Gender), feature scaling
- **Classifiers:** Logistic Regression, Random Forest, Gradient Boosting (all with class imbalance handling)
- **Libraries:** pandas, scikit-learn, matplotlib, seaborn

## Methodology
1. Load customer data and drop non-predictive identifier columns (RowNumber, CustomerId, Surname)
2. Explore churn distribution across geography, gender, age, and balance (EDA)
3. Encode categorical variables and scale numeric features
4. Split into train/test sets (stratified)
5. Train and compare three classifiers
6. Evaluate using precision, recall, F1-score, and ROC-AUC
7. Select the best model and examine feature importance to see which factors drive churn most
8. Wrap the model in a prediction function for new customer profiles

## Summary of Findings
- Churn rates vary by geography and customer activity level — see the EDA charts for the specific breakdown.
- Older customers and those with lower account activity show different churn patterns compared to younger, more active customers.
- Feature importance from the best tree-based model highlights which factors (e.g. age, balance, activity status) most influence churn — see the notebook's feature importance chart for the ranked list.

## Report Screenshot
*(Add a screenshot of your notebook's output — e.g. the feature importance chart or confusion matrix — here once you've run it with the real dataset.)*

## Notebook
[churn_prediction.ipynb](./churn_prediction.ipynb)

## How to Run
1. Download `Churn_Modelling.csv` from the Kaggle link above.
2. Open `churn_prediction.ipynb` in Google Colab.
3. Upload `Churn_Modelling.csv` to the Colab session (folder icon → upload).
4. Run all cells top to bottom.
