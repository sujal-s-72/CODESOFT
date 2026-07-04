# Credit Card Fraud Detection

Detects fraudulent credit card transactions using transaction metadata and classical machine learning classifiers.

## Overview
Credit card fraud detection is a classic imbalanced classification problem — fraudulent transactions are rare compared to legitimate ones, but missing them is costly. This project builds a model that flags suspicious transactions based on amount, merchant category, transaction time, and customer demographics.

## Dataset
[Credit Card Transactions Fraud Detection Dataset](https://www.kaggle.com/datasets/kartik2112/fraud-detection)

- File used: `fraudTrain.csv`
- Simulated transaction data with a binary `is_fraud` target (0 = legitimate, 1 = fraud)

## Tools & Techniques
- **Feature engineering:** transaction hour, day of week, customer age (derived from date of birth and transaction timestamp)
- **Classifiers:** Logistic Regression, Decision Tree, Random Forest (all with `class_weight='balanced'` to handle imbalance)
- **Libraries:** pandas, scikit-learn, matplotlib, seaborn

## Methodology
1. Load transaction data and check for missing values
2. Engineer time-based features (hour, day of week) and customer age
3. Explore class imbalance, transaction amount patterns, and category-level fraud rates (EDA)
4. Encode categorical features and scale numeric features where needed
5. Split into train/test sets (stratified, due to imbalance)
6. Train and compare three classifiers
7. Evaluate using precision, recall, F1-score, and ROC-AUC (accuracy alone is misleading on imbalanced data)
8. Select the best model by F1-score and visualize its confusion matrix and ROC curve
9. Wrap the model in a prediction function for new transactions

## Summary of Findings
- The dataset is heavily imbalanced — fraudulent transactions make up a small fraction of total transactions.
- Fraud tends to cluster around certain transaction amounts, merchant categories, and times of day — see the EDA section for specific patterns.
- Precision/recall tradeoffs across models are detailed in the notebook; the best model is selected by F1-score rather than raw accuracy, since accuracy is not a reliable metric on imbalanced classes.

## Report Screenshot
*(Add a screenshot of your notebook's output — e.g. the ROC curve comparison or confusion matrix — here once you've run it with the real dataset.)*

## Notebook
[fraud_detection.ipynb](./fraud_detection.ipynb)

## How to Run
1. Download `fraudTrain.csv` from the Kaggle link above.
2. Open `fraud_detection.ipynb` in Google Colab.
3. Upload `fraudTrain.csv` to the Colab session (folder icon → upload). Note: this file is large (150MB+), so the upload may take a few minutes.
4. Run all cells top to bottom.
