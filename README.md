# Predictive Credit Scoring & Default Classification

An end-to-end machine learning pipeline built on **75,000 imbalanced banking records** to predict borrower default risk using **Python, Scikit-learn, SMOTE, and XGBoost**.

## Business Problem
In retail banking, loan defaults are a minority event (~27.6% of borrowers in this dataset), which causes standard classifiers to miss high-risk applicants. Missing a defaulter (False Negative) is significantly more expensive for a lender than flagging a borderline applicant for manual review (False Positive). The goal of this project is to build a leak-free, tuned classification pipeline that maximizes **ROC-AUC** and **Default Recall/F1-Score**.

## Methodology
1. **Data Generation & Profiling:** Simulated 75,000 borrower profiles across 10 realistic banking features (income, credit score, loan amount, tenure, interest rate, credit utilization, delinquencies, and existing debt) with a 72.4% Paid / 27.6% Default class distribution.
2. **Domain Feature Engineering:** Created 5 financial risk ratios—`loan_to_income`, `debt_to_income (DTI)`, `est_monthly_emi`, `emi_to_income`, and a composite `high_risk_flag`.
3. **Leak-Free Preprocessing:** Applied an 80/20 stratified train-test split (60,000 train / 15,000 test) *before* scaling and oversampling. Wrapped `StandardScaler` and `SMOTE` inside an `imblearn` Pipeline so synthetic sampling occurs strictly inside training folds.
4. **Model Comparison & Tuning:** Benchmarked a baseline **Logistic Regression** model against a **5-fold Stratified GridSearchCV XGBoost** classifier (`max_depth=4`, `learning_rate=0.05`, `n_estimators=150`).

## Results

| Model | ROC-AUC | F1-Score (Default) | Default Recall |
| :--- | :---: | :---: | :---: |
| Baseline Logistic Regression | 0.8647 | 0.6361 | — |
| **Tuned XGBoost + SMOTE** | **0.8703** | **0.6695** | **0.77** |

* **77% Default Recall:** Successfully identified 77% of all actual defaulters in the 15,000-row unseen test set (overall accuracy: 79%).
* **Business Trade-off:** Using SMOTE intentionally prioritized catching high-risk borrowers over raw precision (59%), reducing potential credit losses.

## Visuals

### ROC-AUC Comparison
![ROC-AUC Curve](roc_auc_comparison.png)

### Confusion Matrix
![Confusion Matrix](confusion_matrix.png)

### Top 10 Default Risk Drivers
![Feature Importance](feature_importance.png)

## Tech Stack
* **Language:** Python
* **Data & Visualization:** Pandas, NumPy, Matplotlib, Seaborn
* **Machine Learning:** Scikit-learn, XGBoost, Imbalanced-learn (SMOTE)

## How to Run
```bash
pip install -r requirements.txt
