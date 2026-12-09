# 🏦 Loan Default Risk Screener

A machine-learning project that estimates how risky a loan application is and flags the ones that should be reviewed by a person. It includes a full training workflow (EDA, model comparison, tuning) and a **Streamlit web app** for scoring a single applicant or a whole CSV file.

> **🔗 Live demo:** [loan-riskscreener.streamlit.app](https://loan-riskscreener.streamlit.app)

> **Note:** This is a decision-support tool built for learning. It ranks applicants by relative risk. It is not meant to approve or reject real loans.

---

## Why this project

Lenders review large numbers of applications, and every default is costly. The hard part is deciding which applications deserve a closer human look. This project ranks applicants by risk so that reviewers can spend their time where it matters most, while a person still makes the final decision.

## Results

Evaluated once on a held-out test set (26,702 loans, 16.1% of which defaulted):

| Metric | Score | What it means |
|---|---|---|
| ROC-AUC | **0.781** | A random defaulter is ranked above a random good loan 78% of the time (0.5 = coin flip) |
| PR-AUC | **0.553** | About 3.4× better than the no-skill baseline of 0.161 (the default rate) |
| Recall | **0.726** | Catches about 73% of real defaulters |
| Precision | **0.301** | About 3 in 10 flagged loans really default (random flagging would give 1.6 in 10) |

The decision threshold was tuned to favour recall (F2 score), because missing a defaulter costs more than checking a good applicant. The trade-off is more false alarms.

## How the model was chosen

Four models were compared with 5-fold cross-validation on the training data. The test set was not used for any decision.

| Model | ROC-AUC | PR-AUC |
|---|---|---|
| Logistic Regression | 0.684 | 0.341 |
| Decision Tree | 0.735 | 0.471 |
| Random Forest | 0.774 | 0.515 |
| **Gradient Boosting** (selected) | **0.780** | **0.545** |

PR-AUC was the main metric because only 16% of loans default; ROC-AUC alone can look good on imbalanced data. The selected model was then tuned with randomised search and wrapped in a single scikit-learn `Pipeline` (imputation, scaling, one-hot encoding, model), so that cross-validation is free of leakage and the saved model accepts raw inputs.

## Avoiding data leakage

A model should only use information a lender actually has **at application time**. Checking the raw data showed that three columns were almost entirely empty for defaulted loans and had been filled with a single constant, so their values would reveal the outcome:

| Column | Share of rows holding the filled-in value (repaid / defaulted) |
|---|---|
| `rate_of_interest` | 12.9% / 99.2% |
| `Interest_rate_spread` | 0.0% / 100.0% |
| `Upfront_charges` | 2.8% / 99.3% |

These columns are only finalised after the lending decision, so a model using them would look impressive and be useless in practice. They were **excluded**. The same check showed `LTV` and `dtir1` were *not* affected, so they were **kept** as legitimate predictors.

## Features

- **Numeric:** income, property value, loan amount, credit score, LTV, debt-to-income ratio (`dtir1`)
- **Engineered:** `loan_to_income` (loan amount ÷ income)
- **Categorical:** negative amortization, region, occupancy type, credit worthiness, loan purpose, business/commercial
- No age, gender or ethnicity columns are used.

Permutation importance shows the model relies mostly on `dtir1`, `LTV` and `loan_to_income`.

## Project structure

```
├── README.md
├── requirements.txt              # Pinned dependencies
└── notebook/
    ├── app.py                    # Streamlit web app
    ├── 01_eda.ipynb              # Exploratory data analysis
    ├── 02_model_training.ipynb   # Model comparison, tuning and export
    ├── data/
    │   ├── raw.csv               # Original dataset
    │   ├── clean.parquet         # Cleaned data
    │   └── features.json         # Feature configuration
    └── models/
        ├── loan_model_v2.joblib  # Trained pipeline + decision threshold
        └── model_meta_v2.json    # Category values, ranges and metrics used by the app
```

## Using the app

The app has three tabs: score a **single applicant**, score a **CSV file** in bulk and download the results, and an **About the model** page with performance and feature importance.

## Run it locally (optional)

The app is already hosted at the link above. To run your own copy:

```bash
git clone https://github.com/Rugved2912/CreditPulse.git
cd CreditPulse
pip install -r requirements.txt
streamlit run notebook/app.py
```

Use the package versions pinned in `requirements.txt`: the saved model must be loaded with the same scikit-learn version that trained it.

## Limitations

- The score is a **relative risk ranking**, not a literal probability of default (class weighting inflates raw probabilities).
- Performance is moderate (ROC-AUC ≈ 0.78), so many flagged applicants are false alarms. It should support, not replace, human review.
- `Credit_Score` carried almost no signal in this dataset, which is unusual compared with real-world lending data.
- The target is loan *default*, so this is credit-risk screening rather than fraud detection in the strict sense.
- Trained on a single historical dataset and not validated on new, external data.

## Tech stack

Python · pandas · scikit-learn · Streamlit · joblib

## Author

**Rugved Deshwant**, Computer Engineering student. Marathwada Mitramandal College of Engineering. 
