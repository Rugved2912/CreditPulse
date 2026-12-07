# 🏦 Loan Default Risk Screener

A machine-learning project that estimates how risky a loan application is and flags the ones that should be reviewed by a person. It includes a full training workflow (cleaning, EDA, model comparison, tuning) and a **Streamlit web app** for scoring a single applicant or a whole CSV file.

> **Live demo:** _add your Streamlit link here after deployment_

> **Note:** This is a decision-support tool built for learning. It ranks applicants by relative risk. It is not meant to approve or reject real loans.

---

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

## The most important finding: data leakage

Early models scored almost 100%, which was a warning sign rather than good news. Checking missing values and repeated filled-in values by loan outcome showed that three columns were effectively empty for defaulted loans and had been filled with a constant:

| Column | Share of rows holding the filled-in value (repaid / defaulted) |
|---|---|
| `rate_of_interest` | 12.9% / 99.2% |
| `Interest_rate_spread` | 0.0% / 100.0% |
| `Upfront_charges` | 2.8% / 99.3% |

These values are only known after the lending outcome, so a model using them would be useless in practice. They were **removed**. The same check showed `LTV` and `dtir1` were *not* affected, so they were **kept** as legitimate predictors.

## Features

- **Numeric:** income, property value, loan amount, credit score, LTV, debt-to-income ratio (`dtir1`)
- **Engineered:** `loan_to_income` (loan amount ÷ income)
- **Categorical:** negative amortization, region, occupancy type, credit worthiness, loan purpose, business/commercial
- No age, gender or ethnicity columns are used.

Permutation importance shows the model relies mostly on `dtir1`, `LTV` and `loan_to_income`.

## Project structure

```
├── app.py                      # Streamlit web app
├── requirements.txt            # Pinned dependencies
├── data/                       # Cleaned data and feature configuration
├── models/
│   ├── loan_model_v2.joblib    # Trained pipeline + decision threshold
│   └── model_meta_v2.json      # Category values, ranges and metrics used by the app
└── notebooks/                  # Data cleaning, EDA and model training
```

_Adjust the tree above to match your folder layout._

## Run it locally

```bash
git clone https://github.com/YOUR-USERNAME/loan-default-risk-screener.git
cd loan-default-risk-screener
pip install -r requirements.txt
streamlit run app.py
```

Then open the address printed in the terminal (usually `http://localhost:8501`).

The app has three tabs: score a **single applicant**, score a **CSV file** in bulk and download the results, and an **About the model** page with performance and feature importance.

## Limitations

- The score is a **relative risk ranking**, not a literal probability of default (class weighting inflates raw probabilities).
- Performance is moderate (ROC-AUC ≈ 0.78), so many flagged applicants are false alarms. It should support, not replace, human review.
- `Credit_Score` carried almost no signal in this dataset, which is unusual compared with real-world lending data.
- The target is loan *default*, so this is credit-risk screening rather than fraud detection in the strict sense.
- Trained on a single historical dataset and not validated on new, external data.

## Tech stack

Python · pandas · scikit-learn · Streamlit · joblib

## Author

**Rugved Deshwant**, Computer Engineering student. _Add your college name and a contact or LinkedIn link if you like._