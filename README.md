# Telco Customer Churn Analysis

Why do customers leave a telecom company, and can we predict who will leave next?

This project analyzes **7,043 customers** of a telecom provider (IBM Telco Customer Churn dataset), finds the patterns behind churn, and trains machine learning models that flag customers at risk so the business can act before they leave.

## Key findings

**26.5% of customers churned.** The risk is very uneven across segments:

| Pattern | Churn rate |
|---|---|
| Month-to-month contract vs two-year contract | **42.7%** vs **2.8%** |
| Customers in their first year vs 4+ years | **47.4%** vs **9.5%** |
| Electronic check vs automatic credit card payment | **45.3%** vs **15.2%** |
| Fiber optic internet vs DSL | **41.9%** vs **19.0%** |
| Internet users with 1 add-on vs 6 add-ons | **45.8%** vs **5.3%** |

- Churned customers pay more: median **$79.65/month** vs **$64.43** for those who stayed.
- **High-risk segment:** new (≤12 months), month-to-month customers paying by electronic check are **13.5% of the base but churn at 63.1%**, more than twice the average.

![Churn by contract](reports/figures/churn_by_contract.png)
![Churn by tenure](reports/figures/churn_by_tenure_curve.png)

## Prediction model

| Model | ROC-AUC | Recall (churners caught) |
|---|---|---|
| Logistic Regression (balanced) | 0.842 | **79%** |
| Gradient Boosting | 0.843 | 51% |

Both models rank customers equally well (AUC ≈ 0.84). Logistic Regression with class balancing catches **79% of churners**, which matters more for a retention campaign, where missing a leaving customer costs more than contacting one who would have stayed.

The top churn drivers (permutation importance) are **contract type, tenure, and internet service type**.

![Feature importance](reports/figures/feature_importance.png)

## Business recommendations

1. **Move month-to-month customers to annual contracts** with a discount or bonus; two-year customers almost never leave.
2. **Focus onboarding on the first 12 months**, when churn is highest.
3. **Encourage automatic payments** instead of electronic checks.
4. **Investigate fiber optic satisfaction** (price and service quality), since these customers churn twice as often as DSL users.
5. **Bundle add-ons such as Tech Support and Online Security**; customers using more services stay longer.

## Project structure

```
telco_churn_analysis/
├── main.py              # runs the whole pipeline
├── src/
│   ├── config.py        # paths and settings
│   ├── data.py          # download, quality checks, cleaning
│   ├── analysis.py      # churn patterns by segment + charts
│   └── model.py         # model training, evaluation, feature importance
├── tests/               # unit tests (pytest)
├── reports/
│   ├── figures/         # generated charts
│   ├── model_metrics.json
│   └── summary.json
└── data/                # created on first run (not in git)
```

## How to run

```bash
pip install -r requirements.txt
python main.py        # downloads the data automatically on first run
python -m pytest      # run the tests
```

## Tech stack

Python, Pandas, scikit-learn, Matplotlib, pytest

## Data

[IBM Telco Customer Churn](https://github.com/IBM/telco-customer-churn-on-icp4d) sample dataset (also available on Kaggle). Each row is a customer with demographics, services, account details, and whether they left in the last month.

**Data cleaning notes:** `TotalCharges` was stored as text with 11 blank values; these belonged to brand-new customers (tenure = 0) and were set to 0. Values like "No internet service" were merged into "No".
