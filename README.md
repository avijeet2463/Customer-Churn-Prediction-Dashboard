# Customer Churn Prediction & Analytics Dashboard

> End-to-end data analytics project: EDA → Machine Learning → Power BI Dashboard  
> **Stack:** Python · XGBoost · SMOTE · Power BI · SQL · scikit-learn

---

## Overview

Customer churn — when customers stop using a service — is one of the costliest problems in telecom, banking, and SaaS. Acquiring a new customer costs 5–7× more than retaining an existing one.

This project builds a complete churn analytics pipeline on the IBM Telco dataset:
- Identifies the key drivers of churn through exploratory data analysis
- Predicts which customers are at risk using an XGBoost classification model
- Visualizes churn patterns and model output in an interactive Power BI dashboard

---

## Dashboard Preview

| Executive Overview | Churn by Segment | Tenure & Charges |
|---|---|---|
| *(screenshot)* | *(screenshot)* | *(screenshot)* |

> *Export screenshots from Power BI and replace the placeholders above*

---

## Key Findings

- **Month-to-month contracts** have a ~42% churn rate vs ~3% for two-year contracts
- **Fiber optic internet** customers churn at nearly 2× the rate of DSL customers
- **Electronic check** is the highest-churn payment method (~45%)
- **Most churn happens in the first 12 months** — customers who stay past 24 months are far more likely to be retained
- Churned customers pay an average **$15–20/month more** than retained customers, suggesting price sensitivity

---

## Model Results

| Metric | Logistic Regression | XGBoost |
|--------|-------------------|---------|
| Accuracy | — | — |
| Precision (churn) | — | — |
| Recall (churn) | — | — |
| F1-score (churn) | — | — |
| ROC-AUC | — | — |
| CV ROC-AUC (5-fold) | — | — |

> *Run `churn_model.py` and fill in your actual numbers from the printed summary*

**Why recall matters here:** A false negative (predicting a customer stays when they actually churn) is more costly than a false positive. The model is optimized for recall on the churn class.

**SMOTE:** The dataset has ~26% churn rate (class imbalance). SMOTE was applied exclusively on the training set to synthetically balance classes without leaking test data.

---

## Top Churn Predictors (XGBoost Feature Importance)

1. `tenure` — shorter tenure = much higher churn risk
2. `Contract_Month-to-month` — strongest categorical predictor
3. `MonthlyCharges` — higher charges correlate with churn
4. `TotalCharges` — proxy for customer lifetime value
5. `InternetService_Fiber optic` — high-churn service tier

*(Update with your actual top-5 from the printed output)*

---

## Project Structure

```
churn-prediction/
│
├── data/
│   ├── WA_Fn-UseC_-Telco-Customer-Churn.csv   # Raw dataset (Kaggle)
│   └── churn_predictions.csv                   # Model output for Power BI
│
├── notebooks/
│   ├── 01_eda.ipynb                            # Exploratory analysis
│   └── plots/                                  # Saved EDA & model plots
│       ├── 01_churn_distribution.png
│       ├── 02_churn_by_contract.png
│       ├── ...
│       └── 11_feature_importance.png
│
├── models/
│   ├── xgb_churn_model.pkl                     # Trained XGBoost model
│   └── scaler.pkl                              # Fitted StandardScaler
│
├── dashboard/
│   └── churn_dashboard.pbix                    # Power BI report file
│
├── churn_eda.py                                # Phase 2: EDA script
├── churn_model.py                              # Phase 3: ML pipeline
├── requirements.txt
└── README.md
```

---

## How to Run

### 1. Clone the repo
```bash
git clone https://github.com/<your-username>/churn-prediction.git
cd churn-prediction
```

### 2. Install dependencies
```bash
pip install -r requirements.txt
```

### 3. Download the dataset
Get the IBM Telco Customer Churn dataset from [Kaggle](https://www.kaggle.com/datasets/blastchar/telco-customer-churn) and place it in `data/`.

### 4. Run EDA
```bash
python churn_eda.py
```
Outputs 8 plots to `notebooks/plots/`

### 5. Run ML pipeline
```bash
python churn_model.py
```
Outputs trained model, scaler, and `data/churn_predictions.csv`

### 6. Open Power BI dashboard
Open `dashboard/churn_dashboard.pbix` in Power BI Desktop. Refresh the data source to point to your local `data/` folder.

---

## Dataset

**Source:** [IBM Telco Customer Churn — Kaggle](https://www.kaggle.com/datasets/blastchar/telco-customer-churn)

| Property | Value |
|----------|-------|
| Rows | 7,043 customers |
| Columns | 21 features |
| Target | `Churn` (Yes / No) |
| Churn rate | ~26% |

Features include: contract type, internet service, payment method, tenure, monthly charges, add-on services (streaming, security, backup), and demographics.

---

## Tech Stack

| Tool | Purpose |
|------|---------|
| Python 3.x | Core language |
| pandas, numpy | Data manipulation |
| matplotlib, seaborn | EDA visualizations |
| scikit-learn | Preprocessing, Logistic Regression, metrics |
| XGBoost | Main classification model |
| imbalanced-learn (SMOTE) | Class imbalance handling |
| joblib | Model serialization |
| Power BI Desktop | Interactive dashboard |
| Git + GitHub | Version control |

---

## Requirements

```
pandas
numpy
matplotlib
seaborn
scikit-learn
xgboost
imbalanced-learn
joblib
jupyter
```

Install with:
```bash
pip install pandas numpy matplotlib seaborn scikit-learn xgboost imbalanced-learn joblib jupyter
```

---

## Business Recommendations

Based on the analysis, three retention strategies emerge:

1. **Target month-to-month customers at 6-month mark** — offer discounted annual contract upgrade before churn risk peaks
2. **Flag fiber optic + high monthly charge customers** — proactive outreach from retention team for accounts >$70/month
3. **Electronic check users are highest risk** — incentivize autopay setup with a billing credit

---

## Author

**Avijeet** — B.Tech CSE, C.V. Raman Global University (2026)  
Data Analyst | ML Engineer | AI Engineer

[LinkedIn](https://www.linkedin.com/in/avijeet-mohapatra-a4573a254/) · [GitHub](https://github.com/avijeet2463)

---

*Dataset credit: IBM Sample Data via Kaggle (public domain)*
