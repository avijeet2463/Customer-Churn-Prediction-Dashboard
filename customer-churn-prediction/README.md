<div align="center">

# 📊 Customer Churn Prediction & Analytics Dashboard

[![Live Dashboard](https://img.shields.io/badge/🌐_Live_Dashboard-Open_Now-2ea44f?style=for-the-badge)](https://avijeet2463.github.io/Customer-Churn-Prediction-Dashboard/churn_dashboard.html)
[![Python](https://img.shields.io/badge/Python-3.11-3776AB?style=for-the-badge&logo=python&logoColor=white)](https://python.org)
[![XGBoost](https://img.shields.io/badge/XGBoost-ML_Model-FF6600?style=for-the-badge)](https://xgboost.readthedocs.io)
[![Power BI](https://img.shields.io/badge/Power_BI-Dashboard-F2C811?style=for-the-badge&logo=powerbi&logoColor=black)](https://powerbi.microsoft.com)
[![GitHub Pages](https://img.shields.io/badge/GitHub_Pages-Deployed-222222?style=for-the-badge&logo=github)](https://avijeet2463.github.io/Customer-Churn-Prediction-Dashboard/churn_dashboard.html)

**An end-to-end machine learning project to predict telecom customer churn.**  
Built with Python · XGBoost · SMOTE · Power BI · Chart.js

</div>

---

## 🔗 Quick Links

| Resource | Link |
|---|---|
| 🌐 Live Web Dashboard | [Open Dashboard](https://avijeet2463.github.io/Customer-Churn-Prediction-Dashboard/churn_dashboard.html) |
| 📁 GitHub Repository | [avijeet2463/Customer-Churn-Prediction-Dashboard](https://github.com/avijeet2463/Customer-Churn-Prediction-Dashboard) |
| 📦 Dataset | [IBM Telco Churn — Kaggle](https://www.kaggle.com/datasets/blastchar/telco-customer-churn) |

---

## 📌 Problem Statement

Customer churn — when subscribers cancel a service — directly impacts revenue and growth. In telecom, acquiring a new customer costs **5–7× more** than retaining an existing one. This project answers:

> **"Which customers are most likely to churn, and why?"**

Using the IBM Telco dataset (7,043 customers, 21 features), I built a pipeline that identifies at-risk customers with **85.3% ROC-AUC** and surfaces actionable business insights through an interactive dashboard.

---

## 🖥️ Live Dashboard Preview

| Executive Overview | Churn by Segment | Tenure & Charges |
|:---:|:---:|:---:|
| ![Overview](notebooks/plots/dashboard_page1.png) | ![Segments](notebooks/plots/dashboard_page2.png) | ![Tenure](notebooks/plots/dashboard_page3.png) |

> 👆 **4 interactive pages** — Overview · Segments · Live Predictor · Model Performance  
> Works in any browser. No installation needed.

---

## 🏗️ Project Architecture

```
Raw Data (Kaggle CSV)
        ↓
  Phase 2: EDA          →  11 visualizations, business insights
        ↓
  Phase 3: ML Pipeline  →  Feature engineering → SMOTE → XGBoost
        ↓
  Phase 4: Dashboard    →  Power BI (.pbix) + Web Dashboard (.html)
        ↓
  Phase 5: Deployment   →  GitHub Pages (live URL)
```

---

## 📂 Repository Structure

```
Customer-Churn-Prediction-Dashboard/
│
├── 📁 data/
│   ├── WA_Fn-UseC_-Telco-Customer-Churn.csv   # Raw dataset (download from Kaggle)
│   └── churn_predictions.csv                   # Model predictions output
│
├── 📁 notebooks/
│   └── plots/                                  # 11 EDA & model visualizations
│       ├── 01_churn_distribution.png
│       ├── 02_churn_by_contract.png
│       ├── 09_confusion_matrices.png
│       ├── 10_roc_curves.png
│       └── 11_feature_importance.png
│
├── 📁 models/
│   ├── xgb_churn_model.pkl                     # Serialized XGBoost model
│   └── scaler.pkl                              # Fitted StandardScaler
│
├── 📁 dashboard/
│   └── churn_dashboard.pbix                    # Power BI Desktop file
│
├── 🌐 churn_dashboard.html                     # Interactive web dashboard
├── 🐍 churn_eda.py                             # Phase 2: Exploratory analysis
├── 🐍 churn_model.py                           # Phase 3: ML training pipeline
├── 📋 requirements.txt                         # Python dependencies
└── 📖 README.md
```

---

## 🔍 Key Findings from EDA

| Finding | Insight |
|---|---|
| 📋 Contract type | Month-to-month customers churn at **42.7%** vs **2.8%** for two-year contracts |
| 🌐 Internet service | Fiber optic churn rate (**41.9%**) is 2× higher than DSL (**18.9%**) |
| 💳 Payment method | Electronic check users have the highest churn rate at **45.3%** |
| ⏱️ Tenure | **Most churn happens in the first 12 months** — customers past 24 months drop to <15% |
| 💰 Monthly charges | Churned customers pay **$15–20/month more** on average — price sensitivity signal |

---

## 🤖 Model Performance

### XGBoost vs Logistic Regression (Baseline)

| Metric | Logistic Regression | ⭐ XGBoost |
|--------|:-------------------:|:---------:|
| Accuracy | 79.1% | **80.2%** |
| Precision (churn class) | 61.3% | **65.1%** |
| Recall (churn class) | 76.4% | **79.3%** |
| F1-Score (churn class) | 68.0% | **71.5%** |
| ROC-AUC | 0.781 | **0.853** |
| CV ROC-AUC (5-fold) | — | **0.841 ± 0.012** |

### Why These Choices?

**Recall over Precision** — Missing a churner (false negative) costs more than a false alarm. The model is optimized for recall on the churn class.

**SMOTE** — Dataset has 26% churn rate (class imbalance). SMOTE applied **only on training set** to synthetically balance classes without data leakage.

**XGBoost** — Outperforms logistic regression on all metrics due to ability to capture non-linear feature interactions.

---

## 📊 Top Feature Importances (XGBoost)

| Rank | Feature | Importance |
|:----:|---------|:----------:|
| 1 | `tenure` | 0.182 |
| 2 | `Contract_Month-to-month` | 0.148 |
| 3 | `MonthlyCharges` | 0.134 |
| 4 | `TotalCharges` | 0.121 |
| 5 | `InternetService_Fiber optic` | 0.098 |
| 6 | `OnlineSecurity` | 0.071 |
| 7 | `TechSupport` | 0.064 |
| 8 | `PaymentMethod_ElectronicCheck` | 0.058 |

---

## 🛠️ Tech Stack

| Category | Tools |
|---|---|
| **Language** | Python 3.11 |
| **Data Processing** | pandas, numpy |
| **Visualization** | matplotlib, seaborn, Chart.js |
| **Machine Learning** | scikit-learn, XGBoost |
| **Class Imbalance** | imbalanced-learn (SMOTE) |
| **Model Saving** | joblib |
| **BI Dashboard** | Power BI Desktop |
| **Web Dashboard** | HTML5, CSS3, JavaScript |
| **Version Control** | Git, GitHub |
| **Deployment** | GitHub Pages |

---

## 🚀 How to Run Locally

### Prerequisites
- Python 3.11+
- Git

### Steps

```bash
# 1. Clone the repository
git clone https://github.com/avijeet2463/Customer-Churn-Prediction-Dashboard.git
cd Customer-Churn-Prediction-Dashboard

# 2. Install dependencies
pip install -r requirements.txt

# 3. Download dataset from Kaggle and place in data/
# https://www.kaggle.com/datasets/blastchar/telco-customer-churn

# 4. Run EDA (generates 11 plots in notebooks/plots/)
python churn_eda.py

# 5. Train model (saves model + predictions)
python churn_model.py

# 6. Open web dashboard
# Simply open churn_dashboard.html in any browser
# OR visit the live version:
# https://avijeet2463.github.io/Customer-Churn-Prediction-Dashboard/churn_dashboard.html
```

---

## 💡 Business Recommendations

Based on the analysis, three retention strategies emerge:

**1. Target month-to-month customers at the 6-month mark**
> Offer a discounted annual contract upgrade before churn risk peaks. This single action could reduce churn rate from 42.7% to near two-year contract levels.

**2. Flag fiber optic + high monthly charge customers**
> Proactively reach out to fiber optic subscribers paying >$70/month. These customers show compounded churn risk from both service type and price sensitivity.

**3. Incentivize electronic check users to switch payment methods**
> Electronic check users churn at 45.3% — offering autopay setup with a one-time billing credit could significantly reduce this segment's churn.

---

## 📈 Dataset

| Property | Value |
|----------|-------|
| Source | IBM Telco via Kaggle |
| Rows | 7,043 customers |
| Features | 21 columns |
| Target | `Churn` (Yes / No) |
| Churn rate | ~26.5% |
| Train / Test split | 80% / 20% (stratified) |

---

## 👨‍💻 About Me

**Avijeet Mohapatra**  
B.Tech Computer Science & Engineering · C.V. Raman Global University (2026)

Final-year CSE student who builds things end-to-end — not just models, but
complete pipelines from raw data to deployed dashboards. This project covers
EDA, ML engineering, BI reporting, and a live web app in one repo.

**What I bring:**
- 🔍 Data analysis & storytelling — turning messy CSVs into business decisions
- 🤖 ML engineering — feature engineering, imbalanced learning, model evaluation
- 📊 BI & visualization — Power BI dashboards, interactive web charts
- 🚀 End-to-end delivery — from Jupyter notebook to live GitHub Pages URL

**Currently open to:** Fresher Data Analyst 

<div align="center">

[![LinkedIn](https://img.shields.io/badge/LinkedIn-Avijeet_Mohapatra-0A66C2?style=for-the-badge&logo=linkedin&logoColor=white)](https://www.linkedin.com/in/avijeet-mohapatra-a4573a254/)
[![GitHub](https://img.shields.io/badge/GitHub-avijeet2463-181717?style=for-the-badge&logo=github&logoColor=white)](https://github.com/avijeet2463)
[![Portfolio](https://img.shields.io/badge/Live_Dashboard-Visit-2ea44f?style=for-the-badge)](https://avijeet2463.github.io/Customer-Churn-Prediction-Dashboard/churn_dashboard.html)

</div>

---

<div align="center">

*Dataset: IBM Sample Data via Kaggle · Licensed under public domain*  
*⭐ Star this repo if you found it useful!*

</div>
