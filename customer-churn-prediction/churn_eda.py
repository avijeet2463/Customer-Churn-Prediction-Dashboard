# ============================================================
# Customer Churn Prediction — Phase 2: Exploratory Data Analysis
# Dataset: IBM Telco Customer Churn (Kaggle)
# ============================================================

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.ticker as mtick
import seaborn as sns
import os

# ── Config ──────────────────────────────────────────────────
sns.set_theme(style="whitegrid", palette="muted")
plt.rcParams.update({"figure.dpi": 130, "figure.facecolor": "white"})
PLOTS_DIR = "notebooks/plots"
os.makedirs(PLOTS_DIR, exist_ok=True)

# ── 1. Load Data ─────────────────────────────────────────────
df = pd.read_csv("data/WA_Fn-UseC_-Telco-Customer-Churn.csv")

print("Shape:", df.shape)
print("\nColumn dtypes:\n", df.dtypes)
print("\nFirst 3 rows:\n", df.head(3))


# ── 2. Fix Known Data Issues ─────────────────────────────────
# TotalCharges is object due to blank strings — convert to numeric
df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")

# 11 rows have NaN TotalCharges (new customers with tenure=0) — drop them
print(f"\nMissing values before drop:\n{df.isnull().sum()[df.isnull().sum() > 0]}")
df.dropna(subset=["TotalCharges"], inplace=True)
df.reset_index(drop=True, inplace=True)
print(f"\nShape after cleaning: {df.shape}")

# Convert Churn to binary int for correlation analysis
df["Churn_Binary"] = (df["Churn"] == "Yes").astype(int)


# ── 3. Churn Distribution ────────────────────────────────────
churn_counts = df["Churn"].value_counts()
churn_pct = df["Churn"].value_counts(normalize=True) * 100

print(f"\nChurn Distribution:\n{churn_counts}")
print(f"\nChurn Rate: {churn_pct['Yes']:.1f}%  |  Retention Rate: {churn_pct['No']:.1f}%")

fig, ax = plt.subplots(figsize=(6, 4))
colors = ["#378ADD", "#E24B4A"]
bars = ax.bar(churn_counts.index, churn_counts.values, color=colors, width=0.45, edgecolor="none")
for bar, pct in zip(bars, churn_pct.values):
    ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 60,
            f"{pct:.1f}%", ha="center", va="bottom", fontsize=12, fontweight="bold")
ax.set_title("Churn Distribution (class imbalance: 26% churn)", fontsize=13)
ax.set_ylabel("Customer count")
ax.set_ylim(0, churn_counts.max() * 1.15)
ax.spines[["top", "right"]].set_visible(False)
plt.tight_layout()
plt.savefig(f"{PLOTS_DIR}/01_churn_distribution.png")
plt.show()
print("Business insight: ~26% churn rate — significant class imbalance. SMOTE will be applied in Phase 3.")


# ── 4. Churn by Contract Type ────────────────────────────────
contract_churn = df.groupby("Contract")["Churn_Binary"].mean() * 100

fig, ax = plt.subplots(figsize=(7, 4))
bars = ax.barh(contract_churn.index, contract_churn.values,
               color=["#E24B4A", "#EF9F27", "#378ADD"], edgecolor="none", height=0.5)
for bar in bars:
    ax.text(bar.get_width() + 0.5, bar.get_y() + bar.get_height() / 2,
            f"{bar.get_width():.1f}%", va="center", fontsize=11)
ax.set_xlim(0, contract_churn.max() * 1.2)
ax.set_xlabel("Churn rate (%)")
ax.set_title("Churn rate by contract type", fontsize=13)
ax.spines[["top", "right"]].set_visible(False)
plt.tight_layout()
plt.savefig(f"{PLOTS_DIR}/02_churn_by_contract.png")
plt.show()
print(f"Business insight: Month-to-month customers churn at {contract_churn['Month-to-month']:.1f}% vs {contract_churn['Two year']:.1f}% for 2-year contracts.")


# ── 5. Churn by Internet Service ────────────────────────────
internet_churn = df.groupby("InternetService")["Churn_Binary"].mean() * 100

fig, ax = plt.subplots(figsize=(6, 4))
ax.bar(internet_churn.index, internet_churn.values,
       color=["#9FE1CB", "#E24B4A", "#378ADD"], edgecolor="none", width=0.45)
for i, (idx, val) in enumerate(internet_churn.items()):
    ax.text(i, val + 0.5, f"{val:.1f}%", ha="center", fontsize=11, fontweight="bold")
ax.set_ylabel("Churn rate (%)")
ax.set_title("Churn rate by internet service type", fontsize=13)
ax.spines[["top", "right"]].set_visible(False)
plt.tight_layout()
plt.savefig(f"{PLOTS_DIR}/03_churn_by_internet.png")
plt.show()


# ── 6. Tenure Distribution by Churn ──────────────────────────
fig, ax = plt.subplots(figsize=(8, 4))
for label, color in [("No", "#378ADD"), ("Yes", "#E24B4A")]:
    subset = df[df["Churn"] == label]["tenure"]
    ax.hist(subset, bins=30, alpha=0.65, label=f"Churn: {label}", color=color, edgecolor="none")
ax.set_xlabel("Tenure (months)")
ax.set_ylabel("Customer count")
ax.set_title("Tenure distribution by churn status", fontsize=13)
ax.legend()
ax.spines[["top", "right"]].set_visible(False)
plt.tight_layout()
plt.savefig(f"{PLOTS_DIR}/04_tenure_distribution.png")
plt.show()

churned_tenure = df[df["Churn"] == "Yes"]["tenure"].median()
retained_tenure = df[df["Churn"] == "No"]["tenure"].median()
print(f"Business insight: Churned customers median tenure = {churned_tenure} months vs {retained_tenure} months for retained.")


# ── 7. Monthly Charges vs Churn ──────────────────────────────
fig, ax = plt.subplots(figsize=(7, 4))
sns.boxplot(data=df, x="Churn", y="MonthlyCharges",
            palette={"No": "#378ADD", "Yes": "#E24B4A"}, width=0.4, ax=ax)
ax.set_title("Monthly charges distribution by churn status", fontsize=13)
ax.set_xlabel("Churned")
ax.set_ylabel("Monthly charges ($)")
ax.spines[["top", "right"]].set_visible(False)
plt.tight_layout()
plt.savefig(f"{PLOTS_DIR}/05_monthly_charges_churn.png")
plt.show()

avg_charge_churned = df[df["Churn"] == "Yes"]["MonthlyCharges"].mean()
avg_charge_retained = df[df["Churn"] == "No"]["MonthlyCharges"].mean()
print(f"Business insight: Churned customers pay avg ${avg_charge_churned:.2f}/mo vs ${avg_charge_retained:.2f}/mo for retained.")


# ── 8. Churn by Senior Citizen & Gender ──────────────────────
fig, axes = plt.subplots(1, 2, figsize=(10, 4))

senior_churn = df.groupby("SeniorCitizen")["Churn_Binary"].mean() * 100
axes[0].bar(["Non-Senior", "Senior"], senior_churn.values,
            color=["#378ADD", "#E24B4A"], width=0.4, edgecolor="none")
for i, val in enumerate(senior_churn.values):
    axes[0].text(i, val + 0.5, f"{val:.1f}%", ha="center", fontsize=11, fontweight="bold")
axes[0].set_title("Churn rate: senior vs non-senior", fontsize=12)
axes[0].set_ylabel("Churn rate (%)")
axes[0].spines[["top", "right"]].set_visible(False)

gender_churn = df.groupby("gender")["Churn_Binary"].mean() * 100
axes[1].bar(gender_churn.index, gender_churn.values,
            color=["#7F77DD", "#5DCAA5"], width=0.4, edgecolor="none")
for i, val in enumerate(gender_churn.values):
    axes[1].text(i, val + 0.5, f"{val:.1f}%", ha="center", fontsize=11, fontweight="bold")
axes[1].set_title("Churn rate by gender", fontsize=12)
axes[1].set_ylabel("Churn rate (%)")
axes[1].spines[["top", "right"]].set_visible(False)

plt.suptitle("Churn by demographics", fontsize=13, y=1.01)
plt.tight_layout()
plt.savefig(f"{PLOTS_DIR}/06_churn_demographics.png", bbox_inches="tight")
plt.show()


# ── 9. Correlation Heatmap (numeric features) ────────────────
numeric_cols = ["tenure", "MonthlyCharges", "TotalCharges", "Churn_Binary"]
corr = df[numeric_cols].corr()

fig, ax = plt.subplots(figsize=(6, 5))
mask = np.triu(np.ones_like(corr, dtype=bool))
sns.heatmap(corr, annot=True, fmt=".2f", cmap="RdBu_r", center=0,
            mask=mask, square=True, linewidths=0.5, ax=ax,
            cbar_kws={"shrink": 0.8})
ax.set_title("Correlation matrix (numeric features)", fontsize=13)
plt.tight_layout()
plt.savefig(f"{PLOTS_DIR}/07_correlation_heatmap.png")
plt.show()
print("Note: TotalCharges is highly correlated with tenure — consider dropping one in Phase 3 to reduce multicollinearity.")


# ── 10. Churn by Paperless Billing & Payment Method ──────────
billing_churn = df.groupby("PaperlessBilling")["Churn_Binary"].mean() * 100
payment_churn = df.groupby("PaymentMethod")["Churn_Binary"].mean().sort_values(ascending=False) * 100

fig, axes = plt.subplots(1, 2, figsize=(12, 4))

axes[0].bar(billing_churn.index, billing_churn.values,
            color=["#378ADD", "#E24B4A"], width=0.4, edgecolor="none")
for i, val in enumerate(billing_churn.values):
    axes[0].text(i, val + 0.5, f"{val:.1f}%", ha="center", fontsize=11, fontweight="bold")
axes[0].set_title("Churn by paperless billing", fontsize=12)
axes[0].set_ylabel("Churn rate (%)")
axes[0].spines[["top", "right"]].set_visible(False)

colors_pay = ["#E24B4A", "#EF9F27", "#378ADD", "#9FE1CB"]
axes[1].barh(payment_churn.index, payment_churn.values, color=colors_pay, edgecolor="none", height=0.5)
for bar in axes[1].patches:
    axes[1].text(bar.get_width() + 0.3, bar.get_y() + bar.get_height() / 2,
                 f"{bar.get_width():.1f}%", va="center", fontsize=10)
axes[1].set_xlim(0, payment_churn.max() * 1.2)
axes[1].set_title("Churn by payment method", fontsize=12)
axes[1].set_xlabel("Churn rate (%)")
axes[1].spines[["top", "right"]].set_visible(False)

plt.tight_layout()
plt.savefig(f"{PLOTS_DIR}/08_churn_billing_payment.png", bbox_inches="tight")
plt.show()


# ── 11. Summary: Top Churn Risk Factors ──────────────────────
print("\n" + "="*55)
print("EDA SUMMARY — Top Churn Risk Factors")
print("="*55)

summary = {
    "Month-to-month contract": f"{contract_churn['Month-to-month']:.1f}% churn rate",
    "Fiber optic internet": f"{internet_churn.get('Fiber optic', 0):.1f}% churn rate",
    "Electronic check payment": f"{payment_churn.iloc[0]:.1f}% churn rate (highest)",
    "Short tenure (<12 months)": "Most churn happens in first year",
    "High monthly charges": f"Avg ${avg_charge_churned:.0f}/mo for churned customers",
    "Senior citizens": f"{senior_churn.iloc[1]:.1f}% churn rate vs {senior_churn.iloc[0]:.1f}% non-senior",
}

for factor, finding in summary.items():
    print(f"  • {factor}: {finding}")

print(f"\nAll plots saved to: {PLOTS_DIR}/")
print("Next step: Run churn_preprocessing_model.py (Phase 3)")
