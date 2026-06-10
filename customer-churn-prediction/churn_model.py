# ============================================================
# Customer Churn Prediction — Phase 3: Preprocessing & ML Model
# Dataset: IBM Telco Customer Churn (Kaggle)
# ============================================================

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import os
import joblib

from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (classification_report, confusion_matrix,
                             roc_auc_score, roc_curve, ConfusionMatrixDisplay)
from xgboost import XGBClassifier, plot_importance
from imblearn.over_sampling import SMOTE

sns.set_theme(style="whitegrid", palette="muted")
plt.rcParams.update({"figure.dpi": 130, "figure.facecolor": "white"})

PLOTS_DIR = "notebooks/plots"
MODELS_DIR = "models"
os.makedirs(PLOTS_DIR, exist_ok=True)
os.makedirs(MODELS_DIR, exist_ok=True)


# ── 1. Load & Re-clean Data ──────────────────────────────────
df = pd.read_csv("data/WA_Fn-UseC_-Telco-Customer-Churn.csv")
df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")
df.dropna(subset=["TotalCharges"], inplace=True)
df.drop(columns=["customerID"], inplace=True)
df.reset_index(drop=True, inplace=True)
print(f"Loaded: {df.shape[0]} rows, {df.shape[1]} columns")


# ── 2. Encode Target Variable ────────────────────────────────
df["Churn"] = (df["Churn"] == "Yes").astype(int)
print(f"\nTarget distribution:\n{df['Churn'].value_counts()}")
print(f"Churn rate: {df['Churn'].mean()*100:.1f}%")


# ── 3. Feature Engineering ───────────────────────────────────
# Binary Yes/No columns → 0/1
binary_cols = [
    "Partner", "Dependents", "PhoneService", "PaperlessBilling",
    "MultipleLines", "OnlineSecurity", "OnlineBackup",
    "DeviceProtection", "TechSupport", "StreamingTV", "StreamingMovies"
]
for col in binary_cols:
    df[col] = df[col].map({"Yes": 1, "No": 1, "No phone service": 0, "No internet service": 0}).fillna(0).astype(int)
    # Simpler: remap Yes→1, everything else→0
    df[col] = (df[col] == "Yes").astype(int) if df[col].dtype == object else df[col]

# Re-encode cleanly
for col in binary_cols:
    if df[col].dtype == object:
        df[col] = LabelEncoder().fit_transform(df[col])

# One-hot encode multi-class categoricals
multi_class_cols = ["InternetService", "Contract", "PaymentMethod"]
df = pd.get_dummies(df, columns=multi_class_cols, drop_first=False)

# Label encode gender & SeniorCitizen already numeric
df["gender"] = (df["gender"] == "Male").astype(int)

print(f"\nShape after encoding: {df.shape}")
print(f"Columns: {list(df.columns)}")


# ── 4. Feature / Target Split ────────────────────────────────
X = df.drop(columns=["Churn"])
y = df["Churn"]

feature_names = X.columns.tolist()
print(f"\nFeature count: {len(feature_names)}")


# ── 5. Train-Test Split (stratified) ────────────────────────
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)
print(f"\nTrain size: {X_train.shape[0]}  |  Test size: {X_test.shape[0]}")
print(f"Train churn rate: {y_train.mean()*100:.1f}%  |  Test churn rate: {y_test.mean()*100:.1f}%")


# ── 6. Scale Numeric Features ───────────────────────────────
numeric_cols = ["tenure", "MonthlyCharges", "TotalCharges"]
scaler = StandardScaler()
X_train[numeric_cols] = scaler.fit_transform(X_train[numeric_cols])
X_test[numeric_cols]  = scaler.transform(X_test[numeric_cols])
joblib.dump(scaler, f"{MODELS_DIR}/scaler.pkl")
print("\nScaler fitted and saved.")


# ── 7. SMOTE — Handle Class Imbalance ───────────────────────
print(f"\nBefore SMOTE: {y_train.value_counts().to_dict()}")
smote = SMOTE(random_state=42)
X_train_sm, y_train_sm = smote.fit_resample(X_train, y_train)
print(f"After SMOTE:  {pd.Series(y_train_sm).value_counts().to_dict()}")
print("Classes are now balanced for training.")


# ── 8. Baseline — Logistic Regression ────────────────────────
print("\n" + "="*50)
print("BASELINE: Logistic Regression")
print("="*50)

lr = LogisticRegression(max_iter=1000, random_state=42)
lr.fit(X_train_sm, y_train_sm)
y_pred_lr = lr.predict(X_test)

print(classification_report(y_test, y_pred_lr, target_names=["Retained", "Churned"]))
print(f"ROC-AUC: {roc_auc_score(y_test, lr.predict_proba(X_test)[:,1]):.4f}")


# ── 9. XGBoost Model ─────────────────────────────────────────
print("\n" + "="*50)
print("MAIN MODEL: XGBoost Classifier")
print("="*50)

xgb = XGBClassifier(
    n_estimators=300,
    max_depth=5,
    learning_rate=0.05,
    subsample=0.8,
    colsample_bytree=0.8,
    use_label_encoder=False,
    eval_metric="logloss",
    random_state=42,
    n_jobs=-1
)
xgb.fit(
    X_train_sm, y_train_sm,
    eval_set=[(X_test, y_test)],
    verbose=50
)

y_pred_xgb  = xgb.predict(X_test)
y_proba_xgb = xgb.predict_proba(X_test)[:, 1]

print("\nXGBoost Classification Report:")
print(classification_report(y_test, y_pred_xgb, target_names=["Retained", "Churned"]))
print(f"ROC-AUC: {roc_auc_score(y_test, y_proba_xgb):.4f}")

# Save model
joblib.dump(xgb, f"{MODELS_DIR}/xgb_churn_model.pkl")
print(f"\nModel saved to {MODELS_DIR}/xgb_churn_model.pkl")


# ── 10. Cross-Validation ─────────────────────────────────────
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
cv_scores = cross_val_score(xgb, X, y, cv=cv, scoring="roc_auc", n_jobs=-1)
print(f"\n5-Fold CV ROC-AUC: {cv_scores.mean():.4f} ± {cv_scores.std():.4f}")
print(f"Individual folds: {[round(s, 4) for s in cv_scores]}")


# ── 11. Confusion Matrix ─────────────────────────────────────
fig, axes = plt.subplots(1, 2, figsize=(11, 4))

for ax, y_pred, title in zip(
    axes,
    [y_pred_lr, y_pred_xgb],
    ["Logistic Regression", "XGBoost"]
):
    cm = confusion_matrix(y_test, y_pred)
    disp = ConfusionMatrixDisplay(cm, display_labels=["Retained", "Churned"])
    disp.plot(ax=ax, colorbar=False, cmap="Blues")
    ax.set_title(f"Confusion matrix — {title}", fontsize=12)

plt.tight_layout()
plt.savefig(f"{PLOTS_DIR}/09_confusion_matrices.png", bbox_inches="tight")
plt.show()


# ── 12. ROC Curve Comparison ─────────────────────────────────
fpr_lr,  tpr_lr,  _ = roc_curve(y_test, lr.predict_proba(X_test)[:,1])
fpr_xgb, tpr_xgb, _ = roc_curve(y_test, y_proba_xgb)
auc_lr  = roc_auc_score(y_test, lr.predict_proba(X_test)[:,1])
auc_xgb = roc_auc_score(y_test, y_proba_xgb)

fig, ax = plt.subplots(figsize=(7, 5))
ax.plot(fpr_lr,  tpr_lr,  label=f"Logistic Regression (AUC={auc_lr:.3f})",  color="#378ADD", lw=2)
ax.plot(fpr_xgb, tpr_xgb, label=f"XGBoost           (AUC={auc_xgb:.3f})",  color="#E24B4A", lw=2)
ax.plot([0,1], [0,1], "k--", lw=1, alpha=0.4, label="Random baseline")
ax.set_xlabel("False Positive Rate")
ax.set_ylabel("True Positive Rate")
ax.set_title("ROC curve — model comparison", fontsize=13)
ax.legend(loc="lower right")
ax.spines[["top","right"]].set_visible(False)
plt.tight_layout()
plt.savefig(f"{PLOTS_DIR}/10_roc_curves.png")
plt.show()


# ── 13. Feature Importance (Top 15) ──────────────────────────
importances = pd.Series(xgb.feature_importances_, index=feature_names)
top15 = importances.sort_values(ascending=True).tail(15)

fig, ax = plt.subplots(figsize=(8, 6))
colors = ["#E24B4A" if i >= 12 else "#378ADD" for i in range(len(top15))]
ax.barh(top15.index, top15.values, color=colors, edgecolor="none", height=0.6)
ax.set_xlabel("Importance score")
ax.set_title("Top 15 features — XGBoost importance", fontsize=13)
ax.spines[["top","right"]].set_visible(False)
plt.tight_layout()
plt.savefig(f"{PLOTS_DIR}/11_feature_importance.png")
plt.show()

print("\nTop 5 churn predictors:")
for feat, score in importances.sort_values(ascending=False).head(5).items():
    print(f"  • {feat}: {score:.4f}")


# ── 14. Export Predictions CSV for Power BI ──────────────────
results = X_test.copy()
results["Actual_Churn"]    = y_test.values
results["Predicted_Churn"] = y_pred_xgb
results["Churn_Probability"] = y_proba_xgb.round(4)

# Inverse-scale numeric columns for readability in Power BI
results[numeric_cols] = scaler.inverse_transform(results[numeric_cols]).round(2)

results.to_csv("data/churn_predictions.csv", index=False)
print(f"\nPredictions exported: data/churn_predictions.csv ({len(results)} rows)")
print("Load this file into Power BI alongside the raw CSV for the dashboard.")


# ── 15. Final Model Summary ──────────────────────────────────
from sklearn.metrics import precision_score, recall_score, f1_score, accuracy_score

print("\n" + "="*55)
print("FINAL MODEL SUMMARY — XGBoost on Test Set")
print("="*55)
metrics = {
    "Accuracy":            accuracy_score(y_test, y_pred_xgb),
    "Precision (churn)":   precision_score(y_test, y_pred_xgb),
    "Recall (churn)":      recall_score(y_test, y_pred_xgb),
    "F1-score (churn)":    f1_score(y_test, y_pred_xgb),
    "ROC-AUC":             roc_auc_score(y_test, y_proba_xgb),
    "CV ROC-AUC (5-fold)": cv_scores.mean(),
}
for k, v in metrics.items():
    print(f"  {k:<28} {v:.4f}")

print("\n>> Resume bullet (fill in your actual numbers):")
print(f'   "Built XGBoost churn prediction pipeline (Python, SMOTE) achieving '
      f'{recall_score(y_test, y_pred_xgb)*100:.0f}% recall and '
      f'{roc_auc_score(y_test, y_proba_xgb):.2f} ROC-AUC; '
      f'visualized top churn drivers in Power BI dashboard"')

print(f"\nAll plots saved to: {PLOTS_DIR}/")
print("Next step: Open Power BI Desktop and load data/churn_predictions.csv (Phase 4)")
