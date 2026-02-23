"""
=============================================================
  FINANCIAL FRAUD DETECTION — A Step-by-Step Python Tutorial
=============================================================
This script walks through a complete fraud detection pipeline:
  1. Generate synthetic transaction data
  2. Explore and visualize the data
  3. Handle class imbalance (SMOTE)
  4. Train multiple models
  5. Evaluate with the right metrics
  6. Inspect feature importance

Requirements:
    pip install pandas numpy scikit-learn imbalanced-learn xgboost matplotlib seaborn
"""

# ─────────────────────────────────────────────
# SECTION 1: IMPORTS
# ─────────────────────────────────────────────
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import joblib

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    classification_report, confusion_matrix,
    roc_auc_score, precision_recall_curve, auc
)
from imblearn.over_sampling import SMOTE
from xgboost import XGBClassifier

# Make output reproducible
RANDOM_STATE = 42
np.random.seed(RANDOM_STATE)


# ─────────────────────────────────────────────
# SECTION 2: GENERATE SYNTHETIC DATA
# ─────────────────────────────────────────────
# In a real project you'd load a CSV, e.g.:
#   df = pd.read_csv("creditcard.csv")
# Here we simulate realistic-looking transaction data.

def generate_transactions(n=10_000, fraud_rate=0.02):
    """
    Creates a synthetic transaction dataset.
    fraud_rate controls what fraction of rows are fraudulent.
    """
    n_fraud = int(n * fraud_rate)
    n_legit = n - n_fraud

    # --- Legitimate transactions ---
    legit = pd.DataFrame({
        "amount":           np.random.exponential(scale=80,  size=n_legit),
        "hour_of_day":      np.random.randint(6, 23,         size=n_legit),   # daytime
        "transactions_1h":  np.random.poisson(lam=1.5,       size=n_legit),   # low velocity
        "distance_km":      np.random.exponential(scale=10,  size=n_legit),   # near home
        "is_new_merchant":  np.random.binomial(1, 0.1,       size=n_legit),   # rarely new
        "is_foreign":       np.random.binomial(1, 0.05,      size=n_legit),   # rarely abroad
        "label": 0
    })

    # --- Fraudulent transactions ---
    # Fraud tends to: happen at odd hours, involve larger amounts,
    # cluster rapidly, happen far away, and use new/foreign merchants.
    fraud = pd.DataFrame({
        "amount":           np.random.exponential(scale=400, size=n_fraud),
        "hour_of_day":      np.random.choice([0,1,2,3,4,5,23], size=n_fraud), # late night
        "transactions_1h":  np.random.poisson(lam=5,         size=n_fraud),   # high velocity
        "distance_km":      np.random.exponential(scale=500, size=n_fraud),   # far from home
        "is_new_merchant":  np.random.binomial(1, 0.7,       size=n_fraud),   # usually new
        "is_foreign":       np.random.binomial(1, 0.6,       size=n_fraud),   # often abroad
        "label": 1
    })

    df = pd.concat([legit, fraud], ignore_index=True).sample(frac=1, random_state=RANDOM_STATE)
    return df


df = generate_transactions()
print("=== Dataset Overview ===")
print(df.head())
print(f"\nShape: {df.shape}")
print(f"\nClass distribution:\n{df['label'].value_counts()}")
print(f"\nFraud rate: {df['label'].mean():.2%}")


# ─────────────────────────────────────────────
# SECTION 3: EXPLORATORY DATA ANALYSIS (EDA)
# ─────────────────────────────────────────────
# Understanding your data before modelling is critical.

fig, axes = plt.subplots(2, 3, figsize=(16, 10))
fig.suptitle("Feature Distributions: Fraud vs Legitimate", fontsize=16)

features = ["amount", "hour_of_day", "transactions_1h", "distance_km", "is_new_merchant", "is_foreign"]
colors = {0: "steelblue", 1: "crimson"}
labels_map = {0: "Legitimate", 1: "Fraud"}

for ax, feat in zip(axes.flatten(), features):
    for label, grp in df.groupby("label"):
        grp[feat].hist(ax=ax, bins=30, alpha=0.6,
                       color=colors[label], label=labels_map[label], density=True)
    ax.set_title(feat)
    ax.legend()

plt.tight_layout()
plt.savefig("eda_distributions.png", dpi=120)
plt.show()
print("\n[Saved] eda_distributions.png")

# Correlation heatmap
plt.figure(figsize=(8, 6))
sns.heatmap(df.corr(), annot=True, fmt=".2f", cmap="coolwarm")
plt.title("Feature Correlation Matrix")
plt.tight_layout()
plt.savefig("correlation_heatmap.png", dpi=120)
plt.show()
print("[Saved] correlation_heatmap.png")


# ─────────────────────────────────────────────
# SECTION 4: FEATURE ENGINEERING
# ─────────────────────────────────────────────
# We add a couple of derived features that capture domain intuition.

# "Risk score" — combines several signals into one number
df["risk_score"] = (
    (df["amount"] > 200).astype(int) * 2 +
    df["is_foreign"] * 2 +
    df["is_new_merchant"] +
    (df["hour_of_day"] < 6).astype(int) * 2 +
    (df["transactions_1h"] > 4).astype(int) * 2
)

# Amount bucketed into bins (ordinal encoding of spend tier)
df["amount_tier"] = pd.cut(
    df["amount"],
    bins=[0, 50, 200, 500, np.inf],
    labels=[0, 1, 2, 3]
).astype(int)

print("\n=== After Feature Engineering ===")
print(df[["amount", "risk_score", "amount_tier", "label"]].head(10))


# ─────────────────────────────────────────────
# SECTION 5: TRAIN / TEST SPLIT & SCALING
# ─────────────────────────────────────────────
FEATURES = ["amount", "hour_of_day", "transactions_1h", "distance_km",
            "is_new_merchant", "is_foreign", "risk_score", "amount_tier"]

X = df[FEATURES]
y = df["label"]

# Stratify ensures both splits have the same fraud ratio
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=RANDOM_STATE, stratify=y
)

# Scale features — important for Logistic Regression; less so for trees
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)   # fit ONLY on training data!
X_test_scaled  = scaler.transform(X_test)        # apply same scale to test

print(f"\nTraining set: {X_train.shape}  |  Test set: {X_test.shape}")
print(f"Training fraud count: {y_train.sum()} ({y_train.mean():.2%})")


# ─────────────────────────────────────────────
# SECTION 6: HANDLE CLASS IMBALANCE WITH SMOTE
# ─────────────────────────────────────────────
# SMOTE (Synthetic Minority Over-sampling Technique) creates new synthetic
# fraud examples by interpolating between existing fraud samples.
# This gives the model more examples to learn from.
#
# ⚠️ IMPORTANT: Apply SMOTE ONLY to training data, never to the test set.
#    The test set must reflect real-world conditions.

smote = SMOTE(random_state=RANDOM_STATE)
X_train_resampled, y_train_resampled = smote.fit_resample(X_train_scaled, y_train)

print(f"\nAfter SMOTE — Training set: {X_train_resampled.shape}")
print(f"Fraud count after SMOTE: {y_train_resampled.sum()} ({y_train_resampled.mean():.2%})")


# ─────────────────────────────────────────────
# SECTION 7: TRAIN MODELS
# ─────────────────────────────────────────────

def evaluate_model(name, model, X_tr, y_tr, X_te, y_te):
    """Train a model, print metrics, return predictions and probabilities."""
    print(f"\n{'='*50}")
    print(f"  MODEL: {name}")
    print(f"{'='*50}")

    model.fit(X_tr, y_tr)
    y_pred  = model.predict(X_te)
    y_proba = model.predict_proba(X_te)[:, 1]

    # Classification report (precision, recall, F1 per class)
    print(classification_report(y_te, y_pred, target_names=["Legitimate", "Fraud"]))

    # ROC-AUC — how well the model ranks fraud above non-fraud
    roc_auc = roc_auc_score(y_te, y_proba)
    print(f"ROC-AUC Score: {roc_auc:.4f}")

    # Precision-Recall AUC — better metric for imbalanced datasets
    precision, recall, _ = precision_recall_curve(y_te, y_proba)
    pr_auc = auc(recall, precision)
    print(f"PR-AUC Score:  {pr_auc:.4f}")

    # Confusion matrix
    cm = confusion_matrix(y_te, y_pred)
    print(f"\nConfusion Matrix:\n{cm}")
    print("  [True Negatives  | False Positives]")
    print("  [False Negatives | True Positives ]")

    return model, y_pred, y_proba


# ── Model 1: Logistic Regression (baseline) ──────────────────────────────────
lr_model, lr_pred, lr_proba = evaluate_model(
    "Logistic Regression",
    LogisticRegression(class_weight="balanced", max_iter=1000, random_state=RANDOM_STATE),
    X_train_resampled, y_train_resampled,
    X_test_scaled, y_test
)

# ── Model 2: Random Forest ────────────────────────────────────────────────────
rf_model, rf_pred, rf_proba = evaluate_model(
    "Random Forest",
    RandomForestClassifier(n_estimators=100, class_weight="balanced", random_state=RANDOM_STATE),
    X_train_resampled, y_train_resampled,
    X_test_scaled, y_test
)

# ── Model 3: XGBoost ──────────────────────────────────────────────────────────
# scale_pos_weight compensates for imbalance (ratio of negatives to positives)
neg_pos_ratio = (y_train == 0).sum() / (y_train == 1).sum()

xgb_model, xgb_pred, xgb_proba = evaluate_model(
    "XGBoost",
    XGBClassifier(
        n_estimators=100,
        scale_pos_weight=neg_pos_ratio,
        random_state=RANDOM_STATE,
        eval_metric="logloss",
        use_label_encoder=False
    ),
    X_train_resampled, y_train_resampled,
    X_test_scaled, y_test
)


# ─────────────────────────────────────────────
# SECTION 8: VISUALISE RESULTS
# ─────────────────────────────────────────────

fig, axes = plt.subplots(1, 3, figsize=(18, 5))
fig.suptitle("Confusion Matrices", fontsize=14)

model_results = [
    ("Logistic Regression", lr_pred),
    ("Random Forest",       rf_pred),
    ("XGBoost",             xgb_pred),
]

for ax, (name, preds) in zip(axes, model_results):
    cm = confusion_matrix(y_test, preds)
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", ax=ax,
                xticklabels=["Legit", "Fraud"],
                yticklabels=["Legit", "Fraud"])
    ax.set_title(name)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")

plt.tight_layout()
plt.savefig("confusion_matrices.png", dpi=120)
plt.show()
print("\n[Saved] confusion_matrices.png")


# Precision-Recall curves (all models together)
plt.figure(figsize=(8, 6))
for name, proba in [("Logistic Regression", lr_proba),
                    ("Random Forest",       rf_proba),
                    ("XGBoost",             xgb_proba)]:
    precision, recall, _ = precision_recall_curve(y_test, proba)
    pr_auc = auc(recall, precision)
    plt.plot(recall, precision, label=f"{name} (AUC={pr_auc:.3f})")

plt.xlabel("Recall")
plt.ylabel("Precision")
plt.title("Precision-Recall Curves")
plt.legend()
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig("pr_curves.png", dpi=120)
plt.show()
print("[Saved] pr_curves.png")


# ─────────────────────────────────────────────
# SECTION 9: FEATURE IMPORTANCE (XGBoost)
# ─────────────────────────────────────────────
# Understanding WHICH features drive predictions helps you:
#   - Trust your model more
#   - Engineer better features
#   - Spot data leakage

importances = pd.Series(xgb_model.feature_importances_, index=FEATURES).sort_values(ascending=True)

plt.figure(figsize=(8, 5))
importances.plot(kind="barh", color="steelblue")
plt.title("XGBoost Feature Importances")
plt.xlabel("Importance Score")
plt.tight_layout()
plt.savefig("feature_importance.png", dpi=120)
plt.show()
print("[Saved] feature_importance.png")


# ─────────────────────────────────────────────
# SECTION 10: THRESHOLD TUNING
# ─────────────────────────────────────────────
# By default, models classify as "fraud" if probability > 0.5.
# You can lower this threshold to catch MORE fraud (higher recall)
# at the cost of more false alarms (lower precision).
# The right threshold depends on your business context.

print("\n=== Threshold Tuning (XGBoost) ===")
print(f"{'Threshold':<12} {'Precision':<12} {'Recall':<10} {'F1':<10}")
print("-" * 44)

for threshold in [0.3, 0.4, 0.5, 0.6, 0.7]:
    preds_t = (xgb_proba >= threshold).astype(int)
    from sklearn.metrics import precision_score, recall_score, f1_score
    p = precision_score(y_test, preds_t, zero_division=0)
    r = recall_score(y_test, preds_t, zero_division=0)
    f = f1_score(y_test, preds_t, zero_division=0)
    print(f"{threshold:<12.1f} {p:<12.3f} {r:<10.3f} {f:<10.3f}")

joblib.dump(xgb_model, "fraud_model.pkl")
joblib.dump(scaler,    "scaler.pkl")

print("Model and scaler saved!")
# ─────────────────────────────────────────────
# SUMMARY
# ─────────────────────────────────────────────
print("""
=============================================================
  WHAT YOU LEARNED
=============================================================
1. DATA GENERATION   — Simulated realistic fraud/legit transactions
2. EDA               — Visualised feature distributions by class
3. FEATURE ENG.      — Added risk_score and amount_tier features
4. SPLITTING         — stratify=y ensures balanced splits
5. SCALING           — fit scaler on train only to avoid data leakage
6. SMOTE             — Oversampled fraud to fix class imbalance
7. MODELS            — Logistic Regression → Random Forest → XGBoost
8. METRICS           — Used precision, recall, F1, ROC-AUC, PR-AUC
9. CONFUSION MATRIX  — Visualised true/false positives & negatives
10. THRESHOLD TUNING — Adjusted cut-off to balance precision vs recall

Next steps:
  - Load the real Kaggle credit card fraud dataset
  - Try an Autoencoder for unsupervised anomaly detection
  - Add time-based features (rolling averages over windows)
  - Experiment with LightGBM for faster training on large datasets
=============================================================
""")