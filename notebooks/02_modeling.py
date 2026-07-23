"""
02_modeling.py
---------------
Preprocessing + model training + evaluation for Customer Churn Prediction.
Trains: Logistic Regression, Random Forest, Gradient Boosting
(Gradient Boosting stands in for XGBoost here since this sandbox has no
internet access to pip-install xgboost. The code is API-compatible -
swapping in `from xgboost import XGBClassifier` is a 2-line change,
see the note at the bottom of this file.)

Run from project root: python notebooks/02_modeling.py
Saves the best model to models/churn_model.pkl
Saves evaluation charts to outputs/models/
"""

import os
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, roc_curve, confusion_matrix, classification_report
)

sns.set_style("whitegrid")
os.makedirs("outputs/models", exist_ok=True)
os.makedirs("models", exist_ok=True)

# ---------------------------------------------------------------
# 1. Load data
# ---------------------------------------------------------------
df = pd.read_csv("data/telco_churn.csv")
df.drop(columns=["customerID"], inplace=True)

# TotalCharges sometimes arrives as blank strings in the real Kaggle
# dataset - coerce to numeric so the imputer can handle it either way.
df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")

y = (df["Churn"] == "Yes").astype(int)
X = df.drop(columns=["Churn"])

num_cols = ["tenure", "MonthlyCharges", "TotalCharges", "SeniorCitizen"]
cat_cols = [c for c in X.columns if c not in num_cols]

# ---------------------------------------------------------------
# 2. Train/test split (stratified - churn classes are imbalanced)
# ---------------------------------------------------------------
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)
print(f"Train size: {X_train.shape[0]}, Test size: {X_test.shape[0]}")
print(f"Train churn rate: {y_train.mean():.3f}, Test churn rate: {y_test.mean():.3f}")

# ---------------------------------------------------------------
# 3. Preprocessing pipeline
# ---------------------------------------------------------------
numeric_transformer = Pipeline(steps=[
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler()),
])
categorical_transformer = Pipeline(steps=[
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("onehot", OneHotEncoder(handle_unknown="ignore")),
])
preprocessor = ColumnTransformer(transformers=[
    ("num", numeric_transformer, num_cols),
    ("cat", categorical_transformer, cat_cols),
])

# ---------------------------------------------------------------
# 4. Models to compare
# ---------------------------------------------------------------
models = {
    "Logistic Regression": LogisticRegression(max_iter=1000, class_weight="balanced"),
    "Random Forest": RandomForestClassifier(
        n_estimators=300, max_depth=8, random_state=42, class_weight="balanced"
    ),
    "Gradient Boosting": GradientBoostingClassifier(
        n_estimators=200, max_depth=3, learning_rate=0.1, random_state=42
    ),
}

results = []
fitted_pipelines = {}

plt.figure(figsize=(7, 6))

for name, clf in models.items():
    pipe = Pipeline(steps=[("preprocess", preprocessor), ("model", clf)])
    pipe.fit(X_train, y_train)
    fitted_pipelines[name] = pipe

    y_pred = pipe.predict(X_test)
    y_proba = pipe.predict_proba(X_test)[:, 1]

    acc = accuracy_score(y_test, y_pred)
    prec = precision_score(y_test, y_pred)
    rec = recall_score(y_test, y_pred)
    f1 = f1_score(y_test, y_pred)
    auc = roc_auc_score(y_test, y_proba)

    results.append({
        "Model": name, "Accuracy": acc, "Precision": prec,
        "Recall": rec, "F1": f1, "ROC-AUC": auc
    })

    print(f"\n=== {name} ===")
    print(classification_report(y_test, y_pred, target_names=["No Churn", "Churn"]))
    print(f"ROC-AUC: {auc:.4f}")

    # ROC curve
    fpr, tpr, _ = roc_curve(y_test, y_proba)
    plt.plot(fpr, tpr, label=f"{name} (AUC={auc:.3f})")

    # Confusion matrix
    cm = confusion_matrix(y_test, y_pred)
    plt.figure(figsize=(4, 4))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
                xticklabels=["No Churn", "Churn"], yticklabels=["No Churn", "Churn"])
    plt.title(f"Confusion Matrix - {name}")
    plt.ylabel("Actual")
    plt.xlabel("Predicted")
    plt.savefig(f"outputs/models/confusion_{name.replace(' ', '_').lower()}.png", bbox_inches="tight")
    plt.close()

# Finish ROC comparison plot
plt.figure(1)
plt.plot([0, 1], [0, 1], "k--", label="Random")
plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.title("ROC Curve Comparison")
plt.legend()
plt.savefig("outputs/models/roc_comparison.png", bbox_inches="tight")
plt.close()

# ---------------------------------------------------------------
# 5. Results table
# ---------------------------------------------------------------
results_df = pd.DataFrame(results).sort_values("ROC-AUC", ascending=False)
print("\n" + "=" * 60)
print("MODEL COMPARISON")
print("=" * 60)
print(results_df.to_string(index=False))
results_df.to_csv("outputs/models/model_comparison.csv", index=False)

# Bar chart of model comparison
plt.figure(figsize=(8, 5))
results_melted = results_df.melt(id_vars="Model", var_name="Metric", value_name="Score")
sns.barplot(data=results_melted, x="Metric", y="Score", hue="Model")
plt.title("Model Comparison Across Metrics")
plt.ylim(0, 1)
plt.legend(bbox_to_anchor=(1.02, 1), loc="upper left")
plt.savefig("outputs/models/metric_comparison.png", bbox_inches="tight")
plt.close()

# ---------------------------------------------------------------
# 6. Feature importance (Random Forest)
# ---------------------------------------------------------------
rf_pipe = fitted_pipelines["Random Forest"]
feature_names = rf_pipe.named_steps["preprocess"].get_feature_names_out()
importances = rf_pipe.named_steps["model"].feature_importances_
fi_df = pd.DataFrame({"feature": feature_names, "importance": importances})
fi_df = fi_df.sort_values("importance", ascending=False).head(15)

plt.figure(figsize=(7, 6))
sns.barplot(data=fi_df, x="importance", y="feature", color="#3498db")
plt.title("Top 15 Feature Importances (Random Forest)")
plt.savefig("outputs/models/feature_importance.png", bbox_inches="tight")
plt.close()

# ---------------------------------------------------------------
# 7. Save the best model
# ---------------------------------------------------------------
best_model_name = results_df.iloc[0]["Model"]
best_pipe = fitted_pipelines[best_model_name]
joblib.dump(best_pipe, "models/churn_model.pkl")
print(f"\nBest model: {best_model_name} -> saved to models/churn_model.pkl")

# ---------------------------------------------------------------
# To use real XGBoost instead of GradientBoostingClassifier:
#   from xgboost import XGBClassifier
#   models["XGBoost"] = XGBClassifier(
#       n_estimators=300, max_depth=4, learning_rate=0.1,
#       eval_metric="logloss", random_state=42
#   )
# Everything else (pipeline, evaluation, saving) works unchanged.
# ---------------------------------------------------------------
