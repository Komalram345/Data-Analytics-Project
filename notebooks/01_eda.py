"""
01_eda.py
---------
Exploratory Data Analysis for the Customer Churn dataset.
Run from the project root: python notebooks/01_eda.py
Saves all charts to outputs/eda/
"""

import os
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

sns.set_style("whitegrid")
os.makedirs("outputs/eda", exist_ok=True)

df = pd.read_csv("data/telco_churn.csv")

print("=" * 60)
print("SHAPE:", df.shape)
print("=" * 60)
print(df.info())
print("=" * 60)
print("Missing values:\n", df.isnull().sum()[df.isnull().sum() > 0])
print("=" * 60)
print("Churn distribution:\n", df["Churn"].value_counts(normalize=True))

# 1. Overall churn distribution
plt.figure(figsize=(5, 4))
sns.countplot(data=df, x="Churn", palette=["#2ecc71", "#e74c3c"])
plt.title("Overall Churn Distribution")
plt.savefig("outputs/eda/01_churn_distribution.png", bbox_inches="tight")
plt.close()

# 2. Churn by contract type
plt.figure(figsize=(6, 4))
sns.countplot(data=df, x="Contract", hue="Churn", palette=["#2ecc71", "#e74c3c"])
plt.title("Churn by Contract Type")
plt.xticks(rotation=15)
plt.savefig("outputs/eda/02_churn_by_contract.png", bbox_inches="tight")
plt.close()

# 3. Tenure distribution by churn
plt.figure(figsize=(6, 4))
sns.histplot(data=df, x="tenure", hue="Churn", bins=30, kde=True, palette=["#2ecc71", "#e74c3c"])
plt.title("Tenure Distribution by Churn")
plt.savefig("outputs/eda/03_tenure_by_churn.png", bbox_inches="tight")
plt.close()

# 4. Monthly charges by churn
plt.figure(figsize=(6, 4))
sns.boxplot(data=df, x="Churn", y="MonthlyCharges", palette=["#2ecc71", "#e74c3c"])
plt.title("Monthly Charges by Churn")
plt.savefig("outputs/eda/04_monthlycharges_by_churn.png", bbox_inches="tight")
plt.close()

# 5. Churn by internet service
plt.figure(figsize=(6, 4))
sns.countplot(data=df, x="InternetService", hue="Churn", palette=["#2ecc71", "#e74c3c"])
plt.title("Churn by Internet Service")
plt.savefig("outputs/eda/05_churn_by_internet.png", bbox_inches="tight")
plt.close()

# 6. Churn by payment method
plt.figure(figsize=(7, 4))
sns.countplot(data=df, y="PaymentMethod", hue="Churn", palette=["#2ecc71", "#e74c3c"])
plt.title("Churn by Payment Method")
plt.savefig("outputs/eda/06_churn_by_payment.png", bbox_inches="tight")
plt.close()

# 7. Correlation heatmap (numeric features)
plt.figure(figsize=(6, 5))
num_df = df[["tenure", "MonthlyCharges", "TotalCharges", "SeniorCitizen"]].copy()
num_df["Churn"] = (df["Churn"] == "Yes").astype(int)
sns.heatmap(num_df.corr(), annot=True, cmap="coolwarm", fmt=".2f")
plt.title("Correlation Heatmap")
plt.savefig("outputs/eda/07_correlation_heatmap.png", bbox_inches="tight")
plt.close()

print("\nAll EDA charts saved to outputs/eda/")

# Key findings summary (printed for the report / README)
churn_by_contract = df.groupby("Contract")["Churn"].apply(lambda x: (x == "Yes").mean())
churn_by_internet = df.groupby("InternetService")["Churn"].apply(lambda x: (x == "Yes").mean())
churn_by_payment = df.groupby("PaymentMethod")["Churn"].apply(lambda x: (x == "Yes").mean())

print("\nChurn rate by contract:\n", churn_by_contract.sort_values(ascending=False))
print("\nChurn rate by internet service:\n", churn_by_internet.sort_values(ascending=False))
print("\nChurn rate by payment method:\n", churn_by_payment.sort_values(ascending=False))
