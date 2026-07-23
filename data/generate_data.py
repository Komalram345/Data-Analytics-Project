"""
generate_data.py
-----------------
Generates a realistic SYNTHETIC telecom customer churn dataset.

Why synthetic? This environment has no internet access, so the real
Kaggle "Telco Customer Churn" dataset can't be downloaded here. This
script creates a dataset with the SAME column structure and realistic,
non-random relationships (e.g. month-to-month contracts churn more,
high monthly charges + low tenure churn more) so every step downstream
(EDA, modeling, evaluation) behaves like it would on the real data.

To use the REAL dataset instead:
1. Download "Telco Customer Churn" from Kaggle:
   https://www.kaggle.com/datasets/blastchar/telco-customer-churn
2. Save it as data/telco_churn.csv
3. Skip this script - the rest of the pipeline reads data/telco_churn.csv
   and will work unchanged since column names match.
"""

import numpy as np
import pandas as pd

np.random.seed(42)
N = 5000

customer_id = [f"CUST-{i:05d}" for i in range(N)]
gender = np.random.choice(["Male", "Female"], N)
senior_citizen = np.random.choice([0, 1], N, p=[0.84, 0.16])
partner = np.random.choice(["Yes", "No"], N, p=[0.48, 0.52])
dependents = np.random.choice(["Yes", "No"], N, p=[0.30, 0.70])

tenure = np.random.gamma(shape=2.0, scale=15, size=N).astype(int)
tenure = np.clip(tenure, 0, 72)

contract = np.random.choice(
    ["Month-to-month", "One year", "Two year"], N, p=[0.55, 0.24, 0.21]
)
payment_method = np.random.choice(
    ["Electronic check", "Mailed check", "Bank transfer (automatic)", "Credit card (automatic)"],
    N, p=[0.34, 0.23, 0.22, 0.21]
)
paperless_billing = np.random.choice(["Yes", "No"], N, p=[0.59, 0.41])

internet_service = np.random.choice(["DSL", "Fiber optic", "No"], N, p=[0.34, 0.44, 0.22])
phone_service = np.random.choice(["Yes", "No"], N, p=[0.90, 0.10])
multiple_lines = np.where(
    phone_service == "No", "No phone service",
    np.random.choice(["Yes", "No"], N, p=[0.42, 0.58])
)

def dep_service(base_p_yes):
    return np.where(
        internet_service == "No", "No internet service",
        np.random.choice(["Yes", "No"], N, p=[base_p_yes, 1 - base_p_yes])
    )

online_security = dep_service(0.29)
online_backup = dep_service(0.34)
device_protection = dep_service(0.34)
tech_support = dep_service(0.29)
streaming_tv = dep_service(0.38)
streaming_movies = dep_service(0.39)

# Monthly charges depend on services subscribed
base_charge = 18.0
charge = base_charge.__float__() + np.zeros(N)
charge += np.where(internet_service == "DSL", 25, 0)
charge += np.where(internet_service == "Fiber optic", 55, 0)
charge += np.where(phone_service == "Yes", 5, 0)
for svc in [online_security, online_backup, device_protection, tech_support, streaming_tv, streaming_movies]:
    charge += np.where(svc == "Yes", np.random.uniform(4, 8, N), 0)
monthly_charges = np.round(charge + np.random.normal(0, 3, N), 2)
monthly_charges = np.clip(monthly_charges, 18, 120)

total_charges = np.round(monthly_charges * tenure + np.random.normal(0, 20, N), 2)
total_charges = np.clip(total_charges, 0, None)

# --- Churn probability model (this is what creates realistic patterns) ---
logit = (
    -1.2
    + np.where(contract == "Month-to-month", 1.6, 0)
    + np.where(contract == "One year", 0.3, 0)
    + np.where(contract == "Two year", -1.4, 0)
    - 0.045 * tenure
    + 0.012 * (monthly_charges - 60)
    + np.where(internet_service == "Fiber optic", 0.55, 0)
    + np.where(payment_method == "Electronic check", 0.45, 0)
    + np.where(online_security == "No", 0.25, 0)
    + np.where(tech_support == "No", 0.25, 0)
    + np.where(senior_citizen == 1, 0.3, 0)
    + np.where(partner == "No", 0.15, 0)
    + np.random.normal(0, 0.6, N)  # noise
)
prob_churn = 1 / (1 + np.exp(-logit))
churn = np.where(np.random.uniform(0, 1, N) < prob_churn, "Yes", "No")

df = pd.DataFrame({
    "customerID": customer_id,
    "gender": gender,
    "SeniorCitizen": senior_citizen,
    "Partner": partner,
    "Dependents": dependents,
    "tenure": tenure,
    "PhoneService": phone_service,
    "MultipleLines": multiple_lines,
    "InternetService": internet_service,
    "OnlineSecurity": online_security,
    "OnlineBackup": online_backup,
    "DeviceProtection": device_protection,
    "TechSupport": tech_support,
    "StreamingTV": streaming_tv,
    "StreamingMovies": streaming_movies,
    "Contract": contract,
    "PaperlessBilling": paperless_billing,
    "PaymentMethod": payment_method,
    "MonthlyCharges": monthly_charges,
    "TotalCharges": total_charges,
    "Churn": churn,
})

# Introduce a few missing values in TotalCharges, like the real dataset has
missing_idx = np.random.choice(N, 11, replace=False)
df.loc[missing_idx, "TotalCharges"] = np.nan

out_path = "data/telco_churn.csv"
df.to_csv(out_path, index=False)
print(f"Saved {len(df)} rows to {out_path}")
print(df["Churn"].value_counts(normalize=True))
