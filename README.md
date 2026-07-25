# Customer Churn Prediction

Predict which customers are likely to stop using a service (churn), using
exploratory data analysis and classification models — built to satisfy the
internship project brief: EDA to find churn patterns, classification models
(Logistic Regression, Random Forest, XGBoost-style boosting), evaluated with
accuracy, recall, and ROC-AUC.

## Project structure

```
churn_project/
├── data/
│   ├── generate_data.py     # builds the dataset
│   └── telco_churn.csv      # the dataset itself
├── notebooks/
│   ├── 01_eda.py             # exploratory data analysis
│   └── 02_modeling.py        # preprocessing, training, evaluation
├── models/
│   └── churn_model.pkl       # best trained model (saved with joblib)
├── outputs/
│   ├── eda/                  # EDA charts
│   └── models/               # confusion matrices, ROC curves, comparisons
├── requirements.txt
└── README.md
```

## Dataset

This uses a **synthetic** telecom customer dataset with the same columns as
the well-known Kaggle "Telco Customer Churn" dataset (customer demographics,
account info, services subscribed, monthly/total charges, and a `Churn`
label). It's synthetic because this project was built in a sandboxed
environment with no internet access, so the real Kaggle CSV couldn't be
downloaded.

Importantly, the generator (`data/generate_data.py`) doesn't just randomize
values — it bakes in the same real-world relationships analysts find in the
actual data (month-to-month contracts churn more, fiber customers churn
more, tenure reduces churn risk, etc.), so every downstream step behaves
the way it would on the real dataset.

**To use the real dataset:** download it from
[Kaggle](https://www.kaggle.com/datasets/blastchar/telco-customer-churn),
save it as `data/telco_churn.csv`, and skip `generate_data.py`. Column names
match, so nothing else changes.

## How to run it

```bash
pip install -r requirements.txt

# 1. Generate the dataset (skip if using the real Kaggle CSV)
python data/generate_data.py

# 2. Run EDA — saves charts to outputs/eda/
python notebooks/01_eda.py

# 3. Train and evaluate models — saves charts to outputs/models/,
#    saves the best model to models/churn_model.pkl
python notebooks/02_modeling.py
```

## Process

**1. Data generation / loading.**
Loaded the dataset and checked shape, dtypes, and missing values.
`TotalCharges` had a handful of missing/blank values, handled later with
median imputation — this mirrors the real dataset, which has the same
quirk.

**2. Exploratory Data Analysis (`01_eda.py`).**
Looked at the overall churn rate, then broke it down by the variables most
likely to matter: contract type, tenure, monthly charges, internet service,
and payment method. Key patterns found:
- **Contract type is the strongest signal.** Month-to-month customers churn
  at roughly 4-8x the rate of two-year contract customers.
- **Fiber optic internet customers churn more** than DSL or no-internet
  customers — likely tied to higher price sensitivity.
- **Electronic check payers churn more** than customers on automatic
  payment methods.
- **Short tenure correlates strongly with churn** — new customers are the
  highest-risk group.

**3. Preprocessing.**
Split features into numeric (`tenure`, `MonthlyCharges`, `TotalCharges`,
`SeniorCitizen`) and categorical (everything else). Built a
`ColumnTransformer` pipeline: median imputation + standard scaling for
numeric columns, most-frequent imputation + one-hot encoding for
categorical columns. Used an 80/20 stratified train/test split since churn
classes are imbalanced (~34% churn).

**4. Modeling (`02_modeling.py`).**
Trained three classifiers inside the same preprocessing pipeline:
- **Logistic Regression** (`class_weight="balanced"`, to counter class
  imbalance)
- **Random Forest** (300 trees, max depth 8, balanced class weights)
- **Gradient Boosting** (a scikit-learn boosting model used as a stand-in
  for XGBoost, since this sandbox couldn't pip-install `xgboost` — see the
  note at the bottom of `02_modeling.py` for the two-line swap to real
  XGBoost)

**5. Evaluation.**
Compared all three models on accuracy, precision, recall, F1, and ROC-AUC.
Recall on the "Churn" class matters most here — missing a customer who's
about to churn is more costly than a false alarm — so that was weighted
heavily when picking the best model. Generated confusion matrices and an
ROC curve comparison for all three models, plus a Random Forest feature
importance chart to sanity-check that the model is learning the same
patterns the EDA found.

**6. Model selection.**
The best model by ROC-AUC is automatically saved to `models/churn_model.pkl`
via `joblib`, ready to be loaded and used for predictions on new customers.

## Results (on this synthetic dataset)

| Model | Accuracy | Precision | Recall | F1 | ROC-AUC |
|---|---|---|---|---|---|
| Logistic Regression | 0.731 | 0.580 | 0.765 | 0.660 | **0.820** |
| Random Forest | 0.720 | 0.572 | 0.710 | 0.634 | 0.809 |
| Gradient Boosting | 0.753 | 0.667 | 0.551 | 0.604 | 0.806 |

Logistic Regression had the best ROC-AUC and the best recall on churners,
so it was selected as the final model — a reminder that simpler models
often win on tabular business data like this.
## Author

Komal Ram
GitHub: https://github.com/Komalram345
## Next steps / possible extensions
- Swap in the real Kaggle dataset for a real-world result.
- Hyperparameter tuning with `GridSearchCV` / `RandomizedSearchCV`.
- Try SMOTE or other resampling instead of `class_weight="balanced"`.
- Build a simple Streamlit or Flask app around `models/churn_model.pkl` for
  live predictions.
