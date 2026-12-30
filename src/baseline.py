"""Baseline: logistic regression to predict repayment difficulties."""
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


def load_splits():
    df = pd.read_csv("data/application_train.csv")
    # 365243 is a placeholder in this column, not a real number of days
    df["DAYS_EMPLOYED"] = df["DAYS_EMPLOYED"].replace(365243, np.nan)
    y = df["TARGET"]
    # gender is left out of the model; keep the raw file for fairness checks
    X = df.drop(columns=["TARGET", "SK_ID_CURR", "CODE_GENDER"])
    X_train, X_rest, y_train, y_rest = train_test_split(
        X, y, test_size=0.4, stratify=y, random_state=42)
    X_val, X_test, y_val, y_test = train_test_split(
        X_rest, y_rest, test_size=0.5, stratify=y_rest, random_state=42)
    return X_train, X_val, X_test, y_train, y_val, y_test


def build_model(X):
    numeric = X.select_dtypes(include="number").columns
    text = X.columns.difference(numeric)
    prepare = ColumnTransformer([
        ("num", make_pipeline(SimpleImputer(strategy="median", add_indicator=True),
                              StandardScaler()), numeric),
        ("cat", make_pipeline(SimpleImputer(strategy="most_frequent"),
                              OneHotEncoder(handle_unknown="ignore")), text),
    ])
    return make_pipeline(prepare, LogisticRegression(max_iter=1000))


def main():
    X_train, X_val, _, y_train, y_val, _ = load_splits()
    model = build_model(X_train).fit(X_train, y_train)
    p = model.predict_proba(X_val)[:, 1]
    print(f"Validation ROC AUC: {roc_auc_score(y_val, p):.3f}  (guessing = 0.500)")
    print(f"Validation PR AUC:  {average_precision_score(y_val, p):.3f}  "
          f"(guessing = {y_val.mean():.3f})")


if __name__ == "__main__":
    main()
