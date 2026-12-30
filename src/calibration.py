"""Check whether predicted probabilities match what actually happens."""
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import brier_score_loss

from src.baseline import build_model, load_splits


def fit_boosting(X_train, y_train, X_new):
    """Train the boosting model and return probabilities for X_new."""
    text = X_train.select_dtypes(exclude="number").columns
    X_train = X_train.astype({c: "category" for c in text})
    X_new = X_new.astype({c: X_train[c].dtype for c in text})
    model = HistGradientBoostingClassifier(
        categorical_features="from_dtype", learning_rate=0.05, max_iter=1000,
        early_stopping=True, n_iter_no_change=50, random_state=42)
    return model.fit(X_train, y_train).predict_proba(X_new)[:, 1]


def risk_table(y, p):
    """Split applicants into 10 equal groups, from lowest to highest risk."""
    group = pd.qcut(pd.Series(p).rank(method="first"), 10, labels=range(1, 11))
    data = pd.DataFrame({"group": group, "predicted": p, "actual": y.to_numpy()})
    return data.groupby("group", observed=True)[["predicted", "actual"]].mean()


def main():
    X_train, X_val, _, y_train, y_val, _ = load_splits()
    logistic = build_model(X_train).fit(X_train, y_train)
    predictions = {
        "Logistic regression": logistic.predict_proba(X_val)[:, 1],
        "Boosting": fit_boosting(X_train, y_train, X_val),
    }

    plt.figure(figsize=(6, 5))
    for name, p in predictions.items():
        table = risk_table(y_val, p)
        print(f"\n{name}  (Brier score {brier_score_loss(y_val, p):.4f})")
        print(table.map(lambda v: f"{v:.1%}"))
        plt.plot(table["predicted"], table["actual"], marker="o", label=name)

    top = plt.xlim()[1]
    plt.plot([0, top], [0, top], "--", color="grey", label="Perfect")
    plt.xlabel("Predicted risk")
    plt.ylabel("Actual share with difficulties")
    plt.title("Calibration on validation data")
    plt.legend()
    Path("reports").mkdir(exist_ok=True)
    plt.savefig("reports/calibration.png", dpi=150, bbox_inches="tight")
    print("\nChart saved to reports/calibration.png")


if __name__ == "__main__":
    main()
