"""Calculate feature importance for the gradient boosting model."""

import pandas as pd
import matplotlib.pyplot as plt

from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.inspection import permutation_importance

from src.baseline import load_splits


def main():
    X_train, X_val, _, y_train, y_val, _ = load_splits()

    text = X_train.select_dtypes(exclude="number").columns
    categories = {c: "category" for c in text}

    X_train = X_train.astype(categories)
    X_val = X_val.astype({
        c: X_train[c].dtype for c in text
    })

    model = HistGradientBoostingClassifier(
        categorical_features="from_dtype",
        learning_rate=0.05,
        max_iter=242,
        early_stopping=False,
        random_state=42
    )

    model.fit(X_train, y_train)

    # Use a sample to make calculation faster
    X_sample = X_val.sample(n=5000, random_state=42)
    y_sample = y_val.loc[X_sample.index]

    result = permutation_importance(
        model,
        X_sample,
        y_sample,
        scoring="roc_auc",
        n_repeats=3,
        random_state=42,
        n_jobs=1
    )

    importance = pd.Series(
        result.importances_mean,
        index=X_sample.columns
    ).sort_values(ascending=False)

    print("\nTOP 15 IMPORTANT FEATURES")
    print(importance.head(15))

    # Plot results
    plt.figure(figsize=(9, 6))
    importance.head(15).sort_values().plot(kind="barh")

    plt.title("Top 15 Features Influencing Credit Risk Predictions")
    plt.xlabel("Decrease in ROC AUC when feature is shuffled")
    plt.tight_layout()

    plt.savefig("reports/feature_importance.png", dpi=150)

    print("\nChart saved to reports/feature_importance.png")


if __name__ == "__main__":
    main()
