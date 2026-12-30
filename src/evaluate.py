"""Evaluate the selected gradient boosting model on untouched test data."""

from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import (
    roc_auc_score,
    average_precision_score,
    brier_score_loss
)

from src.baseline import load_splits


def main():
    X_train, X_val, X_test, y_train, y_val, y_test = load_splits()

    # Combine training and validation data
    import pandas as pd

    X_train_full = pd.concat([X_train, X_val])
    y_train_full = pd.concat([y_train, y_val])

    # Convert categorical columns
    text = X_train_full.select_dtypes(exclude="number").columns

    categories = {c: "category" for c in text}

    X_train_full = X_train_full.astype(categories)

    X_test = X_test.astype({
        c: X_train_full[c].dtype for c in text
    })

    # Train final model
    model = HistGradientBoostingClassifier(
        categorical_features="from_dtype",
        learning_rate=0.05,
        max_iter=242,
        early_stopping=False,
        random_state=42
    )

    model.fit(X_train_full, y_train_full)

    # Predict test data
    predictions = model.predict_proba(X_test)[:, 1]

    print("\nFINAL TEST RESULTS")
    print("----------------------------")

    print(f"ROC AUC: {roc_auc_score(y_test, predictions):.3f}")

    print(f"PR AUC: {average_precision_score(y_test, predictions):.3f}")

    print(f"Brier Score: {brier_score_loss(y_test, predictions):.4f}")

    print("----------------------------")


if __name__ == "__main__":
    main()
