"""Explore model outcomes across gender groups on validation data."""

import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier

from src.baseline import load_splits

CUTOFF = 0.20


def main():
    X_train, X_val, _, y_train, y_val, _ = load_splits()

    # Load original gender labels for auditing only
    raw = pd.read_csv(
        "data/application_train.csv",
        usecols=["CODE_GENDER"]
    )

    gender = raw.loc[X_val.index, "CODE_GENDER"]

    # Prepare categorical features
    text = X_train.select_dtypes(exclude="number").columns
    categories = {c: "category" for c in text}

    X_train = X_train.astype(categories)
    X_val = X_val.astype({
        c: X_train[c].dtype for c in text
    })

    # Train the model
    model = HistGradientBoostingClassifier(
        categorical_features="from_dtype",
        learning_rate=0.05,
        max_iter=242,
        early_stopping=False,
        random_state=42
    )

    model.fit(X_train, y_train)

    probabilities = model.predict_proba(X_val)[:, 1]

    results = pd.DataFrame({
        "gender": gender.to_numpy(),
        "actual": y_val.to_numpy(),
        "approved": probabilities <= CUTOFF
    })

    print("\nFAIRNESS ANALYSIS")
    print("----------------------------")

    for group, data in results.groupby("gender"):
        approval_rate = data["approved"].mean()
        difficulty_rate = data["actual"].mean()

        # Among applicants who actually had difficulties,
        # how many were incorrectly classified as lower risk?
        difficulties = data[data["actual"] == 1]

        false_negative_rate = (
            difficulties["approved"].mean()
            if len(difficulties) > 0
            else float("nan")
        )

        print(f"\nGroup: {group}")
        print(f"Applicants: {len(data):,}")
        print(f"Approval rate: {approval_rate:.1%}")
        print(f"Actual difficulty rate: {difficulty_rate:.1%}")
        print(f"False negative rate: {false_negative_rate:.1%}")


if __name__ == "__main__":
    main()
