"""Gradient boosting model, compared on the same validation data as the baseline."""
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import average_precision_score, roc_auc_score

from src.baseline import load_splits


def main():
    X_train, X_val, _, y_train, y_val, _ = load_splits()
    text = X_train.select_dtypes(exclude="number").columns
    categories = {c: "category" for c in text}
    X_train = X_train.astype(categories)
    # use the training categories, so validation is encoded the same way
    X_val = X_val.astype({c: X_train[c].dtype for c in text})

    model = HistGradientBoostingClassifier(
        categorical_features="from_dtype", learning_rate=0.05, max_iter=1000,
        early_stopping=True, n_iter_no_change=50, random_state=42)
    model.fit(X_train, y_train)
    p = model.predict_proba(X_val)[:, 1]
    print(f"Trees used: {model.n_iter_}")
    print(f"Validation ROC AUC: {roc_auc_score(y_val, p):.3f}  (baseline 0.745)")
    print(f"Validation PR AUC:  {average_precision_score(y_val, p):.3f}  (baseline 0.227)")


if __name__ == "__main__":
    main()
