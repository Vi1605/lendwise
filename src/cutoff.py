"""Compare approval cut-offs under assumed profit and loss."""
import numpy as np

from src.baseline import load_splits
from src.calibration import fit_boosting

MARGIN = 0.10   # assumed profit on a loan repaid without difficulties
LOSSES = [0.40, 0.50, 0.60]  # assumed loss on a loan with difficulties
CUTOFFS = [0.05, 0.08, 0.10, 0.12, 0.15, 0.20, 0.25, 0.30, 1.00]


def profit(y, p, amount, cutoff, loss):
    approved = p <= cutoff
    value = np.where(y == 1, -loss * amount, MARGIN * amount)
    return value[approved].sum(), approved


def main():
    X_train, X_val, _, y_train, y_val, _ = load_splits()
    p = fit_boosting(X_train, y_train, X_val)
    y, amount = y_val.to_numpy(), X_val["AMT_CREDIT"].to_numpy()
    everyone = {loss: profit(y, p, amount, 1.0, loss)[0] for loss in LOSSES}

    print("Cut-off  Approved  Difficulty rate | Profit vs approving everyone")
    print("                                   | " +
          "  ".join(f"loss {l:.0%}" for l in LOSSES))
    for c in CUTOFFS:
        _, approved = profit(y, p, amount, c, LOSSES[0])
        rate = y[approved].mean() if approved.any() else 0
        gains = [profit(y, p, amount, c, l)[0] / everyone[l] - 1 for l in LOSSES]
        print(f"{c:>6.0%}  {approved.mean():>8.0%}  {rate:>15.1%} | " +
              "  ".join(f"{g:>+8.1%}" for g in gains))


if __name__ == "__main__":
    main()
