


import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.model_selection import KFold, cross_val_predict

from src.config import (
    AT_RISK_TARGET_RECALL,
    CV_SPLITS,
    ERROR_RANGE_PERCENTILE,
    EXCLUDED_FEATURES,
    PASS_MARK,
    RANDOM_STATE,
    REPORTS_DIR,
)
from src.train import build_final_model


def error_range_check(X_train, y_train):
    """Measure the typical error and choose the at-risk cut on the train part only.

    Every student is predicted by a model that never saw that student
    (out-of-fold). The test part is not used here.
    """
    cv = KFold(n_splits=CV_SPLITS, shuffle=True, random_state=RANDOM_STATE)
    predictions = cross_val_predict(build_final_model(), X_train, y_train, cv=cv)

    actual = y_train.to_numpy()
    errors = np.abs(actual - predictions)
    is_fail = actual < PASS_MARK
    is_zero = actual == 0

    rows = []
    for i in range(101):
        cut = round(5 + 0.1 * i, 1)
        flagged = predictions < cut
        rows.append(
            {
                "Cut": cut,
                "Recall": flagged[is_fail].mean(),
                "Precision": is_fail[flagged].mean() if flagged.any() else float("nan"),
                "Share flagged": flagged.mean(),
            }
        )
    table = pd.DataFrame(rows)
    chosen = table[table["Recall"] >= AT_RISK_TARGET_RECALL].iloc[0]

    return {
        "mae": float(errors.mean()),
        "mae_zero": float(errors[is_zero].mean()),
        "n_zero": int(is_zero.sum()),
        "mae_other": float(errors[~is_zero].mean()),
        "error_range": float(np.percentile(errors, ERROR_RANGE_PERCENTILE)),
        "n_fail": int(is_fail.sum()),
        "cut": float(chosen["Cut"]),
        "recall": float(chosen["Recall"]),
        "precision": float(chosen["Precision"]),
        "share_flagged": float(chosen["Share flagged"]),
        "curve": table[table["Cut"].isin([8.0, 9.0, 10.0, 11.0, 12.0, 13.0])],
    }


def rule_at_risk_check(X, y, column):
    """Score the simple rule 'flag the student if an earlier grade is below the pass mark'."""
    flagged = (X[column] < PASS_MARK).to_numpy()
    is_fail = (y < PASS_MARK).to_numpy()
    return {
        "n_fail": int(is_fail.sum()),
        "caught": int((flagged & is_fail).sum()),
        "n_flagged": int(flagged.sum()),
        "share_flagged": float(flagged.mean()),
        "recall": float(flagged[is_fail].mean()),
        "precision": float(is_fail[flagged].mean()) if flagged.any() else float("nan"),
    }


def show_test_errors(df, y_test, predictions, how_many=10):
    """Return the test students with the biggest errors, with a few useful columns."""
    table = df.loc[y_test.index, ["G1", "failures", "absences", "studytime", "higher"]].copy()
    table["Actual G3"] = y_test
    table["Predicted"] = predictions.round(2)
    table["Error"] = (y_test - predictions).round(2)
    table["Abs error"] = table["Error"].abs()
    return table.sort_values("Abs error", ascending=False).head(how_many)


def group_error_audit(df, X_train, y_train, cut):
    """Compare the out-of-fold errors between groups of train students (chart 08)."""
    cv = KFold(n_splits=CV_SPLITS, shuffle=True, random_state=RANDOM_STATE)
    predictions = cross_val_predict(build_final_model(), X_train, y_train, cv=cv)

    actual = y_train.to_numpy()
    errors = np.abs(actual - predictions)
    is_fail = actual < PASS_MARK
    is_zero = actual == 0
    flagged = predictions < cut
    info = df.loc[X_train.index]

    groups = []
    for column in EXCLUDED_FEATURES + ["school", "address"]:
        for value in sorted(info[column].unique()):
            groups.append((f"{column} = {value}", (info[column] == value).to_numpy()))
    groups.append(("G3 = 0", is_zero))
    groups.append(("G3 > 0", ~is_zero))
    groups.append(("absences = 0", (info["absences"] == 0).to_numpy()))
    groups.append(("absences > 0", (info["absences"] > 0).to_numpy()))
    groups.append((f"G1 < {PASS_MARK}", (info["G1"] < PASS_MARK).to_numpy()))
    groups.append((f"G1 >= {PASS_MARK}", (info["G1"] >= PASS_MARK).to_numpy()))

    rows = []
    for name, mask in groups:
        fails = is_fail & mask
        rows.append(
            {
                "Group": name,
                "Students": int(mask.sum()),
                "MAE": errors[mask].mean(),
                "Error range": np.percentile(errors[mask], ERROR_RANGE_PERCENTILE),
                "Mean error": (actual - predictions)[mask].mean(),
                "Real fail rate": is_fail[mask].mean(),
                "Share G3 = 0": is_zero[mask].mean(),
                "Flagged rate": flagged[mask].mean(),
                "Recall": flagged[fails].mean() if fails.any() else float("nan"),
            }
        )
    table = pd.DataFrame(rows)

    REPORTS_DIR.mkdir(exist_ok=True)
    labels = [f"{name} (n={n})" for name, n in zip(table["Group"], table["Students"])]
    fig, ax = plt.subplots(figsize=(9, 6.5))
    ax.barh(labels, table["MAE"])
    ax.axvline(
        errors.mean(),
        color="black",
        linestyle="--",
        label=f"All train students ({errors.mean():.2f})",
    )
    ax.invert_yaxis()
    ax.set_xlabel("MAE in grade points (out-of-fold, train students)")
    ax.set_title("Prediction error by group")
    ax.legend()
    fig.tight_layout()

    path = REPORTS_DIR / "08_group_errors.png"
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print("Saved:", path)
    return table

