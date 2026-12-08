

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error

from src.config import (
    FEATURE_SETS,
    FINAL_FEATURE_SET,
    PASS_MARK,
    RANDOM_STATE,
    REPORTS_DIR,
    RULE_COLUMNS,
)


def plot_cv_comparison(table):
    """Save chart 04: cross-validated MAE of every model for each feature set."""
    REPORTS_DIR.mkdir(exist_ok=True)

    is_rule = table["Model"].str.startswith("Rule")
    models = list(table.loc[~is_rule, "Model"].unique())
    sets = list(FEATURE_SETS)
    width = 0.8 / len(sets)
    centre = width * (len(sets) - 1) / 2

    fig, ax = plt.subplots(figsize=(11, 6))
    for i, feature_set in enumerate(sets):
        rows = (
            table[(table["Set"] == feature_set) & ~is_rule]
            .set_index("Model")
            .loc[models]
        )
        positions = [p + i * width for p in range(len(models))]
        ax.bar(
            positions,
            rows["MAE"],
            width=width,
            yerr=rows["MAE std"],
            capsize=3,
            label=f"Set {feature_set}",
        )

    for _, row in table[is_rule].iterrows():
        ax.axhline(row["MAE"], linestyle="--", color="black", linewidth=1)
        ax.text(
            len(models) - 0.5,
            row["MAE"],
            f"{row['Model']} (Set {row['Set']})",
            va="bottom",
            ha="right",
            fontsize=8,
            bbox={"facecolor": "white", "edgecolor": "none", "alpha": 0.85},
        )

    ax.set_xticks([p + centre for p in range(len(models))])
    ax.set_xticklabels(models, rotation=15)
    ax.set_ylabel("MAE in grade points (lower is better)")
    ax.set_title("Cross-validated MAE by model and feature set (train data only)")
    ax.legend()
    fig.tight_layout()

    path = REPORTS_DIR / "04_cv_comparison.png"
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print("Saved:", path)


def bootstrap_interval(values, repeats=2000):
    """Return a 95% interval for the mean by resampling the values with replacement."""
    rng = np.random.default_rng(RANDOM_STATE)
    values = np.asarray(values)
    means = [
        rng.choice(values, size=len(values), replace=True).mean()
        for _ in range(repeats)
    ]
    return float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def evaluate_on_test(model, X_test, y_test, y_train, cut):
    """Score the already fitted final model on the test part. Use this once only."""
    predictions = model.predict(X_test)
    actual = y_test.to_numpy()
    errors = np.abs(actual - predictions)
    is_zero = actual == 0
    is_fail = actual < PASS_MARK
    flagged = predictions < cut

    dummy_predictions = np.full(len(actual), y_train.mean())
    column = RULE_COLUMNS.get(FINAL_FEATURE_SET)

    return {
        "predictions": predictions,
        "n_test": len(actual),
        "mae": float(errors.mean()),
        "mae_interval": bootstrap_interval(errors),
        "rmse": float(root_mean_squared_error(actual, predictions)),
        "r2": float(r2_score(actual, predictions)),
        "n_zero": int(is_zero.sum()),
        "mae_zero": float(errors[is_zero].mean()) if is_zero.any() else float("nan"),
        "mae_other": float(errors[~is_zero].mean()),
        "dummy_mae": float(mean_absolute_error(actual, dummy_predictions)),
        "rule_column": column,
        "rule_mae": (
            float(mean_absolute_error(actual, X_test[column]))
            if column is not None
            else None
        ),
        "n_fail": int(is_fail.sum()),
        "n_flagged": int(flagged.sum()),
        "share_flagged": float(flagged.mean()),
        "recall": float(flagged[is_fail].mean()),
        "precision": (
            float(is_fail[flagged].mean()) if flagged.any() else float("nan")
        ),
    }


def plot_predicted_vs_actual(y_test, predictions, mae):
    """Save chart 05: predicted against actual G3 on the test part."""
    REPORTS_DIR.mkdir(exist_ok=True)
    actual = y_test.to_numpy()
    is_zero = actual == 0

    fig, ax = plt.subplots(figsize=(7, 7))
    ax.scatter(
        predictions[~is_zero], actual[~is_zero], alpha=0.6, label="Other students"
    )
    ax.scatter(
        predictions[is_zero],
        actual[is_zero],
        color="red",
        alpha=0.8,
        label="Students with G3 = 0",
    )
    ax.plot([0, 20], [0, 20], color="black", linestyle="--", label="Perfect prediction")
    ax.axvline(PASS_MARK, color="grey", linestyle=":")
    ax.axhline(PASS_MARK, color="grey", linestyle=":", label=f"Pass mark ({PASS_MARK})")
    ax.set_xlabel("Predicted G3")
    ax.set_ylabel("Actual G3")
    ax.set_title(f"Predicted vs actual G3 on the test set (MAE {mae:.2f})")
    ax.legend()
    fig.tight_layout()

    path = REPORTS_DIR / "05_predicted_vs_actual.png"
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print("Saved:", path)


def plot_residuals(y_test, predictions):
    """Save chart 06: the error (actual minus predicted) on the test part."""
    REPORTS_DIR.mkdir(exist_ok=True)
    actual = y_test.to_numpy()
    residuals = actual - predictions
    is_zero = actual == 0

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.scatter(
        predictions[~is_zero], residuals[~is_zero], alpha=0.6, label="Other students"
    )
    ax.scatter(
        predictions[is_zero],
        residuals[is_zero],
        color="red",
        alpha=0.8,
        label="Students with G3 = 0",
    )
    ax.axhline(0, color="black", linestyle="--")
    ax.set_xlabel("Predicted G3")
    ax.set_ylabel("Error (actual minus predicted)")
    ax.set_title("Prediction errors on the test set")
    ax.legend()
    fig.tight_layout()

    path = REPORTS_DIR / "06_residuals.png"
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print("Saved:", path)

