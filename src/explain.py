

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import pandas as pd
from sklearn.inspection import permutation_importance

from src.config import FINAL_FEATURE_SET, FINAL_MODEL_NAME, RANDOM_STATE, REPORTS_DIR


def feature_importance(model, X_test, y_test, repeats=30):
    """Measure how much the test MAE gets worse when one column is shuffled."""
    result = permutation_importance(
        model,
        X_test,
        y_test,
        scoring="neg_mean_absolute_error",
        n_repeats=repeats,
        random_state=RANDOM_STATE,
    )
    table = pd.DataFrame(
        {
            "Feature": X_test.columns,
            "Importance": result.importances_mean,
            "Std": result.importances_std,
        }
    )
    table = table.sort_values("Importance", ascending=False).reset_index(drop=True)

    REPORTS_DIR.mkdir(exist_ok=True)
    top = table.head(15).iloc[::-1]
    fig, ax = plt.subplots(figsize=(9, 6))
    ax.barh(top["Feature"], top["Importance"], xerr=top["Std"], capsize=3)
    ax.axvline(0, color="black", linewidth=1)
    ax.set_xlabel("Increase in test MAE when the column is shuffled (grade points)")
    ax.set_title(
        f"Permutation importance ({FINAL_MODEL_NAME}, Set {FINAL_FEATURE_SET})"
    )
    fig.tight_layout()

    path = REPORTS_DIR / "07_feature_importance.png"
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print("Saved:", path)
    return table

