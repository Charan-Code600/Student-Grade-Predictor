


import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import seaborn as sns

from src.config import PASS_MARK, REPORTS_DIR, TARGET_COLUMN


def audit_data(df):
    """Print a basic audit of the raw data."""
    target = df[TARGET_COLUMN]

    print("Rows:", len(df), "| Columns:", df.shape[1])
    print("Missing values (total):", int(df.isna().sum().sum()))
    print("Duplicate rows:", int(df.duplicated().sum()))

    print("\nColumn types:")
    print(df.dtypes.value_counts().to_string())

    print("\nG3 summary:")
    print(target.describe().round(2).to_string())
    print("Rows with G3 == 0:", int((target == 0).sum()))

    zero_rows = df[target == 0]
    print(
        "Mean G1 / G2 in the G3 == 0 rows:",
        round(zero_rows["G1"].mean(), 2),
        "/",
        round(zero_rows["G2"].mean(), 2),
    )

    passed = int((target >= PASS_MARK).sum())
    print(f"Passed (G3 >= {PASS_MARK}):", passed, "| Failed:", len(df) - passed)

    print("\nValues in the failures column:")
    print(df["failures"].value_counts().sort_index().to_string())

    print("\nCorrelation with G3:")
    print(df[["G1", "G2"]].corrwith(target).round(3).to_string())

    dummy_mae = (target - target.mean()).abs().mean()
    print("\nRough dummy MAE (all data, always guess the mean):", round(dummy_mae, 3))


def plot_target_distribution(df):
    """Save chart 01: how the final grade G3 is distributed."""
    REPORTS_DIR.mkdir(exist_ok=True)

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.hist(df[TARGET_COLUMN], bins=range(0, 22), edgecolor="black")
    ax.axvline(PASS_MARK, color="red", linestyle="--", label=f"Pass mark ({PASS_MARK})")
    ax.set_title("Distribution of the final grade (G3)")
    ax.set_xlabel("G3 (0 to 20)")
    ax.set_ylabel("Number of students")
    ax.legend()
    fig.tight_layout()

    path = REPORTS_DIR / "01_target_distribution.png"
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print("Saved:", path)


def plot_features_vs_target(df):
    """Save chart 02: G3 grouped by failures, studytime and higher."""
    REPORTS_DIR.mkdir(exist_ok=True)

    fig, axes = plt.subplots(1, 3, figsize=(14, 5))
    for ax, column in zip(axes, ["failures", "studytime", "higher"]):
        sns.boxplot(data=df, x=column, y=TARGET_COLUMN, ax=ax)
        ax.set_title(f"G3 by {column}")
    fig.tight_layout()

    path = REPORTS_DIR / "02_features_vs_target.png"
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print("Saved:", path)


def plot_prior_grades_vs_target(df):
    """Save chart 03: G1 and G2 against G3, which shows the leakage risk."""
    REPORTS_DIR.mkdir(exist_ok=True)

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    for ax, column in zip(axes, ["G1", "G2"]):
        correlation = df[column].corr(df[TARGET_COLUMN])
        ax.scatter(df[column], df[TARGET_COLUMN], alpha=0.4)
        ax.plot([0, 20], [0, 20], color="red", linestyle="--", label=f"G3 = {column}")
        ax.set_title(f"{column} vs G3 (correlation {correlation:.3f})")
        ax.set_xlabel(column)
        ax.set_ylabel("G3")
        ax.legend()
    fig.tight_layout()

    path = REPORTS_DIR / "03_prior_grades_vs_target.png"
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print("Saved:", path)

