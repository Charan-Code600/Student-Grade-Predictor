



import numpy as np

from src.config import (
    AT_RISK_TARGET_RECALL,
    CV_REPEATS,
    CV_SPLITS,
    FEATURE_SETS,
    FINAL_FEATURE_SET,
    FINAL_MODEL_NAME,
    NESTED_REPEATS,
    PASS_MARK,
    PREDICT_FEATURES,
    RULE_COLUMNS,
)
from src.data_loader import check_columns, load_data
from src.eda import (
    audit_data,
    plot_features_vs_target,
    plot_prior_grades_vs_target,
    plot_target_distribution,
)
from src.error_analysis import (
    error_range_check,
    group_error_audit,
    rule_at_risk_check,
    show_test_errors,
)
from src.evaluate import (
    evaluate_on_test,
    plot_cv_comparison,
    plot_predicted_vs_actual,
    plot_residuals,
)
from src.explain import feature_importance
from src.predict import ask_student, predict_student
from src.preprocess import build_preprocessor, select_features, split_data
from src.train import (
    build_final_model,
    compare_feature_sets,
    load_model,
    nested_cv,
    save_model,
)

MENU = """
Student Grade Predictor
  1. Train the model, check it on the test students and save it
  2. Predict the grade of one student
  3. Show information about the saved model
  4. Compare models and tune them (slow)
  5. Data audit, charts and preprocessing check
  6. Error analysis and group audit
  7. Error range and at-risk cut
  8. Feature importance
  0. Exit
"""


def show_audit_and_eda(df):
    audit_data(df)
    print()
    plot_target_distribution(df)
    plot_features_vs_target(df)
    plot_prior_grades_vs_target(df)


def show_preprocessing_check(df):
    for feature_set in FEATURE_SETS:
        X, y = select_features(df, feature_set)
        X_train, X_test, y_train, y_test = split_data(X, y)

        preprocessor = build_preprocessor(feature_set)
        X_train_t = preprocessor.fit_transform(X_train)
        X_test_t = preprocessor.transform(X_test)
        scaler = preprocessor.named_transformers_["numeric"].named_steps["scaler"]

        print(f"\nSet {feature_set}:")
        print("  X:", X.shape, "| train:", X_train.shape, "| test:", X_test.shape)
        print(
            "  Pass rate train / test:",
            round((y_train >= PASS_MARK).mean(), 4),
            "/",
            round((y_test >= PASS_MARK).mean(), 4),
        )
        print("  First train row numbers:", list(X_train.index[:5]))
        print("  Columns after preprocessing:", X_train_t.shape[1], "/", X_test_t.shape[1])
        print(
            "  NaN after preprocessing (train / test):",
            int(np.isnan(X_train_t).sum()),
            "/",
            int(np.isnan(X_test_t).sum()),
        )
        print(
            "  Age mean learned by the scaler:",
            round(scaler.mean_[0], 4),
            "| train age mean:",
            round(X_train["age"].mean(), 4),
            "| test age mean:",
            round(X_test["age"].mean(), 4),
        )


def show_model_comparison(df):
    print(
        f"Comparing models with repeated {CV_SPLITS}-fold CV "
        f"({CV_REPEATS} repeats) on the train part only. This takes a while..."
    )
    table = compare_feature_sets(df)
    table = table.sort_values(["Set", "MAE"]).reset_index(drop=True)
    print(table.round(3).to_string(index=False))
    plot_cv_comparison(table)


def show_nested_cv(df):
    X, y = select_features(df, FINAL_FEATURE_SET)
    X_train, _, y_train, _ = split_data(X, y)
    print(
        f"\nNested CV on Set {FINAL_FEATURE_SET}, train part only "
        f"(outer {CV_SPLITS}-fold, {NESTED_REPEATS} repeats). "
        "This takes several minutes..."
    )
    summary = nested_cv(X_train, y_train, FINAL_FEATURE_SET)
    for _, row in summary.iterrows():
        print(f"\n{row['Model']}")
        print(
            "  default MAE:",
            round(row["Default MAE"], 3),
            "| tuned MAE:",
            round(row["Tuned MAE"], 3),
        )
        print("  tuned better/same/worse:", row["Better/same/worse"])
        print(
            "  most chosen setting:",
            row["Most chosen"],
            "| different settings chosen:",
            row["Settings seen"],
        )


def show_error_range(df):
    X, y = select_features(df, FINAL_FEATURE_SET)
    X_train, _, y_train, _ = split_data(X, y)
    result = error_range_check(X_train, y_train)

    print(
        f"Out-of-fold check on the train part "
        f"(Set {FINAL_FEATURE_SET}, {FINAL_MODEL_NAME}, {CV_SPLITS}-fold):"
    )
    print("  MAE (all train students):", round(result["mae"], 3))
    print(
        f"  MAE on the {result['n_zero']} students with G3 == 0:",
        round(result["mae_zero"], 3),
    )
    print("  MAE on all the other students:", round(result["mae_other"], 3))
    print("  80% of students have an error below:", round(result["error_range"], 2))

    caught = round(result["recall"] * result["n_fail"])
    print(f"\nAt-risk cut (target: catch at least {AT_RISK_TARGET_RECALL:.0%} of failures):")
    print(f"  Real failures in train: {result['n_fail']}")
    print(
        f"  Chosen cut: predicted G3 < {result['cut']} | caught {caught} | "
        f"recall {result['recall']:.3f} | precision {result['precision']:.3f} | "
        f"students flagged {result['share_flagged']:.1%}"
    )

    column = RULE_COLUMNS.get(FINAL_FEATURE_SET)
    if column is not None:
        rule = rule_at_risk_check(X_train, y_train, column)
        print(f"\nSimple rule for comparison (flag the student if {column} < {PASS_MARK}):")
        print(
            f"  caught {rule['caught']} | recall {rule['recall']:.3f} | "
            f"precision {rule['precision']:.3f} | "
            f"students flagged {rule['n_flagged']} ({rule['share_flagged']:.1%})"
        )

    print("\nOther cuts for comparison:")
    print(result["curve"].round(3).to_string(index=False))


def show_test_evaluation(df):
    X, y = select_features(df, FINAL_FEATURE_SET)
    X_train, X_test, y_train, y_test = split_data(X, y)

    cut = error_range_check(X_train, y_train)["cut"]
    model = build_final_model()
    model.fit(X_train, y_train)
    result = evaluate_on_test(model, X_test, y_test, y_train, cut)

    low, high = result["mae_interval"]
    print(
        f"Test set result (Set {FINAL_FEATURE_SET}, {FINAL_MODEL_NAME}, "
        "trained on the train part only):"
    )
    print(f"  Test students: {result['n_test']}")
    print(f"  MAE: {result['mae']:.3f} (95% bootstrap interval {low:.3f} to {high:.3f})")
    print(f"  RMSE: {result['rmse']:.3f} | R2: {result['r2']:.3f}")
    print(
        f"  MAE on the {result['n_zero']} students with G3 == 0:",
        round(result["mae_zero"], 3),
        "| on the other students:",
        round(result["mae_other"], 3),
    )
    print(f"  Dummy (train mean) MAE on the same students: {result['dummy_mae']:.3f}")
    if result["rule_mae"] is not None:
        print(f"  Rule G3 = {result['rule_column']} MAE: {result['rule_mae']:.3f}")

    caught = round(result["recall"] * result["n_fail"])
    print(f"\nAt-risk list (cut chosen on train: predicted G3 < {cut}):")
    print(f"  Real failures in test: {result['n_fail']}")
    print(
        f"  Students flagged: {result['n_flagged']} ({result['share_flagged']:.1%}) | "
        f"caught {caught} | recall {result['recall']:.3f} | "
        f"precision {result['precision']:.3f}"
    )

    column = RULE_COLUMNS.get(FINAL_FEATURE_SET)
    if column is not None:
        rule = rule_at_risk_check(X_test, y_test, column)
        print(f"  Simple rule (flag the student if {column} < {PASS_MARK}):")
        print(
            f"  students flagged {rule['n_flagged']} ({rule['share_flagged']:.1%}) | "
            f"caught {rule['caught']} | recall {rule['recall']:.3f} | "
            f"precision {rule['precision']:.3f}"
        )

    plot_predicted_vs_actual(y_test, result["predictions"], result["mae"])
    plot_residuals(y_test, result["predictions"])


def show_error_analysis(df):
    X, y = select_features(df, FINAL_FEATURE_SET)
    X_train, X_test, y_train, y_test = split_data(X, y)
    cut = error_range_check(X_train, y_train)["cut"]

    model = build_final_model()
    model.fit(X_train, y_train)
    predictions = model.predict(X_test)

    print("The 10 biggest errors on the test students:")
    print(show_test_errors(df, y_test, predictions).to_string())

    zero = (y_test == 0).to_numpy()
    print(
        f"\nOf the {int(zero.sum())} test students with G3 == 0, "
        f"{int((predictions[zero] < cut).sum())} were on the at-risk list "
        f"(predicted G3 < {cut})."
    )

    print("\nGroup audit on the train students (out-of-fold predictions):")
    table = group_error_audit(df, X_train, y_train, cut)
    print(table.round(3).to_string(index=False))


def show_feature_importance(df):
    X, y = select_features(df, FINAL_FEATURE_SET)
    X_train, X_test, y_train, y_test = split_data(X, y)

    model = build_final_model()
    model.fit(X_train, y_train)

    print(
        f"Permutation importance on the test students "
        f"(Set {FINAL_FEATURE_SET}, {FINAL_MODEL_NAME}, 30 repeats):"
    )
    table = feature_importance(model, X_test, y_test)
    print(table.head(15).round(4).to_string(index=False))


def show_prediction(result):
    if result["problems"]:
        print("  Cannot predict:")
        for problem in result["problems"]:
            print("   -", problem)
        return

    print(
        f"  Predicted G3: {result['predicted']:.1f} "
        f"(80% of students are off by less than this range: "
        f"{result['low']:.1f} to {result['high']:.1f})"
    )
    if result["at_risk"]:
        print(f"  AT-RISK: the predicted G3 is below {result['cut']}")
    else:
        print(f"  Not on the at-risk list (the cut is {result['cut']})")
    print(f"  {result['filled']} other columns used typical values of the training students.")
    for note in result["notes"]:
        print("  Note:", note)


def load_saved_model():
    try:
        return load_model()
    except FileNotFoundError as error:
        print(error)
        print("Run option 1 first.")
        return None


def train_and_save(df):
    X, y = select_features(df, FINAL_FEATURE_SET)
    X_train, _, y_train, _ = split_data(X, y)
    check = error_range_check(X_train, y_train)

    model = build_final_model()
    model.fit(X_train, y_train)
    path = save_model(model, X_train, check["cut"], check["error_range"])
    print("Model saved to:", path)
    print()
    show_test_evaluation(df)


def predict_one_student():
    saved = load_saved_model()
    if saved is None:
        return
    print("\nType the details of one student.")
    values = ask_student(saved)
    print("\nResult:")
    show_prediction(predict_student(saved, values))


def show_model_info():
    saved = load_saved_model()
    if saved is None:
        return
    print(f"Model: {saved['model_name']} (default settings), feature set {saved['feature_set']}")
    print("At-risk cut: predicted G3 <", saved["cut"])
    print("Typical error range (80% of students):", round(saved["error_range"], 2))
    print("\nQuestions asked:", ", ".join(PREDICT_FEATURES))
    print("\nTypical values used for all the other columns:")
    for column in saved["columns"]:
        if column not in PREDICT_FEATURES:
            value = saved["typical"][column]
            text = f"{value:g}" if isinstance(value, float) else value
            print(f"  {column}: {text}")


def run_menu(df):
    while True:
        print(MENU)
        choice = input("Choose an option: ").strip()
        print()
        if choice == "0":
            print("Goodbye.")
            break
        elif choice == "1":
            train_and_save(df)
        elif choice == "2":
            predict_one_student()
        elif choice == "3":
            show_model_info()
        elif choice == "4":
            show_model_comparison(df)
            show_nested_cv(df)
        elif choice == "5":
            show_audit_and_eda(df)
            print("\nPreprocessing check:")
            show_preprocessing_check(df)
        elif choice == "6":
            show_error_analysis(df)
        elif choice == "7":
            show_error_range(df)
        elif choice == "8":
            show_feature_importance(df)
        else:
            print("Please type a number from the menu.")


def main():
    df = load_data()
    print("Shape:", df.shape)
    check_columns(df)
    print("All", len(df.columns), "expected columns found.")

    run_menu(df)


if __name__ == "__main__":
    main()

