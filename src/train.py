


from collections import Counter

import joblib
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import Lasso, Ridge
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error
from sklearn.model_selection import GridSearchCV, RepeatedKFold, cross_validate
from sklearn.pipeline import Pipeline

from src.config import (
    CV_REPEATS,
    CV_SPLITS,
    FEATURE_SETS,
    FINAL_FEATURE_SET,
    FINAL_MODEL_NAME,
    MODEL_FILE,
    MODELS_DIR,
    NESTED_REPEATS,
    RANDOM_STATE,
    RULE_COLUMNS,
)
from src.preprocess import build_preprocessor, select_features, split_data


def get_models():
    """Return the models to compare. The Dummy model is the first baseline."""
    return {
        "Dummy (mean)": DummyRegressor(strategy="mean"),
        "Ridge": Ridge(),
        "Lasso": Lasso(),
        "Random Forest": RandomForestRegressor(random_state=RANDOM_STATE),
        "Gradient Boosting": GradientBoostingRegressor(random_state=RANDOM_STATE),
    }


def previous_grade_rule(X, y, column):
    """Score the simple rule 'G3 equals an earlier grade'. Nothing is learned."""
    predictions = X[column]
    return {
        "MAE": mean_absolute_error(y, predictions),
        "RMSE": root_mean_squared_error(y, predictions),
        "R2": r2_score(y, predictions),
    }


def compare_models(X_train, y_train, feature_set):
    """Cross-validate every model on the train part and return a results table."""
    cv = RepeatedKFold(
        n_splits=CV_SPLITS, n_repeats=CV_REPEATS, random_state=RANDOM_STATE
    )
    scoring = {
        "mae": "neg_mean_absolute_error",
        "rmse": "neg_root_mean_squared_error",
        "r2": "r2",
    }

    rows = []
    for name, model in get_models().items():
        pipeline = Pipeline(
            [
                ("preprocess", build_preprocessor(feature_set)),
                ("model", model),
            ]
        )
        scores = cross_validate(pipeline, X_train, y_train, cv=cv, scoring=scoring)
        rows.append(
            {
                "Set": feature_set,
                "Model": name,
                "MAE": -scores["test_mae"].mean(),
                "MAE std": scores["test_mae"].std(),
                "RMSE": -scores["test_rmse"].mean(),
                "R2": scores["test_r2"].mean(),
            }
        )
    return pd.DataFrame(rows)


def compare_feature_sets(df):
    """Run the comparison for feature sets A, B and C and join the tables."""
    tables = []
    for feature_set in FEATURE_SETS:
        X, y = select_features(df, feature_set)
        X_train, _, y_train, _ = split_data(X, y)
        tables.append(compare_models(X_train, y_train, feature_set))

        column = RULE_COLUMNS.get(feature_set)
        if column is not None:
            rule = previous_grade_rule(X_train, y_train, column)
            rule_row = {
                "Set": feature_set,
                "Model": f"Rule: G3 = {column}",
                "MAE": rule["MAE"],
                "MAE std": float("nan"),
                "RMSE": rule["RMSE"],
                "R2": rule["R2"],
            }
            tables.append(pd.DataFrame([rule_row]))
    return pd.concat(tables, ignore_index=True)


def get_param_grids():
    """Return the settings to try for each model (names start with 'model__')."""
    return {
        "Ridge": {"model__alpha": [0.1, 1, 10, 30, 100]},
        "Lasso": {"model__alpha": [0.01, 0.03, 0.1, 0.3, 1]},
        "Random Forest": {
            "model__max_depth": [3, 6, None],
            "model__min_samples_leaf": [1, 3, 5],
        },
        "Gradient Boosting": {
            "model__learning_rate": [0.03, 0.1],
            "model__n_estimators": [100, 200],
            "model__max_depth": [2, 3],
        },
    }


def nested_cv(X_train, y_train, feature_set):
    """Compare default and tuned settings with nested cross-validation."""
    outer_cv = RepeatedKFold(
        n_splits=CV_SPLITS, n_repeats=NESTED_REPEATS, random_state=RANDOM_STATE
    )
    models = get_models()

    rows = []
    for name, grid in get_param_grids().items():
        default_errors = []
        tuned_errors = []
        chosen = []

        for fit_index, check_index in outer_cv.split(X_train):
            X_fit, X_check = X_train.iloc[fit_index], X_train.iloc[check_index]
            y_fit, y_check = y_train.iloc[fit_index], y_train.iloc[check_index]

            default_pipeline = Pipeline(
                [
                    ("preprocess", build_preprocessor(feature_set)),
                    ("model", clone(models[name])),
                ]
            )
            default_pipeline.fit(X_fit, y_fit)
            default_errors.append(
                mean_absolute_error(y_check, default_pipeline.predict(X_check))
            )

            search = GridSearchCV(
                Pipeline(
                    [
                        ("preprocess", build_preprocessor(feature_set)),
                        ("model", clone(models[name])),
                    ]
                ),
                grid,
                cv=CV_SPLITS,
                scoring="neg_mean_absolute_error",
                n_jobs=-1,
            )
            search.fit(X_fit, y_fit)
            tuned_errors.append(mean_absolute_error(y_check, search.predict(X_check)))
            chosen.append(str(search.best_params_).replace("model__", ""))

        default_errors = np.array(default_errors)
        tuned_errors = np.array(tuned_errors)
        better = int(np.sum(tuned_errors < default_errors - 1e-9))
        worse = int(np.sum(tuned_errors > default_errors + 1e-9))
        same = len(default_errors) - better - worse
        setting, times = Counter(chosen).most_common(1)[0]

        rows.append(
            {
                "Model": name,
                "Default MAE": default_errors.mean(),
                "Tuned MAE": tuned_errors.mean(),
                "Better/same/worse": f"{better}/{same}/{worse}",
                "Most chosen": f"{setting} ({times}/{len(chosen)})",
                "Settings seen": len(set(chosen)),
            }
        )
        print("  finished", name)
    return pd.DataFrame(rows)


def build_final_model(feature_set=FINAL_FEATURE_SET):
    """Return the final pipeline: preprocessing plus the chosen model, default settings."""
    return Pipeline(
        [
            ("preprocess", build_preprocessor(feature_set)),
            ("model", get_models()[FINAL_MODEL_NAME]),
        ]
    )


def save_model(model, X_train, cut, error_range):
    """Save the fitted model with everything the prediction tool needs."""
    MODELS_DIR.mkdir(exist_ok=True)
    numeric = list(X_train.select_dtypes(include="number").columns)
    text = [column for column in X_train.columns if column not in numeric]

    typical = {column: float(X_train[column].median()) for column in numeric}
    typical.update({column: str(X_train[column].mode()[0]) for column in text})

    saved = {
        "model": model,
        "feature_set": FINAL_FEATURE_SET,
        "model_name": FINAL_MODEL_NAME,
        "columns": list(X_train.columns),
        "ranges": {
            column: (float(X_train[column].min()), float(X_train[column].max()))
            for column in numeric
        },
        "typical": typical,
        "choices": {
            column: sorted(str(value) for value in X_train[column].unique())
            for column in text
        },
        "cut": float(cut),
        "error_range": float(error_range),
    }
    path = MODELS_DIR / MODEL_FILE
    joblib.dump(saved, path)
    return path


def load_model():
    """Load the saved model and its extra information."""
    path = MODELS_DIR / MODEL_FILE
    if not path.exists():
        raise FileNotFoundError(
            f"Model file not found: {path}. Train and save the model first."
        )
    return joblib.load(path)

