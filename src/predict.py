


import numpy as np
import pandas as pd

from src.config import (
    INPUT_LIMITS,
    PASS_MARK,
    PREDICT_FEATURES,
    PREDICT_QUESTIONS,
)


def validate_student(saved, values):
    """Check the typed values. Return a list of problems (empty if all is fine)."""
    problems = []
    for column, value in values.items():
        if column in INPUT_LIMITS:
            low, high = INPUT_LIMITS[column]
            is_number = isinstance(value, (int, float, np.integer, np.floating))
            if not is_number or not low <= value <= high:
                problems.append(f"{column} must be a number from {low} to {high}.")
        elif column in saved["choices"]:
            if value not in saved["choices"][column]:
                problems.append(f"{column} must be one of {saved['choices'][column]}.")
        else:
            problems.append(f"Unknown column: {column}")
    return problems


def build_raw_row(saved, values):
    """Make a one-row table: typical values first, then the typed values on top."""
    row = dict(saved["typical"])
    row.update(values)
    return pd.DataFrame([row], columns=saved["columns"])


def predict_student(saved, values):
    """Predict G3 for one student and describe how far to trust it."""
    problems = validate_student(saved, values)
    if problems:
        return {"problems": problems}

    row = build_raw_row(saved, values)
    predicted = float(np.clip(saved["model"].predict(row)[0], 0, 20))
    error_range = saved["error_range"]

    notes = []
    for column, value in values.items():
        if column in saved["ranges"]:
            low, high = saved["ranges"][column]
            if not low <= value <= high:
                notes.append(
                    f"{column} = {value} is outside the range of the "
                    f"training students ({low:g} to {high:g})."
                )

    low_first_grade = values.get("G1", PASS_MARK) < PASS_MARK
    if low_first_grade:
        notes.append(
            f"The first period grade is below {PASS_MARK}. For such students the "
            "prediction is much less reliable than the range above suggests "
            "(students with the same details have ended anywhere from 0 to 12)."
        )
    if low_first_grade and values.get("absences") == 0:
        notes.append(
            "In the training data every student whose final grade was 0 had 0 "
            "absences recorded. Zero absences together with a low first period "
            "grade therefore pulls the prediction down strongly, even for a "
            "student with truly perfect attendance."
        )

    return {
        "problems": [],
        "predicted": predicted,
        "low": max(0.0, predicted - error_range),
        "high": min(20.0, predicted + error_range),
        "at_risk": predicted < saved["cut"],
        "cut": saved["cut"],
        "notes": notes,
        "filled": len([c for c in saved["columns"] if c not in values]),
    }


def ask_number(prompt, low, high):
    """Ask for a whole number until the answer is valid."""
    while True:
        text = input(f"{prompt} ({low} to {high}): ").strip()
        try:
            value = int(text)
        except ValueError:
            print("Please type a whole number.")
            continue
        if low <= value <= high:
            return value
        print(f"The number must be between {low} and {high}.")


def ask_choice(prompt, options):
    """Ask for one of the options until the answer is valid."""
    while True:
        text = input(f"{prompt} [{' / '.join(options)}]: ").strip().lower()
        for option in options:
            if text == option.lower():
                return option
        print("Please type one of:", ", ".join(options))


def ask_student(saved):
    """Ask the questions for the most important columns and return the answers."""
    values = {}
    for column in PREDICT_FEATURES:
        question = PREDICT_QUESTIONS[column]
        if column in INPUT_LIMITS:
            low, high = INPUT_LIMITS[column]
            values[column] = ask_number(question, low, high)
        else:
            values[column] = ask_choice(question, saved["choices"][column])
    return values

