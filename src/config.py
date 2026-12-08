

from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
MODELS_DIR = BASE_DIR / "models"
REPORTS_DIR = BASE_DIR / "reports"

DATA_FILE = "student-mat.csv"
CSV_SEP = ","
MODEL_FILE = "student_model.joblib"

TARGET_COLUMN = "G3"
RANDOM_STATE = 42
TEST_SIZE = 0.2
PASS_MARK = 10

CV_SPLITS = 5
CV_REPEATS = 5
NESTED_REPEATS = 2

FINAL_FEATURE_SET = "B"
FINAL_MODEL_NAME = "Random Forest"

AT_RISK_TARGET_RECALL = 0.80
ERROR_RANGE_PERCENTILE = 80

EXPECTED_COLUMNS = [
    "school", "sex", "age", "address", "famsize", "Pstatus",
    "Medu", "Fedu", "Mjob", "Fjob", "reason", "guardian",
    "traveltime", "studytime", "failures", "schoolsup", "famsup",
    "paid", "activities", "nursery", "higher", "internet", "romantic",
    "famrel", "freetime", "goout", "Dalc", "Walc", "health",
    "absences", "G1", "G2", "G3",
]

FEATURE_SETS = {
    "A": [],
    "B": ["G1"],
    "C": ["G1", "G2"],
}

RULE_COLUMNS = {"B": "G1", "C": "G2"}

EXCLUDED_FEATURES = ["sex"]

NUMERIC_FEATURES = [
    "age", "Medu", "Fedu", "traveltime", "studytime", "failures",
    "famrel", "freetime", "goout", "Dalc", "Walc", "health", "absences",
]
BINARY_FEATURES = [
    "school", "address", "famsize", "Pstatus", "schoolsup", "famsup",
    "paid", "activities", "nursery", "higher", "internet", "romantic",
]
NOMINAL_FEATURES = ["Mjob", "Fjob", "reason", "guardian"]

INPUT_LIMITS = {
    "age": (15, 22),
    "Medu": (0, 4),
    "Fedu": (0, 4),
    "traveltime": (1, 4),
    "studytime": (1, 4),
    "failures": (0, 3),
    "famrel": (1, 5),
    "freetime": (1, 5),
    "goout": (1, 5),
    "Dalc": (1, 5),
    "Walc": (1, 5),
    "health": (1, 5),
    "absences": (0, 93),
    "G1": (0, 20),
    "G2": (0, 20),
}


PREDICT_FEATURES = [
    "G1", "absences", "failures", "age", "schoolsup",
    "goout", "traveltime", "famsize", "health", "romantic",
]

PREDICT_QUESTIONS = {
    "G1": "First period grade (G1)",
    "absences": "Number of school absences",
    "failures": "Number of past class failures",
    "age": "Age in years",
    "schoolsup": "Extra educational support from the school",
    "goout": "Going out with friends (1 very low, 5 very high)",
    "traveltime": "Home to school travel time (1 under 15 min, 2 up to 30 min, 3 up to 1 hour, 4 more)",
    "famsize": "Family size (LE3 = 3 or fewer, GT3 = more than 3)",
    "health": "Current health status (1 very bad, 5 very good)",
    "romantic": "In a romantic relationship",
}

