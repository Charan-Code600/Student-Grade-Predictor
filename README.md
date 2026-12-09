

# Student Grade Predictor

Predict a student's final maths grade (`G3`, 0 to 20) from the first period grade and some background details, and flag the students who may need extra help.

![Python](https://img.shields.io/badge/Python-3.13-blue)
![scikit-learn](https://img.shields.io/badge/scikit--learn-1.9.1-orange)
![License](https://img.shields.io/badge/License-MIT-green)

## Table of contents

1. [Overview](#1-overview)
2. [Key results](#2-key-results)
3. [Dataset](#3-dataset)
4. [How it works](#4-how-it-works)
5. [The menu](#5-the-menu)
6. [Charts](#6-charts)
7. [Where each number comes from](#7-where-each-number-comes-from)
8. [Limitations](#8-limitations)
9. [Project structure](#9-project-structure)
10. [Quick start](#10-quick-start)
11. [Future improvements](#11-future-improvements)
12. [Author](#12-author)
13. [License and credits](#13-license-and-credits)

## 1. Overview

A school only learns at the end of the term which students failed, and by then it is too late to help. This project builds a small regression tool for that problem: it predicts the final grade `G3` of a maths student and produces an "at-risk" list of students with a low predicted grade.

It is a practice project built like a real client job: a written blueprint first, a train and test split before anything is fitted, baselines to beat, cross-validation, nested cross-validation for tuning, a test set used once, an error and group audit, a saved model, a prediction tool with input checks, and a menu that reproduces every number in this README.

**Please read the limitations (section 8).** The most important ones: the model needs the first period grade `G1`, the data is small (395 students), and the at-risk list is almost the same as the simple rule "flag every student whose `G1` is below 10".

## 2. Key results

Final model: **Random Forest with default settings, trained on feature Set B** (all background columns plus the first period grade `G1`, without `sex`). The feature set, the model and the at-risk cut were chosen on the train part only, before the test set was used.

| Measure | Result |
| --- | --- |
| Test students | 79 |
| Test MAE (average error in grade points) | **1.676** (95% bootstrap interval 1.371 to 2.036) |
| Test RMSE / R2 | 2.250 / 0.748 |
| Test MAE of always guessing the train mean | 3.322 |
| Test MAE of the simple rule `G3 = G1` | 1.899 |
| Test MAE on the 7 students with `G3 = 0` / on the other 72 | 4.437 / 1.407 |
| At-risk list on test (cut: predicted `G3` below 9.3) | 37 students flagged (46.8%), 25 of the 26 real failures caught (recall 0.962), precision 0.676 |
| Same list on the train part (out-of-fold) | 35.1% flagged, 85 of 104 failures caught (recall 0.817), precision 0.766 |
| Simple rule "flag if `G1` < 10" on test | 35 flagged (44.3%), 22 of 26 caught (recall 0.846), precision 0.629 |
| Simple rule "flag if `G1` < 10" on train | 107 flagged (33.9%), 82 of 104 caught (recall 0.788), precision 0.766 |

The test set has only 79 students (26 real failures), so these numbers can move a lot with a different split. Read them as ranges: on train and test together, the list flags about 35% to 47% of the students and catches about 82% to 96% of the failures.

## 3. Dataset

| Item | Value |
| --- | --- |
| Source | UCI Machine Learning Repository, "Student Performance" (Cortez and Silva, 2008) |
| Copy used | Kaggle `uciml/student-alcohol-consumption`, file `student-mat.csv` (page shows CC0: Public Domain) |
| Rows and columns | 395 students, 33 columns, comma separated |
| Missing values / duplicate rows | 0 / 0 |
| Target `G3` | final grade, 0 to 20 (mean 10.42, standard deviation 4.58) |
| Pass mark | `G3` >= 10 (265 pass, 130 fail), as defined in the original paper |
| Students with `G3 = 0` | 38 (9.6%) |
| Correlation with `G3` | `G1` 0.801, `G2` 0.905 |

The students come from two Portuguese secondary schools and the data was collected in the 2005 to 2006 school year with school reports and questionnaires. The dataset is not in this repository (see the quick start).

**First and second period grades.** `G1` and `G2` are earlier grades of the same subject, so they almost give `G3` away. The project therefore compares three feature sets (the paper uses the same idea with the letters in the opposite order):

| Set | Columns | Available |
| --- | --- | --- |
| A | background columns only | at the start of the term |
| B | Set A plus `G1` | after the first period |
| C | Set B plus `G2` | after the second period |

`sex` is never given to the model. It is only checked in the group audit.

## 4. How it works

1. The data is split 80/20 (316 train, 79 test), stratified on pass and fail with `random_state` 42.
2. Preprocessing sits inside one scikit-learn `Pipeline`: numbers are scaled, text columns are one-hot encoded. Nothing is fitted on the test part.
3. Baselines first: always guess the mean, and the rules `G3 = G1` and `G3 = G2`.
4. Five models are compared with repeated 5-fold cross-validation (5 repeats) on the train part, for all three sets.
5. Nested cross-validation (outer 5-fold, 2 repeats) checks whether tuning really helps.
6. The final model, set and at-risk cut are fixed on the train part. The test set is used once.
7. Error analysis, a group audit and permutation importance explain where the model is weak.
8. The model is saved with typical values, input limits, the cut and the error range, and a small tool predicts one student at a time.

## 5. The menu

Run `python main.py`. The data audit and the model comparison are slow, the rest takes seconds.

| Option | What it does |
| --- | --- |
| 1 | Train the model, check it on the test students and save it |
| 2 | Predict the grade of one student (10 questions, inputs are checked) |
| 3 | Show information about the saved model |
| 4 | Compare models and tune them (slow, several minutes) |
| 5 | Data audit, charts 01 to 03 and the preprocessing check |
| 6 | Error analysis and group audit (chart 08) |
| 7 | Error range and at-risk cut, with the simple rule for comparison |
| 8 | Feature importance (chart 07) |
| 0 | Exit |

Option 2 asks only for the 10 most important columns: `G1`, `absences`, `failures`, `age`, `schoolsup`, `goout`, `traveltime`, `famsize`, `health`, `romantic`. The other 20 columns are filled with typical values of the training students (median for numbers, most common value for text) and the tool says so.

## 6. Charts

### 6.1 Distribution of the final grade

![Distribution of the final grade](reports/01_target_distribution.png)

38 students (9.6%) have a final grade of exactly 0, and nobody has a grade of 1, 2 or 3. The tallest bar is at 10, right on the pass mark, so many students are close to the pass and fail border. Plain accuracy is not the right measure here, so the project uses MAE, RMSE and R2.

### 6.2 Final grade by failures, study time and wish for higher education

![G3 by failures, studytime and higher](reports/02_features_vs_target.png)

More past failures go with lower final grades. Study time shows only a weak pattern. Students who do not want higher education have lower grades, but that group is small. These are descriptive plots, not proof of any cause.

### 6.3 First and second period grade against the final grade

![G1 and G2 against G3](reports/03_prior_grades_vs_target.png)

Most students lie close to the red line `G3 = G1` (or `G2`). The correlation is 0.801 for `G1` and 0.905 for `G2`. This is why the project separates the feature sets. The row of points at `G3 = 0` shows students whose earlier grades were between 5 and 12 and who still ended with 0: no earlier grade can warn about that.

### 6.4 Comparison of the models

![Cross-validated MAE by model and feature set](reports/04_cv_comparison.png)

Repeated 5-fold cross-validation on the train part (MAE, with the fold-to-fold standard deviation):

| Set | Model | MAE | MAE std | RMSE | R2 |
| --- | --- | --- | --- | --- | --- |
| A | Random Forest | 3.003 | 0.340 | 3.950 | 0.242 |
| A | Gradient Boosting | 3.119 | 0.309 | 4.071 | 0.194 |
| A | Lasso | 3.250 | 0.373 | 4.336 | 0.095 |
| A | Ridge | 3.363 | 0.268 | 4.440 | 0.037 |
| A | Dummy (mean) | 3.458 | 0.368 | 4.594 | -0.017 |
| B | Gradient Boosting | 1.714 | 0.184 | 2.425 | 0.712 |
| B | Random Forest | 1.742 | 0.177 | 2.429 | 0.711 |
| B | Rule `G3 = G1` | 1.756 | - | 2.804 | 0.628 |
| B | Lasso | 1.955 | 0.260 | 2.888 | 0.599 |
| B | Ridge | 2.101 | 0.191 | 2.858 | 0.598 |
| C | Rule `G3 = G2` | 0.927 | - | 1.996 | 0.812 |
| C | Random Forest | 1.043 | 0.114 | 1.635 | 0.865 |
| C | Gradient Boosting | 1.090 | 0.108 | 1.665 | 0.861 |
| C | Lasso | 1.322 | 0.157 | 2.151 | 0.772 |
| C | Ridge | 1.370 | 0.121 | 2.040 | 0.794 |

Without any earlier grade (Set A) the best model is only a little better than guessing the mean. With `G1` (Set B) the error nearly halves. In Set C the simple rule has the lowest MAE but a worse RMSE than the models, because it makes very large errors for the students whose grade suddenly dropped to 0.

The RMSE values are close to the ones in the original paper for the Maths data (guessing the mean 4.59, the rules 2.80 and 2.01, Random Forest 3.90, 2.46 and 1.75 for the three sets), although the paper used 10-fold cross-validation on all the data.

Nested cross-validation on Set B (train part only) found no reliable gain from tuning the trees:

| Model | Default MAE | Tuned MAE | Tuned better / same / worse (10 folds) |
| --- | --- | --- | --- |
| Ridge | 2.071 | 1.966 | 9 / 0 / 1 |
| Lasso | 1.954 | 1.853 | 9 / 0 / 1 |
| Random Forest | 1.746 | 1.733 | 6 / 2 / 2 |
| Gradient Boosting | 1.690 | 1.704 | 5 / 0 / 5 |

The rules were fixed before looking at these results: use tuned settings only if they win in at least 8 of 10 folds with one repeated setting, and keep Random Forest unless Gradient Boosting is better by 0.1 MAE or more. Gradient Boosting is better by only 0.056, so the final model is Random Forest with default settings. The two are effectively tied.

### 6.5 Predicted against actual grade (test set)

![Predicted against actual G3 on the test set](reports/05_predicted_vs_actual.png)

The points follow the dashed "perfect prediction" line, with a test MAE of 1.676. The 7 students with a final grade of 0 (red) were all predicted between about 2 and 7.6, so all 7 are on the at-risk list, even though their exact error is large. Around the pass mark (the dotted lines) the cloud is wide: the model can say that a grade is close to 10, but not on which side it will fall.

### 6.6 Prediction errors (test set)

![Prediction errors on the test set](reports/06_residuals.png)

For most students the error is within about two points on either side of zero. The students with a final grade of 0 form a tail below the line. Some students with low predictions (5 to 7) did clearly better than predicted. The biggest test errors are of these two kinds; for example two students with the same `G1`, failures, absences and study time ended with 0 and with 11.

### 6.7 Feature importance

![Permutation importance](reports/07_feature_importance.png)

Permutation importance on the 79 test students (how much the MAE grows when a column is shuffled):

| Column | Importance | Std |
| --- | --- | --- |
| `G1` | 2.8587 | 0.3298 |
| `absences` | 0.5140 | 0.1356 |
| `failures` | 0.1097 | 0.0775 |
| `age` | 0.0376 | 0.0218 |
| `schoolsup` | 0.0322 | 0.0184 |

Only `G1` and `absences` clearly matter. Every other column is within noise (its standard deviation is as large as its importance), so no family, alcohol or relationship column drives the predictions in a way that this small test set can show. The five most important columns are the same as in the original paper's importance table for the Maths data with `G1`.

**Caution about `absences`.** In the train part all 31 students with a final grade of 0 have `absences` equal to 0, and none of the 223 students with at least one absence has a final grade of 0. The recorded absences of these students are probably missing for some reason that the dataset does not explain. The model learned "low `G1` and 0 absences" as a sign of a final grade of 0, so the importance of `absences` is partly a feature of how the data was recorded, not evidence about attendance.

### 6.8 Prediction error by group

![Prediction error by group](reports/08_group_errors.png)

Out-of-fold predictions on the 316 train students:

| Group | Students | MAE | Error range (80%) | Share `G3` = 0 | Real fail rate | Flagged rate | Recall |
| --- | --- | --- | --- | --- | --- | --- | --- |
| sex = F | 161 | 1.819 | 2.440 | 0.118 | 0.360 | 0.416 | 0.810 |
| sex = M | 155 | 1.691 | 2.692 | 0.077 | 0.297 | 0.284 | 0.826 |
| school = GP | 278 | 1.796 | 2.630 | 0.101 | 0.327 | 0.338 | 0.791 |
| school = MS | 38 | 1.465 | 2.176 | 0.079 | 0.342 | 0.447 | 1.000 |
| address = R | 75 | 1.920 | 2.932 | 0.107 | 0.373 | 0.427 | 0.821 |
| address = U | 241 | 1.706 | 2.500 | 0.095 | 0.315 | 0.328 | 0.816 |
| `G3` = 0 | 31 | 4.452 | 5.790 | 1.000 | 1.000 | 0.935 | 0.935 |
| `G3` > 0 | 285 | 1.463 | 2.116 | 0.000 | 0.256 | 0.288 | 0.767 |
| absences = 0 | 93 | 2.987 | 4.998 | 0.333 | 0.452 | 0.559 | 0.952 |
| absences > 0 | 223 | 1.243 | 1.852 | 0.000 | 0.278 | 0.265 | 0.726 |
| `G1` < 10 | 107 | 2.330 | 4.020 | 0.243 | 0.766 | 0.907 | 0.939 |
| `G1` >= 10 | 209 | 1.463 | 2.018 | 0.024 | 0.105 | 0.067 | 0.364 |

- `sex` is not an input, yet girls are flagged more often than boys (41.6% against 28.4%). Part of this is real (36.0% of the girls and 29.7% of the boys fail), but the list is larger than the real failure rate for girls and smaller for boys. By the numbers in this table, a flagged girl is less likely to fail (precision about 0.70) than a flagged boy (about 0.86). Each group has only 44 to 67 flagged students, so treat this as a signal, not a proven bias.
- Rural students are predicted about 0.46 points too high on average and flagged more often. The group has only 75 students.
- The typical error is 2.6 points for all students but 4.02 points for students with `G1` below 10. The prediction tool says so with a note.
- Students with `G1` of 10 or more who still fail are rarely caught: only 36.4% of them are on the list.

## 7. Where each number comes from

| Numbers | Menu option |
| --- | --- |
| Dataset facts, `G3` summary, correlations, charts 01 to 03, split sizes, preprocessing check | 5 |
| Model comparison table and chart 04, nested cross-validation table | 4 |
| Test MAE, RMSE, R2, bootstrap interval, `G3 = 0` split, Dummy and rule MAE, test at-risk list, charts 05 and 06 | 1 |
| Train out-of-fold MAE, error range 2.6, cut 9.3, at-risk numbers on train, the simple rule on train | 7 |
| Biggest test errors, group audit table, chart 08 | 6 |
| Permutation importance table, chart 07 | 8 |
| Prediction examples | 2 |
| Saved model information and typical values | 3 |
| Set A at-risk numbers (cut 11.2, 59.5% flagged, precision 0.452) | set `FINAL_FEATURE_SET = "A"` in `src/config.py` and run option 7 |

Every number is produced with `random_state` 42, so it is the same on every run. Running option 1 again shows the same test result and does not change any decision.

## 8. Limitations

- **Small data.** 395 students, and only 79 in the test set (26 real failures). Every test number has a wide interval.
- **Old data from two schools.** Two Portuguese secondary schools, school year 2005 to 2006, one subject. Nothing here says anything about students in other countries or schools. This is a practice dataset, not a real school deployment.
- **The model needs `G1`.** Without any earlier grade (Set A) the model is only slightly better than guessing the mean, and an at-risk list that catches 80% of the failures would need 59.5% of all students on it (precision 0.452). The tool is only useful after the first period.
- **The at-risk list is almost a simple rule.** On train the model catches 85 of 104 failures and the rule "flag if `G1` < 10" catches 82. On test it is 25 against 22 of 26. The model catches about 3 more in both parts, with a list of about the same size. That gain is too small to call certain.
- **Students who fail later are missed.** Of the students with `G1` of 10 or more who fail, only 36.4% are on the list.
- **Students with `G3 = 0`.** There are 38 of them (9.6%). All 31 in the train part have 0 absences recorded, which makes `absences` look more important than it probably is. A student with a low `G1` and truly zero absences gets a very low prediction. The tool warns about this.
- **The error range is not the same for everybody.** The tool shows "80% of students are off by less than 2.6 points". For students with `G1` below 10 the figure is 4.02.
- **Test set.** The feature set, the model and the cut were chosen on the train part. The test set was used once for the final result; option 1 repeats the same fixed evaluation.
- **Fairness.** `sex` is not an input, but the group audit still shows different flag rates for girls and boys, and for rural and urban students. Groups are small. The tool must only be used to make a list of students who may get extra help, with a teacher looking at every case. It must never be used to punish, rank or label a student.
- **Importance numbers** come from 79 test students and are noisy beyond `G1` and `absences`.

## 9. Project structure

```text
26.student-grade-predictor/
├── main.py              # the menu
├── requirements.txt
├── LICENSE
├── README.md
├── src/
│   ├── config.py        # paths, constants, feature lists, input limits
│   ├── data_loader.py   # read the CSV and check the columns
│   ├── eda.py           # audit and charts 01 to 03
│   ├── preprocess.py    # feature sets, split, preprocessing
│   ├── train.py         # baselines, comparison, nested CV, save and load
│   ├── evaluate.py      # chart 04, test evaluation, charts 05 and 06
│   ├── error_analysis.py# error range, at-risk cut, simple rule, group audit (chart 08)
│   ├── explain.py       # permutation importance (chart 07)
│   └── predict.py       # input checks and the prediction tool
├── reports/             # the 8 charts
├── data/                # not in the repository: put student-mat.csv here
└── models/              # created by the code (the saved model is not in the repository)
```

## 10. Quick start

Windows PowerShell:

```powershell
git clone https://github.com/Charan-Code600/Student-Grade-Predictor.git
cd Student-Grade-Predictor
python -m venv venv
.\venv\Scripts\Activate.ps1
pip install -r requirements.txt
mkdir data
```

Download the data from [Kaggle](https://www.kaggle.com/datasets/uciml/student-alcohol-consumption), take `student-mat.csv` from the zip file and copy it into the `data` folder. Then:

```powershell
python main.py
```

Choose option 1 first: it trains and saves the model, which option 2 and option 3 need.

Tested with Python 3.13.1, pandas 3.1.1, numpy 2.5.5 and scikit-learn 1.9.1.

## 11. Future improvements

These are ideas, not done work.

- Look for the reason behind the students with a final grade of 0 and their zero absences, and model them separately.
- Give the prediction range per group (for example for `G1` below 10) instead of one range for everybody.
- Add the Portuguese language file after removing the students who appear in both files.
- Put the tool behind a small web page, so that a teacher does not need a terminal.

## 12. Author

**Charan** is a self-taught AI and machine learning developer.

- GitHub: [Charan-Code600](https://github.com/Charan-Code600)
- LinkedIn: [charanaade](https://www.linkedin.com/in/charanaade)

## 13. License and credits

The code is released under the [MIT License](LICENSE).

The data was created by P. Cortez and A. Silva: *Using Data Mining to Predict Secondary School Student Performance*, in A. Brito and J. Teixeira (Eds.), Proceedings of the 5th Future Business Technology Conference (FUBUTEC 2008), pages 5 to 12, Porto, Portugal, EUROSIS. UCI Machine Learning Repository: Cortez, P. (2008), Student Performance, https://doi.org/10.24432/C5TG7T. The copy used here is the Kaggle dataset `uciml/student-alcohol-consumption`, which is marked CC0: Public Domain. The authors are credited because they collected the data.

