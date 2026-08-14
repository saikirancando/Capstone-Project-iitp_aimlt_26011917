"""
Part B - Predictive modeling, continuing from the same Titanic data.

Reads the committed titanic.csv (produced by 01_eda.py) via pd.read_csv -
this is a continuation of the ONE raw load from 01_eda.py, not a second
sns.load_dataset('titanic') call.

Run: python analytics/02_modeling.py
"""
import warnings
warnings.filterwarnings("ignore")

from pathlib import Path

import numpy as np
import pandas as pd
import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.linear_model import LogisticRegression, LinearRegression
from sklearn.tree import DecisionTreeClassifier, plot_tree
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    confusion_matrix, accuracy_score, precision_score, recall_score,
    f1_score, roc_curve, roc_auc_score, mean_absolute_error,
    mean_squared_error, r2_score,
)
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline as ImbPipeline

ANALYTICS_DIR = Path(__file__).resolve().parent
CHARTS_DIR = ANALYTICS_DIR / "charts"
MODELS_DIR = ANALYTICS_DIR / "models"
CHARTS_DIR.mkdir(exist_ok=True)
MODELS_DIR.mkdir(exist_ok=True)

pd.set_option("display.width", 120)
pd.set_option("display.max_columns", 20)
RANDOM_STATE = 42


def section(title):
    print("\n" + "=" * 80)
    print(title)
    print("=" * 80)


# ---------------------------------------------------------------------------
# Continue from the same raw data (no second sns.load_dataset call)
# ---------------------------------------------------------------------------
section("Load from titanic.csv (continuation of 01_eda.py's single raw load)")

raw = pd.read_csv(ANALYTICS_DIR / "titanic.csv")
print("Loaded titanic.csv:", raw.shape)

# Structural cleaning only (no statistics fit from data, so no leakage risk):
# drop the >30%-missing deck column and the 2 rows missing embarked, exactly
# as decided in 01_eda.py's Task 2. Age is deliberately left with its NaNs -
# imputing it is a fitted statistic and must happen inside the pipeline,
# fit on the training fold only (Task 8).
data = raw.drop(columns=["deck"]).dropna(subset=["embarked"]).reset_index(drop=True)
print("After structural cleaning (drop deck col, drop 2 rows missing embarked):", data.shape)


# ---------------------------------------------------------------------------
# Task 7: stratified train/test split
# ---------------------------------------------------------------------------
section("TASK 7: Stratified train/test split")

clf_features = ["pclass", "sex", "age", "sibsp", "parch", "fare", "embarked"]
numeric_features = ["pclass", "age", "sibsp", "parch", "fare"]
categorical_features = ["sex", "embarked"]

X = data[clf_features]
y = data["survived"]

print("Overall class balance:\n", y.value_counts(normalize=True).round(3))
print("\nStratification is used because survived is imbalanced (~62% did not")
print("survive vs ~38% did, per Task 1's profiling). A plain random split can")
print("by chance shift that ratio between train and test, which would both")
print("distort what the model learns and make the test-set evaluation an")
print("unreliable estimate of real-world performance. stratify=y guarantees")
print("both splits keep the same ~62/38 survived ratio as the full dataset.")

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, stratify=y, random_state=RANDOM_STATE
)
print(f"\nTrain shape: {X_train.shape}, Test shape: {X_test.shape}")
print("Train class balance:\n", y_train.value_counts(normalize=True).round(3))
print("Test class balance:\n", y_test.value_counts(normalize=True).round(3))


# ---------------------------------------------------------------------------
# Task 8: preprocessing pipeline (fit on train only)
# ---------------------------------------------------------------------------
section("TASK 8: Preprocessing pipeline (ColumnTransformer, fit on train only)")

print("Missing-value handling for modeling (deliberately simpler than Task 2's")
print("EDA strategy, since it must be fit-on-train-only): numeric columns use")
print("SimpleImputer(strategy='median') fit on X_train; categorical columns use")
print("SimpleImputer(strategy='most_frequent') fit on X_train. Categoricals")
print("(sex, embarked) are one-hot encoded; numerics are standardized with")
print("StandardScaler. Every imputer/encoder/scaler is fit only on X_train and")
print("only ever *applied* (transform) to X_test - never refit on it.")

numeric_pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler()),
])
categorical_pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("encoder", OneHotEncoder(handle_unknown="ignore")),
])


def build_preprocessor():
    return ColumnTransformer([
        ("num", numeric_pipeline, numeric_features),
        ("cat", categorical_pipeline, categorical_features),
    ])


# ---------------------------------------------------------------------------
# Task 9: train 3 classifiers on the identical split
# ---------------------------------------------------------------------------
section("TASK 9: Train Logistic Regression, Decision Tree, Random Forest")

models = {
    "Logistic Regression": LogisticRegression(max_iter=1000, random_state=RANDOM_STATE),
    "Decision Tree": DecisionTreeClassifier(max_depth=4, random_state=RANDOM_STATE),
    "Random Forest": RandomForestClassifier(n_estimators=200, random_state=RANDOM_STATE),
}

fitted_pipelines = {}
for name, clf in models.items():
    pipe = Pipeline([("preprocessor", build_preprocessor()), ("classifier", clf)])
    pipe.fit(X_train, y_train)
    fitted_pipelines[name] = pipe
    print(f"Trained: {name}")

# Decision tree visualization with labeled features + class names
dt_pipe = fitted_pipelines["Decision Tree"]
dt_feature_names = dt_pipe.named_steps["preprocessor"].get_feature_names_out()
fig, ax = plt.subplots(figsize=(20, 10))
plot_tree(
    dt_pipe.named_steps["classifier"],
    feature_names=dt_feature_names,
    class_names=["died", "survived"],
    filled=True, rounded=True, fontsize=8, ax=ax,
)
ax.set_title("Decision Tree (max_depth=4)")
fig.tight_layout()
fig.savefig(CHARTS_DIR / "08_decision_tree.png", dpi=120)
plt.close(fig)
print("Saved chart -> charts/08_decision_tree.png")


# ---------------------------------------------------------------------------
# Task 10: evaluate all 3 with full metric suite
# ---------------------------------------------------------------------------
section("TASK 10: Evaluation - confusion matrix, accuracy, precision, recall, F1, ROC/AUC")

eval_rows = []
roc_data = {}
for name, pipe in fitted_pipelines.items():
    y_pred = pipe.predict(X_test)
    y_proba = pipe.predict_proba(X_test)[:, 1]

    cm = confusion_matrix(y_test, y_pred)
    acc = accuracy_score(y_test, y_pred)
    prec = precision_score(y_test, y_pred)
    rec = recall_score(y_test, y_pred)
    f1 = f1_score(y_test, y_pred)
    fpr, tpr, _ = roc_curve(y_test, y_proba)
    auc = roc_auc_score(y_test, y_proba)
    roc_data[name] = (fpr, tpr, auc)

    print(f"\n--- {name} ---")
    print("Confusion matrix:\n", cm)
    print(f"accuracy={acc:.3f} precision={prec:.3f} recall={rec:.3f} f1={f1:.3f} auc={auc:.3f}")

    eval_rows.append({
        "model": name, "accuracy": acc, "precision": prec,
        "recall": rec, "f1": f1, "auc": auc,
    })

classifier_comparison = pd.DataFrame(eval_rows).set_index("model").round(3)
print("\n--- Classifier comparison table ---")
print(classifier_comparison)
classifier_comparison.to_csv(ANALYTICS_DIR / "outputs" / "classifier_comparison.csv")

fig, ax = plt.subplots(figsize=(7, 6))
for name, (fpr, tpr, auc) in roc_data.items():
    ax.plot(fpr, tpr, label=f"{name} (AUC={auc:.3f})")
ax.plot([0, 1], [0, 1], linestyle="--", color="gray", label="Chance")
ax.set_xlabel("False Positive Rate")
ax.set_ylabel("True Positive Rate")
ax.set_title("ROC curves - all 3 classifiers")
ax.legend()
fig.tight_layout()
fig.savefig(CHARTS_DIR / "09_roc_curves.png", dpi=120)
plt.close(fig)
print("Saved chart -> charts/09_roc_curves.png")


# ---------------------------------------------------------------------------
# Task 11: imbalance handling comparison (Random Forest)
# ---------------------------------------------------------------------------
section("TASK 11: Imbalance handling comparison (baseline vs class_weight vs SMOTE)")

print("Class balance (train):\n", y_train.value_counts(normalize=True).round(3))

imbalance_variants = {}

baseline_pipe = Pipeline([
    ("preprocessor", build_preprocessor()),
    ("classifier", RandomForestClassifier(n_estimators=200, random_state=RANDOM_STATE)),
])
baseline_pipe.fit(X_train, y_train)
imbalance_variants["(a) baseline"] = baseline_pipe

weighted_pipe = Pipeline([
    ("preprocessor", build_preprocessor()),
    ("classifier", RandomForestClassifier(
        n_estimators=200, class_weight="balanced", random_state=RANDOM_STATE)),
])
weighted_pipe.fit(X_train, y_train)
imbalance_variants["(b) class_weight=balanced"] = weighted_pipe

smote_pipe = ImbPipeline([
    ("preprocessor", build_preprocessor()),
    ("smote", SMOTE(random_state=RANDOM_STATE)),
    ("classifier", RandomForestClassifier(n_estimators=200, random_state=RANDOM_STATE)),
])
smote_pipe.fit(X_train, y_train)  # SMOTE resamples only the training fold, inside the fit call
imbalance_variants["(c) SMOTE (train fold only)"] = smote_pipe

imbalance_rows = []
for name, pipe in imbalance_variants.items():
    y_pred = pipe.predict(X_test)
    imbalance_rows.append({
        "variant": name,
        "precision": precision_score(y_test, y_pred),
        "recall": recall_score(y_test, y_pred),
        "f1": f1_score(y_test, y_pred),
    })
imbalance_comparison = pd.DataFrame(imbalance_rows).set_index("variant").round(3)
print("\n--- Imbalance handling comparison (Random Forest, positive class = survived) ---")
print(imbalance_comparison)
imbalance_comparison.to_csv(ANALYTICS_DIR / "outputs" / "imbalance_comparison.csv")


# ---------------------------------------------------------------------------
# Task 12: GridSearchCV tuning for Random Forest + OOB score
# ---------------------------------------------------------------------------
section("TASK 12: GridSearchCV tuning (Random Forest) + OOB score")

tuning_pipe = Pipeline([
    ("preprocessor", build_preprocessor()),
    ("classifier", RandomForestClassifier(
        oob_score=True, bootstrap=True, random_state=RANDOM_STATE)),
])
param_grid = {
    "classifier__n_estimators": [100, 200, 300],
    "classifier__max_depth": [None, 5, 10],
    "classifier__max_features": ["sqrt", "log2"],
}
grid_search = GridSearchCV(tuning_pipe, param_grid, cv=5, scoring="accuracy", n_jobs=-1)
grid_search.fit(X_train, y_train)

best_rf_pipe = grid_search.best_estimator_
best_rf_oob = best_rf_pipe.named_steps["classifier"].oob_score_
print("Best params:", grid_search.best_params_)
print(f"Best CV accuracy: {grid_search.best_score_:.3f}")
print(f"OOB score of the refit best estimator: {best_rf_oob:.3f}")

y_pred_tuned = best_rf_pipe.predict(X_test)
y_proba_tuned = best_rf_pipe.predict_proba(X_test)[:, 1]
tuned_metrics = {
    "model": "Random Forest (tuned)",
    "accuracy": accuracy_score(y_test, y_pred_tuned),
    "precision": precision_score(y_test, y_pred_tuned),
    "recall": recall_score(y_test, y_pred_tuned),
    "f1": f1_score(y_test, y_pred_tuned),
    "auc": roc_auc_score(y_test, y_proba_tuned),
}
print("Tuned Random Forest test-set metrics:", {k: round(v, 3) if isinstance(v, float) else v for k, v in tuned_metrics.items()})


# ---------------------------------------------------------------------------
# Task 13: regression side-task - predict fare
# ---------------------------------------------------------------------------
section("TASK 13: Regression side-task - predicting fare")

reg_features = ["pclass", "sex", "age", "sibsp", "parch", "embarked"]
reg_numeric = ["pclass", "age", "sibsp", "parch"]
reg_categorical = ["sex", "embarked"]

X_reg = data[reg_features]
y_reg = data["fare"]

X_reg_train, X_reg_test, y_reg_train, y_reg_test = train_test_split(
    X_reg, y_reg, test_size=0.2, random_state=RANDOM_STATE
)

reg_preprocessor = ColumnTransformer([
    ("num", Pipeline([("imputer", SimpleImputer(strategy="median")), ("scaler", StandardScaler())]), reg_numeric),
    ("cat", Pipeline([("imputer", SimpleImputer(strategy="most_frequent")), ("encoder", OneHotEncoder(handle_unknown="ignore"))]), reg_categorical),
])
reg_pipe = Pipeline([("preprocessor", reg_preprocessor), ("regressor", LinearRegression())])
reg_pipe.fit(X_reg_train, y_reg_train)

y_reg_pred = reg_pipe.predict(X_reg_test)
mae = mean_absolute_error(y_reg_test, y_reg_pred)
rmse = mean_squared_error(y_reg_test, y_reg_pred) ** 0.5
r2 = r2_score(y_reg_test, y_reg_pred)

n = len(y_reg_test)
p = reg_pipe.named_steps["preprocessor"].transform(X_reg_test).shape[1]
adj_r2 = 1 - (1 - r2) * (n - 1) / (n - p - 1)

print(f"MAE={mae:.3f}  RMSE={rmse:.3f}  R2={r2:.3f}  Adjusted R2={adj_r2:.3f}  (n={n}, p={p})")

residuals = y_reg_test - y_reg_pred
fig, ax = plt.subplots(figsize=(7, 5))
ax.scatter(y_reg_pred, residuals, alpha=0.6)
ax.axhline(0, color="red", linestyle="--")
ax.set_xlabel("Predicted fare")
ax.set_ylabel("Residual (actual - predicted)")
ax.set_title("Residual plot - fare regression")
fig.tight_layout()
fig.savefig(CHARTS_DIR / "10_regression_residuals.png", dpi=120)
plt.close(fig)
print("Saved chart -> charts/10_regression_residuals.png")

regression_metrics = {"MAE": mae, "RMSE": rmse, "R2": r2, "Adjusted_R2": adj_r2}


# ---------------------------------------------------------------------------
# Task 14: final model comparison table + save best pipeline
# ---------------------------------------------------------------------------
section("TASK 14: Final comparison + save best pipeline")

full_classifier_comparison = pd.concat([
    classifier_comparison,
    pd.DataFrame([tuned_metrics]).set_index("model").round(3),
])
print("\n--- Classification metrics (all candidates) ---")
print(full_classifier_comparison)
full_classifier_comparison.to_csv(ANALYTICS_DIR / "outputs" / "final_classifier_comparison.csv")

regression_df = pd.DataFrame([regression_metrics]).round(3)
regression_df.index = ["Linear Regression (fare)"]
print("\n--- Regression metrics ---")
print(regression_df)
regression_df.to_csv(ANALYTICS_DIR / "outputs" / "regression_comparison.csv")

best_model_name = full_classifier_comparison["f1"].idxmax()
print(f"\nBest classifier by F1: {best_model_name}")

all_candidate_pipes = dict(fitted_pipelines)
all_candidate_pipes["Random Forest (tuned)"] = best_rf_pipe
best_pipeline = all_candidate_pipes[best_model_name]

model_path = MODELS_DIR / "best_titanic_pipeline.joblib"
joblib.dump(best_pipeline, model_path)
print(f"Saved best pipeline -> {model_path}")

# Reload and confirm it predicts correctly on raw (unpreprocessed) input
reloaded = joblib.load(model_path)
sample_raw = X_test.iloc[:5]
original_preds = best_pipeline.predict(sample_raw)
reloaded_preds = reloaded.predict(sample_raw)
print("Predictions match after reload:", np.array_equal(original_preds, reloaded_preds))
print("Sample raw input:\n", sample_raw)
print("Predictions:", reloaded_preds)

print("\nDone with Part B (modeling).")
