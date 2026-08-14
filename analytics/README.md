# Titanic Analytics Pipeline

Profiles, cleans, and tells a visual story about the classic Titanic dataset
(via `sns.load_dataset('titanic')`), then builds and rigorously evaluates a
full predictive-modeling pipeline on top of the same data.

## Setup & run

```bash
python3 -m venv .venv        # if not already created
source .venv/bin/activate
pip install -r requirements.txt

python analytics/01_eda.py       # Part A: profile, clean, EDA story -> saves titanic.csv
python analytics/02_modeling.py  # Part B: modeling pipeline, reads titanic.csv
```

`01_eda.py` is the **one and only** load of the raw dataset (`sns.load_dataset`,
network/cache) for the whole module. It immediately saves the raw frame to
`analytics/titanic.csv` — a committed offline fallback so the module can be
graded via `pd.read_csv("titanic.csv")` even with no network access.
`02_modeling.py` never calls `sns.load_dataset` again; it reads
`titanic.csv` and continues from there. Full console output from both runs
is saved under `analytics/outputs/*.txt`; all chart PNGs are under
`analytics/charts/`.

## Part A — Profiling, cleaning, and the data story

### Task 1 — Load & profile

Raw shape: **(891, 15)**. `df.info()`, `df.describe()`, and `df.shape` are
all printed in full in [`outputs/01_eda_output.txt`](outputs/01_eda_output.txt).

### Task 2 — Missing-value handling (threshold rule)

Measured missing rates for every affected column:

| Column | % missing | Band | Strategy |
|---|---|---|---|
| `deck` | 77.22% | >30% | **Drop column** |
| `age` | 19.87% | 5–30% | **Impute (median = 28.0)** |
| `embarked` | 0.22% (2 rows) | <5% | **Drop rows** |
| `embark_town` | 0.22% (2 rows, same 2) | <5% | **Drop rows** |

- **`deck` (77.22%, drop column):** at this rate, imputing would be
  fabricating the vast majority of the column's values, not filling a
  minority gap. What little signal `deck` carries (cabin location/tier) is
  already proxied by `pclass` and `fare`, so dropping it loses almost no
  predictive information while avoiding manufactured data.
- **`age` (19.87%, median impute):** squarely in the 5–30% band. Age is
  mildly right-skewed (skew ≈ 0.39 — a handful of elderly passengers pull
  the mean up), so the median (28.0) is a more robust fill value than the
  mean.
- **`embarked` / `embark_town` (0.22%, drop rows):** only 2 of 891 rows
  (the same two rows for both columns), well under the 5% threshold —
  dropping them is safer than guessing an embarkation port and costs
  almost nothing.

Rows before cleaning: 891 → after: **889**. As housekeeping (not missing-value
driven — these columns had 0% missing) `class`, `who`, `alive`, and
`embark_town` were also dropped as redundant duplicate-encodings of
`pclass`, `sex`+`age`, `survived`, and `embarked` respectively, keeping the
EDA/correlation work focused. Cleaned shape: **(889, 10)**.

### Task 3 — Univariate analysis (age, fare)

![Univariate age/fare](charts/01_univariate_age_fare.png)

Using the IQR rule (outliers outside `[Q1 − 1.5×IQR, Q3 + 1.5×IQR]`):

| Column | Outlier count | IQR bounds |
|---|---|---|
| `age` | **65** | [2.50, 54.50] |
| `fare` | **114** | [−26.76, 65.66] |

(The visible spike at age 28 in the histogram is the median-imputed value
for the ~177 previously-missing rows.)

`fare`: mean = **32.10**, median = **14.45**, mode = **8.05**. Since
mean > median > mode, **fare is right-skewed** — a long tail of expensive
first-class fares (up to 512.33) pulls the mean well above the typical
(median) ticket price.

### Task 4 — Bivariate analysis + correlation heatmap

Survival rate by **sex** (boolean masking, `clean.loc[mask, "survived"].mean()`):

| sex | survival rate |
|---|---|
| male | 0.189 |
| female | 0.740 |

Survival rate by **pclass**:

| pclass | survival rate |
|---|---|
| 1 | 0.626 |
| 2 | 0.473 |
| 3 | 0.242 |

Survival rate by **sex & pclass** (combined `&` mask):

| | pclass 1 | pclass 2 | pclass 3 |
|---|---|---|---|
| male | 0.369 | 0.157 | 0.135 |
| female | 0.967 | 0.921 | 0.500 |

Correlation matrix, restricted to exactly `survived, pclass, age, sibsp,
parch, fare` (`adult_male`/`alone` excluded as derived/redundant flags):

![Correlation heatmap](charts/02_correlation_heatmap.png)

**Two strongest off-diagonal correlations (by \|r\|):**

1. **`pclass` ↔ `fare`: r = −0.548.** The strongest relationship in the
   matrix. Lower `pclass` (1 = first class) pairs with higher fares — these
   two columns are largely two measurements of the same underlying
   "wealth/cabin tier" axis, which is exactly why both independently show
   up correlated with `survived`.
2. **`sibsp` ↔ `parch`: r = 0.415.** Passengers traveling with more
   siblings/spouses also tend to travel with more parents/children —
   reflecting that people boarded in family groups rather than as
   independent, unrelated companions.

### Task 5 — Multivariate data story (4 charts)

**1. Survival rate by class and sex**

![Survival by pclass and sex](charts/03_survival_by_pclass_sex.png)

Sex dominates: female survival stays ≥0.50 in every class, while male
survival never exceeds 0.37 even in first class. But class still matters
within each sex — female survival drops from 0.97 (1st) to 0.50 (3rd), and
male survival drops from 0.37 (1st) to 0.14 (3rd). "Women and children
first" combined with unequal lifeboat access by class produced a compounding
effect, not a single-factor one.

**2. Fare distribution by class, split by survival**

![Fare by pclass and survived](charts/04_fare_by_pclass_survived.png)

Even within first class, survivors paid noticeably more (median ≈ 78) than
non-survivors (median ≈ 44) — fare captures a finer-grained wealth/location
signal than `pclass` alone. In 2nd and 3rd class the survivor/non-survivor
fare gap nearly disappears, suggesting the fare effect is concentrated
among the wealthiest passengers, not a uniform ship-wide pattern.

**3. Age vs fare, colored by survival**

![Age vs fare, colored by survival](charts/05_age_vs_fare_survived.png)

Low-fare passengers (bottom of the plot) skew heavily toward non-survival
(blue), while nearly every point above ~200 in fare is a survivor (orange) —
reinforcing the fare/class survival advantage visually. There's no similarly
sharp split along the age axis alone, indicating fare/class carries far more
survival signal than age by itself.

**4. Survival rate by family size**

![Survival by family size](charts/06_survival_by_family_size.png)

Survival peaks at a family size of 3 (0.72) and is lowest for solo
travelers (family_size=0, 0.30) and large families (5+, 0.14–0.33, though
those bins have very few passengers so are noisy). This suggests a small
travel group was safest — enough companions to help each other reach a
lifeboat, but not so many that the whole group couldn't be evacuated
together.

**Overall story:** survival on the Titanic was driven primarily by sex
(women prioritized for lifeboats) and by wealth/class (first-class, higher
fare passengers had closer/better lifeboat access), with a secondary,
weaker effect from traveling in a small family group rather than alone or
in a very large one.

### Task 6 — EDA-stage standardization check (age, fare)

![Standardization check](charts/07_standardization_check.png)

| | mean (before) | std (before) | mean (after) | std (after) |
|---|---|---|---|---|
| age | 29.315 | 12.985 | **0.0** | **1.0** |
| fare | 32.097 | 49.698 | **0.0** | **1.0** |

`z = (x − mean) / std` reproduces the same distribution shape (visually
identical histograms) rescaled to mean 0 / std 1, confirming the manual
z-score computation matches what `StandardScaler` would produce. **This is
an exploratory sanity check only** — the modeling pipeline in Part B does
its own train-only scaling (Task 8), it does not reuse these columns.

## Part B — Predictive modeling

### Task 7 — Stratified train/test split

Overall `survived` balance: **61.8% did not survive / 38.2% survived** —
moderately imbalanced. `train_test_split(..., stratify=y, random_state=42)`
is used because a plain random split can, by chance, shift that ratio
between train and test; that would both distort what the model learns and
make test-set metrics an unreliable estimate of real performance.
Stratification guarantees both splits keep the same ~62/38 ratio:

| split | n | survived rate |
|---|---|---|
| train | 711 | 0.383 |
| test | 178 | 0.382 |

### Task 8 — Preprocessing (fit on train only)

Features: `pclass, age, sibsp, parch, fare` (numeric) and `sex, embarked`
(categorical). Built as a `ColumnTransformer` inside a `Pipeline`:

- Numeric: `SimpleImputer(strategy="median")` → `StandardScaler()`
- Categorical: `SimpleImputer(strategy="most_frequent")` → `OneHotEncoder()`

Every imputer/encoder/scaler is fit by calling `pipeline.fit(X_train, y_train)`
only, then applied to `X_test` purely via `.transform`/`.predict` — never
refit on test data or on the full pre-split frame. (This is a deliberately
simpler missing-value strategy than Task 2's EDA cleaning, as permitted —
it has to be fit-on-train-only, so `age`'s median is computed from the
training fold alone, not the full dataset.)

### Task 9 & 10 — Three classifiers, full evaluation

Logistic Regression, Decision Tree (`max_depth=4`), and Random Forest
(`n_estimators=200`) trained on the identical split.

**Decision tree** (labeled features & classes):

![Decision tree](charts/08_decision_tree.png)

**ROC curves:**

![ROC curves](charts/09_roc_curves.png)

**Comparison table** (confusion matrices in [`outputs/02_modeling_output.txt`](outputs/02_modeling_output.txt)):

| model | accuracy | precision | recall | f1 | auc |
|---|---|---|---|---|---|
| Logistic Regression | 0.809 | 0.783 | 0.691 | 0.734 | **0.861** |
| Decision Tree | 0.809 | **0.815** | 0.647 | 0.721 | 0.856 |
| Random Forest | 0.809 | 0.766 | **0.721** | **0.742** | 0.821 |

Logistic Regression has the best ranking ability (AUC), the Decision Tree
is most precise but misses the most actual survivors (lowest recall), and
Random Forest is the most balanced of the three (best recall and F1).

### Task 11 — Imbalance handling comparison (Random Forest)

Train-fold class balance: 61.7% not survived / 38.3% survived.

| variant | precision | recall | f1 |
|---|---|---|---|
| (a) baseline | 0.766 | 0.721 | 0.742 |
| (b) `class_weight='balanced'` | 0.739 | 0.750 | 0.745 |
| (c) SMOTE (train fold only) | 0.761 | **0.750** | **0.756** |

**Conclusion:** SMOTE gave the best overall F1 (0.756), and both
rebalancing strategies improved recall over the baseline (0.721 → 0.750)
at a small precision cost — i.e., they catch more true survivors at the
expense of a few more false positives. SMOTE edges out `class_weight`
here because it gives the trees genuinely new synthetic minority-class
examples to split on, rather than just reweighting the loss on the
existing (smaller) set of real minority examples. SMOTE was fit and
applied only inside the training fold (`imblearn.pipeline.Pipeline`, so
resampling happens after the `ColumnTransformer` but strictly within
`.fit()` on `X_train`/`y_train` — the test fold is never touched by it).

### Task 12 — GridSearchCV tuning (Random Forest) + OOB score

Grid: `n_estimators ∈ {100,200,300}`, `max_depth ∈ {None,5,10}`,
`max_features ∈ {"sqrt","log2"}`, 5-fold CV, scored on accuracy.

- **Best params:** `max_depth=5, max_features='sqrt', n_estimators=100`
- **Best CV accuracy:** 0.820
- **OOB score** (of the refit `RandomForestClassifier(oob_score=True, ...)`): **0.816**

Test-set metrics for the tuned model: accuracy 0.826, precision 0.849,
recall 0.662, f1 0.744, auc 0.837.

### Task 13 — Regression side-task: predicting fare

Multivariate linear regression, `fare ~ pclass + sex + age + sibsp + parch + embarked`
(fresh 80/20 split, same feature-engineering pattern, fit on train only):

| MAE | RMSE | R² | Adjusted R² |
|---|---|---|---|
| 21.140 | 41.747 | 0.347 | 0.312 |

(n=178 test rows, p=9 encoded predictor columns.)

![Residual plot](charts/10_regression_residuals.png)

**Heteroscedasticity: yes.** The residual spread visibly fans out as
predicted fare increases — tightly clustered near zero for low predicted
fares, but ranging roughly ±50 (and one outlier past +400, corresponding
to the real $512.33 first-class tickets the linear model can't reach) for
higher predicted fares. That funnel shape is the classic signature of
non-constant error variance: the model is comparatively precise for cheap
tickets and increasingly unreliable for expensive ones, which also matches
`fare`'s strong right-skew from Task 3.

### Task 14 — Final model comparison & recommendation

**Classification metrics** (all candidates, separate metric group from regression):

| model | accuracy | precision | recall | f1 | auc |
|---|---|---|---|---|---|
| Logistic Regression | 0.809 | 0.783 | 0.691 | 0.734 | 0.861 |
| Decision Tree | 0.809 | 0.815 | 0.647 | 0.721 | 0.856 |
| Random Forest | 0.809 | 0.766 | 0.721 | 0.742 | 0.821 |
| Random Forest (tuned) | **0.826** | **0.849** | 0.662 | **0.744** | 0.837 |

**Regression metrics** (separate metric group — not on the same scale as the classification metrics above):

| model | MAE | RMSE | R² | Adjusted R² |
|---|---|---|---|---|
| Linear Regression (fare) | 21.140 | 41.747 | 0.347 | 0.312 |

**Final recommendation:** I would deploy the **tuned Random Forest**
(`max_depth=5, max_features='sqrt', n_estimators=100`). It has the best
accuracy (0.826), precision (0.849), and AUC (0.837) of every candidate,
and its F1 (0.744) edges out even the untuned Random Forest (0.742) despite
using a shallower, less overfit-prone tree depth than the default. Its one
weakness is recall (0.662, versus 0.750 for the SMOTE-resampled Random
Forest from Task 11) — it misses more true survivors than the imbalance-
corrected variants — so if the deployment priority were "never miss a
survivor" over "avoid false alarms," I'd swap in the SMOTE-resampled
Random Forest instead. For a general-purpose deployment where both error
types matter, the tuned model's combination of the best accuracy, precision
and AUC makes it the strongest single default.

### Task 15 — Saved pipeline

Best pipeline (by F1 across all classification candidates: **Random Forest
(tuned)**) saved as a single fitted `Pipeline` (preprocessing +
estimator together) via `joblib.dump`:

```
analytics/models/best_titanic_pipeline.joblib
```

`02_modeling.py` reloads it with `joblib.load` and confirms it reproduces
identical predictions on 5 rows of **raw, unpreprocessed** test input
(see the end of [`outputs/02_modeling_output.txt`](outputs/02_modeling_output.txt) —
`Predictions match after reload: True`).

## Project structure

```
analytics/
  01_eda.py             # Part A: load (ONE raw load), profile, clean, EDA story
  02_modeling.py         # Part B: reads titanic.csv, full modeling pipeline
  titanic.csv             # committed raw offline fallback (Task 1)
  charts/                  # all chart PNGs referenced above
  models/
    best_titanic_pipeline.joblib   # complete fitted preprocessing + estimator
  outputs/                  # captured console output + saved metric tables (.csv)
```
