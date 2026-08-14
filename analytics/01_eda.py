"""
Part A - Titanic dataset profiling, cleaning, and data story.

This is the ONE and ONLY load of the raw dataset for the whole /analytics
module (via sns.load_dataset, network/cache). It immediately saves the raw
DataFrame to titanic.csv as a committed offline fallback, profiles it,
cleans it (missing-value threshold rule), and produces the full EDA story.
02_modeling.py continues from titanic.csv (pd.read_csv, no second network
load) rather than calling sns.load_dataset again.

Run: python analytics/01_eda.py
"""
import numpy as np
import pandas as pd
import seaborn as sns
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from pathlib import Path

ANALYTICS_DIR = Path(__file__).resolve().parent
CHARTS_DIR = ANALYTICS_DIR / "charts"
CHARTS_DIR.mkdir(exist_ok=True)

pd.set_option("display.width", 120)
pd.set_option("display.max_columns", 20)


def section(title):
    print("\n" + "=" * 80)
    print(title)
    print("=" * 80)


# ---------------------------------------------------------------------------
# Task 1: load + profile + save the raw offline fallback
# ---------------------------------------------------------------------------
section("TASK 1: Load + profile")

df = sns.load_dataset("titanic")

print("--- df.info() ---")
df.info()
print("\n--- df.describe() ---")
print(df.describe(include="all"))
print("\n--- df.shape ---")
print(df.shape)

csv_path = ANALYTICS_DIR / "titanic.csv"
df.to_csv(csv_path, index=False)
print(f"\nSaved raw offline fallback -> {csv_path}")

missing_pct = df.isna().mean().sort_values(ascending=False) * 100
missing_pct = missing_pct[missing_pct > 0]
print("\nMissing value % per column (affected columns only):")
print(missing_pct.round(2))


# ---------------------------------------------------------------------------
# Task 2: missing-value handling (threshold rule: <5% drop rows,
# 5-30% impute, >30% explicit drop-column-or-missing-category decision)
# ---------------------------------------------------------------------------
section("TASK 2: Missing-value handling")

clean = df.copy()

deck_missing_pct = df["deck"].isna().mean() * 100
print(f"deck: {deck_missing_pct:.2f}% missing (>30%) -> DROP COLUMN.")
print("  Justification: at ~77% missing, imputing would fabricate the vast")
print("  majority of the column's values rather than estimate a minority of")
print("  them; the little real signal deck carries (cabin location/tier) is")
print("  already proxied by pclass and fare, so dropping loses little.")
clean = clean.drop(columns=["deck"])

age_missing_pct = df["age"].isna().mean() * 100
age_median = df["age"].median()
print(f"\nage: {age_missing_pct:.2f}% missing (5-30% band) -> IMPUTE with median ({age_median}).")
print("  Justification: age is mildly right-skewed (a few elderly passengers")
print("  pull the mean up), so the median is a more robust central estimate")
print("  than the mean for filling the gaps.")
clean["age"] = clean["age"].fillna(age_median)

embarked_missing_pct = df["embarked"].isna().mean() * 100
embark_town_missing_pct = df["embark_town"].isna().mean() * 100
print(f"\nembarked: {embarked_missing_pct:.2f}% missing (<5%) -> DROP ROWS.")
print(f"embark_town: {embark_town_missing_pct:.2f}% missing (<5%) -> DROP ROWS.")
print("  Justification: only 2 of 891 rows (same 2 rows for both columns) -")
print("  dropping them is well under the 5% threshold and has negligible")
print("  effect on the dataset, versus guessing an embarkation port.")
clean = clean.dropna(subset=["embarked"])

print(f"\nRows before cleaning: {len(df)}, after cleaning: {len(clean)}")
remaining_missing = clean.isna().sum()
print("Remaining missing values (should be none):\n", remaining_missing[remaining_missing > 0])

# Housekeeping (not missing-value driven - these columns have 0% missing):
# drop columns that just duplicate information captured elsewhere, so EDA/
# correlation work isn't cluttered with redundant encodings of the same fact.
#   - class        : string version of pclass
#   - who           : derived from sex + age (man/woman/child)
#   - alive         : yes/no duplicate of survived
#   - embark_town   : full-name duplicate of embarked
clean = clean.drop(columns=["class", "who", "alive", "embark_town"])
print("\nDropped redundant/duplicate-encoding columns: class, who, alive, embark_town")
print("Cleaned columns:", clean.columns.tolist())
print("Cleaned shape:", clean.shape)


# ---------------------------------------------------------------------------
# Task 3: Univariate analysis - age & fare
# ---------------------------------------------------------------------------
section("TASK 3: Univariate analysis (age, fare)")

fig, axes = plt.subplots(2, 2, figsize=(12, 8))
sns.histplot(clean["age"], bins=30, kde=True, ax=axes[0, 0]); axes[0, 0].set_title("Age - histogram")
sns.boxplot(x=clean["age"], ax=axes[0, 1]); axes[0, 1].set_title("Age - box plot")
sns.histplot(clean["fare"], bins=30, kde=True, ax=axes[1, 0]); axes[1, 0].set_title("Fare - histogram")
sns.boxplot(x=clean["fare"], ax=axes[1, 1]); axes[1, 1].set_title("Fare - box plot")
fig.tight_layout()
fig.savefig(CHARTS_DIR / "01_univariate_age_fare.png", dpi=120)
plt.close(fig)
print("Saved chart -> charts/01_univariate_age_fare.png")


def iqr_outliers(series):
    q1, q3 = series.quantile(0.25), series.quantile(0.75)
    iqr = q3 - q1
    lower, upper = q1 - 1.5 * iqr, q3 + 1.5 * iqr
    outliers = series[(series < lower) | (series > upper)]
    return len(outliers), lower, upper


age_n, age_lo, age_hi = iqr_outliers(clean["age"])
fare_n, fare_lo, fare_hi = iqr_outliers(clean["fare"])
print(f"\nage IQR outliers: {age_n} (bounds: [{age_lo:.2f}, {age_hi:.2f}])")
print(f"fare IQR outliers: {fare_n} (bounds: [{fare_lo:.2f}, {fare_hi:.2f}])")

fare_mean = clean["fare"].mean()
fare_median = clean["fare"].median()
fare_mode = clean["fare"].mode().iloc[0]
print(f"\nfare mean={fare_mean:.2f}, median={fare_median:.2f}, mode={fare_mode:.2f}")
if fare_mean > fare_median > fare_mode:
    skew_direction = "right-skewed (mean > median > mode)"
elif fare_mean < fare_median < fare_mode:
    skew_direction = "left-skewed (mean < median < mode)"
else:
    skew_direction = "approximately symmetric"
print(f"fare distribution is {skew_direction}")


# ---------------------------------------------------------------------------
# Task 4: Bivariate analysis
# ---------------------------------------------------------------------------
section("TASK 4: Bivariate analysis")

male_mask = clean["sex"] == "male"
female_mask = clean["sex"] == "female"
survival_by_sex = {
    "male": clean.loc[male_mask, "survived"].mean(),
    "female": clean.loc[female_mask, "survived"].mean(),
}
print("(a) Survival rate by sex:")
for k, v in survival_by_sex.items():
    print(f"    {k}: {v:.3f}")

survival_by_pclass = {}
for pc in sorted(clean["pclass"].unique()):
    mask = clean["pclass"] == pc
    survival_by_pclass[pc] = clean.loc[mask, "survived"].mean()
print("\n(b) Survival rate by pclass:")
for k, v in survival_by_pclass.items():
    print(f"    class {k}: {v:.3f}")

survival_by_sex_pclass = {}
for sex_val, sex_mask in [("male", male_mask), ("female", female_mask)]:
    for pc in sorted(clean["pclass"].unique()):
        mask = sex_mask & (clean["pclass"] == pc)
        survival_by_sex_pclass[(sex_val, pc)] = clean.loc[mask, "survived"].mean()
print("\n(c) Survival rate by sex & pclass (combined boolean mask):")
for k, v in survival_by_sex_pclass.items():
    print(f"    {k}: {v:.3f}")

corr_cols = ["survived", "pclass", "age", "sibsp", "parch", "fare"]
corr_matrix = clean[corr_cols].corr()
print("\nCorrelation matrix (6 numeric columns):\n", corr_matrix.round(3))

fig, ax = plt.subplots(figsize=(7, 6))
sns.heatmap(corr_matrix, annot=True, fmt=".2f", cmap="coolwarm", center=0, ax=ax)
ax.set_title("Correlation matrix (survived, pclass, age, sibsp, parch, fare)")
fig.tight_layout()
fig.savefig(CHARTS_DIR / "02_correlation_heatmap.png", dpi=120)
plt.close(fig)
print("Saved chart -> charts/02_correlation_heatmap.png")

pairs = []
for i, c1 in enumerate(corr_cols):
    for c2 in corr_cols[i + 1:]:
        pairs.append((c1, c2, corr_matrix.loc[c1, c2]))
pairs.sort(key=lambda x: abs(x[2]), reverse=True)
print("\nTop 2 strongest off-diagonal correlations (by |r|):")
for c1, c2, r in pairs[:2]:
    print(f"    {c1} <-> {c2}: r = {r:.3f}")


# ---------------------------------------------------------------------------
# Task 5: Multivariate "data story" - at least 4 charts
# ---------------------------------------------------------------------------
section("TASK 5: Multivariate data story")

# Chart 1: survival rate by pclass and sex (grouped bar)
fig, ax = plt.subplots(figsize=(7, 5))
sns.barplot(data=clean, x="pclass", y="survived", hue="sex", ax=ax, errorbar=None)
ax.set_title("Survival rate by passenger class and sex")
ax.set_ylabel("Survival rate")
fig.tight_layout()
fig.savefig(CHARTS_DIR / "03_survival_by_pclass_sex.png", dpi=120)
plt.close(fig)
print("Saved chart -> charts/03_survival_by_pclass_sex.png")

# Chart 2: fare distribution by pclass, split by survival outcome
fig, ax = plt.subplots(figsize=(7, 5))
sns.boxplot(data=clean, x="pclass", y="fare", hue="survived", ax=ax)
ax.set_title("Fare distribution by class, split by survival")
fig.tight_layout()
fig.savefig(CHARTS_DIR / "04_fare_by_pclass_survived.png", dpi=120)
plt.close(fig)
print("Saved chart -> charts/04_fare_by_pclass_survived.png")

# Chart 3: age vs fare scatter, colored by survival
fig, ax = plt.subplots(figsize=(7, 5))
sns.scatterplot(data=clean, x="age", y="fare", hue="survived", alpha=0.6, ax=ax)
ax.set_title("Age vs fare, colored by survival")
fig.tight_layout()
fig.savefig(CHARTS_DIR / "05_age_vs_fare_survived.png", dpi=120)
plt.close(fig)
print("Saved chart -> charts/05_age_vs_fare_survived.png")

# Chart 4: survival rate by family size (sibsp + parch)
clean["family_size"] = clean["sibsp"] + clean["parch"]
family_survival = clean.groupby("family_size")["survived"].mean()
fig, ax = plt.subplots(figsize=(7, 5))
sns.barplot(x=family_survival.index, y=family_survival.values, ax=ax, color="steelblue")
ax.set_title("Survival rate by family size (siblings/spouses + parents/children aboard)")
ax.set_xlabel("family_size (sibsp + parch)")
ax.set_ylabel("Survival rate")
fig.tight_layout()
fig.savefig(CHARTS_DIR / "06_survival_by_family_size.png", dpi=120)
plt.close(fig)
print("Saved chart -> charts/06_survival_by_family_size.png")
print("\nSurvival rate by family_size:\n", family_survival.round(3))


# ---------------------------------------------------------------------------
# Task 6 (EDA-stage only, not used by the modeling pipeline): z-score check
# ---------------------------------------------------------------------------
section("TASK 6: EDA-stage z-score standardization check (age, fare)")

before_stats = clean[["age", "fare"]].agg(["mean", "std"])
print("Before standardization:\n", before_stats.round(3))

standardized = clean[["age", "fare"]].apply(lambda col: (col - col.mean()) / col.std())
after_stats = standardized.agg(["mean", "std"])
print("\nAfter standardization (z = (x - mean) / std):\n", after_stats.round(3))

fig, axes = plt.subplots(2, 2, figsize=(12, 8))
sns.histplot(clean["age"], bins=30, kde=True, ax=axes[0, 0]); axes[0, 0].set_title("Age - raw")
sns.histplot(standardized["age"], bins=30, kde=True, ax=axes[0, 1]); axes[0, 1].set_title("Age - standardized")
sns.histplot(clean["fare"], bins=30, kde=True, ax=axes[1, 0]); axes[1, 0].set_title("Fare - raw")
sns.histplot(standardized["fare"], bins=30, kde=True, ax=axes[1, 1]); axes[1, 1].set_title("Fare - standardized")
fig.tight_layout()
fig.savefig(CHARTS_DIR / "07_standardization_check.png", dpi=120)
plt.close(fig)
print("Saved chart -> charts/07_standardization_check.png")

print("\nDone with Part A (EDA).")
