# supervised-ml
# THE SUPERVISED ML INTERVIEW PLAYBOOK
## From Dataset to Deployment — With Intuition, Fundamentals & Interpretation

---

> **How to use this playbook:**  
> You've been given a dataset and a problem statement in an interview. Don't start coding blindly. Walk through each section sequentially. At every step, the playbook tells you:
> - **INTUITION** — *Why* are we doing this step right now?
> - **FUNDAMENTALS** — The concept's core (What, How, Assumptions)
> - **CODE** — Copy-paste-ready Python
> - **INTERPRETATION** — What do the numbers/plots *mean*? What would you *say* in an interview?
> - **DECISION** — What to do next based on what you see

---

# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# SECTION 1: DEFINE THE PROBLEM STATEMENT
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

## INTUITION: Why do this first?

> *"If I had an hour to solve a problem, I'd spend 55 minutes defining it and 5 minutes solving it."* — Einstein

The single biggest mistake in interviews: jumping to code. The interviewer wants to see you **think before you code**. Framing the problem wrong means your entire pipeline is wrong — you'll pick the wrong metric, the wrong model, the wrong evaluation.

## 1.1 Identify the Problem Type

### FUNDAMENTALS:

**Classification** = "Which category does this belong to?"
- **Binary**: Spam/not-spam, churn/no-churn, fraud/legitimate
- **Multi-class**: Which disease? Which product category? Which sentiment (pos/neg/neutral)?
- **Multi-label**: A movie can be *both* comedy *and* romance

**Regression** = "How much / how many?"
- House price, temperature tomorrow, revenue forecast, customer lifetime value

**How to tell the difference:**
```
Ask yourself: "Is the target a NUMBER on a continuous scale, or a LABEL/CATEGORY?"
  → Continuous number → Regression
  → Discrete category → Classification
  
GOTCHA: "Predict customer rating (1-5)" 
  → Looks like numbers, but it's ORDINAL CLASSIFICATION, not regression
  → Because 4.3 stars has no meaning — only 1,2,3,4,5 exist
  
GOTCHA: "Predict number of claims (0,1,2,3...)"
  → Could be regression OR Poisson regression
  → If the range is small and integer, consider classification
```

### INTERVIEW NARRATION:

> *"Before I start, let me frame the problem. We're predicting [target], which is a [binary classification / regression] task. The business goal is [reduce churn / predict price / detect fraud], so our primary metric should be [F1 / RMSE / Recall] because [reason]. I'll also track [secondary metric] to ensure we're not sacrificing [precision for recall / etc.]."*

## 1.2 Frame the Scope

```
SCOPE CHECKLIST (say this out loud in interview):
──────────────────────────────────────────────────────────────
1. WHAT is the target variable? (exact column name)
2. WHAT type? (binary/multi-class/regression)
3. WHO consumes the output? (API? Dashboard? Batch report?)
4. WHEN do we predict? (real-time vs daily batch?)
5. WHAT metric matters most? (see metric selection below)
6. WHAT's the baseline? ("If I just predict the majority class, I get X% accuracy")
7. IS there a time component? (avoid future data leaking into training)
8. ARE there fairness/bias concerns? (protected attributes like gender, race)
```

### Metric Selection Decision Tree:

```
Is it Classification?
├── Is the dataset balanced (classes roughly 50/50)?
│   ├── YES → Use Accuracy + F1-Score
│   └── NO (imbalanced) → 
│       ├── Do we care more about catching ALL positives? (fraud, disease)
│       │   └── YES → Use Recall (+ PR-AUC as primary)
│       ├── Do we care more about being RIGHT when we say positive? (spam filter)
│       │   └── YES → Use Precision (+ PR-AUC as primary)
│       └── Balance both? → Use F1-Score or PR-AUC
│
Is it Regression?
├── Are there outliers in the target?
│   ├── YES → Use MAE (robust to outliers)
│   └── NO → Use RMSE (penalizes large errors more)
├── Do we need percentage errors? → MAPE
└── Do we need relative goodness-of-fit? → R²
```

---

# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# SECTION 2: COLLECT & INSPECT THE DATA
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

## INTUITION: Why inspect before anything else?

> You need a mental model of your data. How big is it? What types are the columns? How dirty is it? This shapes every decision downstream. Spending 5 minutes here saves 50 minutes of debugging later.

## 2.1 Load & First Look

```python
import pandas as pd
import numpy as np

# ── Load ────────────────────────────────────────────────────────
df = pd.read_csv("data.csv")              # most common
# df = pd.read_csv("data.csv", sep=";", encoding="latin1",
#                   parse_dates=["date"], na_values=["NA", "?", ""])
# df = pd.read_excel("data.xlsx", sheet_name="Sheet1")
# df = pd.read_parquet("data.parquet")    # fast, typed, compressed
# df = pd.read_json("data.json", lines=True)

# ── Shape & Memory ──────────────────────────────────────────────
print(f"Rows: {df.shape[0]:,}  |  Columns: {df.shape[1]}")
print(f"Memory: {df.memory_usage(deep=True).sum() / 1e6:.1f} MB")
```

### INTERPRETATION: What to say about shape

> *"We have 50,000 rows and 25 features. That's a medium-sized dataset — large enough for gradient boosting but I'll still use cross-validation to ensure robustness."*
>
> *"With only 500 rows, we need to be careful about overfitting. I'll use simpler models (Logistic Regression, small Random Forest) and repeated K-fold CV."*

## 2.2 Essential Pandas Inspection Commands

```python
# ── Data types ──────────────────────────────────────────────────
df.dtypes
# INTERPRETATION: Check for:
#   - Numeric columns stored as 'object' → probably has non-numeric values mixed in
#   - Dates stored as 'object' → need pd.to_datetime()
#   - IDs stored as int64 → should be treated as categorical, not numeric

# ── First/Last rows ────────────────────────────────────────────
df.head(10)
df.tail(5)
df.sample(5, random_state=42)  # random rows — catches hidden patterns

# ── Column info ─────────────────────────────────────────────────
df.info()
# Shows: column name, non-null count, dtype
# KEY INSIGHT: If non-null count < total rows → that column has missing values

# ── Unique values (critical for identifying column types) ───────
df.nunique().sort_values()
# INTERPRETATION:
#   nunique = 2        → binary feature (or target)
#   nunique = 3-10     → low-cardinality categorical → one-hot encode
#   nunique = 10-50    → medium cardinality → target encoding
#   nunique = 50+      → high cardinality → frequency/target encoding or drop
#   nunique = n_rows   → likely an ID column → DROP IT (no predictive value)

# ── Duplicates ──────────────────────────────────────────────────
dup_count = df.duplicated().sum()
print(f"Duplicate rows: {dup_count} ({dup_count/len(df)*100:.2f}%)")
# If duplicates exist, ask: "Are these genuine duplicates or data collection artifacts?"
# df = df.drop_duplicates()  # remove if truly duplicate

# ── Separate column types ──────────────────────────────────────
numeric_cols = df.select_dtypes(include=np.number).columns.tolist()
cat_cols = df.select_dtypes(include=["object", "category"]).columns.tolist()
print(f"Numeric: {len(numeric_cols)} columns | Categorical: {len(cat_cols)} columns")
```

## 2.3 Core Pandas/NumPy Data Wrangling Cheatsheet

```python
# ═══════════════════════════════════════════════════════════════
# SELECTING & FILTERING
# ═══════════════════════════════════════════════════════════════
df["col"]                          # single column (Series)
df[["col1", "col2"]]              # multiple columns (DataFrame)
df.loc[0:5, "col1":"col3"]        # by label (inclusive)
df.iloc[0:5, 0:3]                 # by position (exclusive end)

# Conditional filtering
df[df["age"] > 30]                                    # single condition
df[(df["age"] > 30) & (df["city"] == "Delhi")]       # AND
df[(df["age"] > 30) | (df["city"] == "Delhi")]       # OR
df[df["city"].isin(["Delhi", "Mumbai", "Bangalore"])] # IN list
df[df["name"].str.contains("Kumar", na=False)]        # string contains
df.query("age > 30 and salary < 100000")              # query syntax

# ═══════════════════════════════════════════════════════════════
# ADDING / MODIFYING COLUMNS
# ═══════════════════════════════════════════════════════════════
df["new_col"] = df["a"] + df["b"]                    # arithmetic
df["ratio"] = df["a"] / df["b"].replace(0, np.nan)   # safe division
df["log_price"] = np.log1p(df["price"])               # log transform
df["is_high"] = (df["value"] > df["value"].median()).astype(int)  # binary flag
df["category"] = np.where(df["score"] > 80, "pass", "fail")      # conditional
df["grade"] = pd.cut(df["score"], bins=[0,40,60,80,100],          # binning
                      labels=["D","C","B","A"])
df["rank"] = df["score"].rank(method="dense", ascending=False)    # ranking
df.rename(columns={"old_name": "new_name"}, inplace=True)         # rename
df.drop(columns=["useless_col"], inplace=True)                    # drop

# ═══════════════════════════════════════════════════════════════
# SORTING
# ═══════════════════════════════════════════════════════════════
df.sort_values("age", ascending=False)                    # single column
df.sort_values(["city", "age"], ascending=[True, False])  # multiple columns
df.nlargest(10, "salary")                                 # top N
df.nsmallest(5, "age")                                    # bottom N

# ═══════════════════════════════════════════════════════════════
# GROUPBY — THE MOST IMPORTANT INTERVIEW OPERATION
# ═══════════════════════════════════════════════════════════════

# Basic aggregation
df.groupby("city")["salary"].mean()                # mean salary per city
df.groupby("city")["salary"].agg(["mean", "median", "std", "count"])

# Multiple columns, multiple aggs
df.groupby("department").agg(
    avg_salary=("salary", "mean"),
    max_salary=("salary", "max"),
    headcount=("employee_id", "count"),
    avg_age=("age", "mean")
).reset_index()

# GroupBy + Transform (adds result back as same-length column)
df["dept_avg_salary"] = df.groupby("department")["salary"].transform("mean")
df["salary_vs_dept_avg"] = df["salary"] - df["dept_avg_salary"]
# USE CASE: "How much above/below average is each employee?"

# GroupBy + Rank within group
df["rank_in_dept"] = df.groupby("department")["salary"].rank(ascending=False)

# GroupBy + Cumulative
df["running_total"] = df.groupby("customer_id")["amount"].cumsum()
df["running_count"] = df.groupby("customer_id")["amount"].cumcount() + 1

# GroupBy + Shift (previous/next value)
df["prev_purchase"] = df.groupby("customer_id")["purchase_date"].shift(1)
df["days_between"] = (df["purchase_date"] - df["prev_purchase"]).dt.days

# GroupBy + Filter (keep groups matching condition)
big_depts = df.groupby("department").filter(lambda x: len(x) >= 10)

# GroupBy + Apply (custom function per group)
def normalize(group):
    group["salary_normalized"] = (group["salary"] - group["salary"].mean()) / group["salary"].std()
    return group
df = df.groupby("department").apply(normalize).reset_index(drop=True)

# ═══════════════════════════════════════════════════════════════
# MERGING & JOINING
# ═══════════════════════════════════════════════════════════════
pd.merge(df1, df2, on="id", how="left")       # left join
pd.merge(df1, df2, on="id", how="inner")      # inner join
pd.merge(df1, df2, left_on="user_id",         # different column names
         right_on="id", how="left")
pd.concat([df1, df2], axis=0, ignore_index=True)  # stack vertically
pd.concat([df1, df2], axis=1)                      # stack horizontally

# ═══════════════════════════════════════════════════════════════
# PIVOT TABLES
# ═══════════════════════════════════════════════════════════════
pd.pivot_table(df, values="salary", index="department",
               columns="gender", aggfunc="mean")

# ═══════════════════════════════════════════════════════════════
# STRING OPERATIONS
# ═══════════════════════════════════════════════════════════════
df["name_lower"] = df["name"].str.lower()
df["first_name"] = df["name"].str.split().str[0]
df["has_email"] = df["email"].str.contains("@", na=False)
df["domain"] = df["email"].str.extract(r"@(.+)$")
df["name_len"] = df["name"].str.len()

# ═══════════════════════════════════════════════════════════════
# DATE OPERATIONS
# ═══════════════════════════════════════════════════════════════
df["date"] = pd.to_datetime(df["date"])
df["year"] = df["date"].dt.year
df["month"] = df["date"].dt.month
df["day_of_week"] = df["date"].dt.dayofweek   # 0=Monday
df["is_weekend"] = df["date"].dt.dayofweek.isin([5, 6]).astype(int)
df["quarter"] = df["date"].dt.quarter
df["days_ago"] = (pd.Timestamp.now() - df["date"]).dt.days

# ═══════════════════════════════════════════════════════════════
# NUMPY ESSENTIALS
# ═══════════════════════════════════════════════════════════════
np.mean(arr)                    # mean
np.median(arr)                  # median
np.std(arr)                     # standard deviation (population)
np.std(arr, ddof=1)            # sample std (what pandas uses)
np.percentile(arr, [25,50,75]) # percentiles
np.corrcoef(x, y)              # correlation matrix
np.log1p(arr)                  # log(1+x), safe for zeros
np.exp(arr)                    # exponential
np.clip(arr, 0, 100)          # cap values
np.where(arr > 0, arr, 0)     # conditional replacement
np.unique(arr, return_counts=True)  # unique values + counts
np.digitize(arr, bins=[0,10,20,50]) # binning
np.argsort(arr)                # indices that would sort the array
```

## 2.4 Quick Missing Value Summary

```python
missing = df.isnull().sum()
missing_pct = (missing / len(df) * 100).round(2)
missing_summary = pd.DataFrame({
    "missing_count": missing,
    "missing_pct": missing_pct,
    "dtype": df.dtypes
}).query("missing_count > 0").sort_values("missing_pct", ascending=False)
print(missing_summary)
```

### INTERPRETATION TEMPLATE:

> *"I see that `income` has 12% missing values and `occupation` has 35% missing. For income, I'll use median imputation since it's numeric and the distribution is skewed. For occupation at 35% missing, I have two options: (1) create a 'missing' category since the absence itself may be informative, or (2) use KNN imputation. I'll also create a binary flag `occupation_missing` to let the model learn from the missingness pattern."*

---

# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# SECTION 3: EXPLORATORY DATA ANALYSIS (EDA) + STATISTICAL TESTS
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

## INTUITION: Why EDA before modelling?

> **EDA is detective work.** You're looking for clues: Which features matter? Is the target balanced? Are there hidden patterns? Are there data quality issues that will break your model?
>
> In an interview, EDA shows you can *think* — not just apply sklearn functions.

## 3.1 Descriptive Statistics — The Foundation

```python
desc = df[numeric_cols].describe().T
desc["median"] = df[numeric_cols].median()
desc["skew"] = df[numeric_cols].skew()
desc["kurtosis"] = df[numeric_cols].kurtosis()
desc["iqr"] = desc["75%"] - desc["25%"]
desc["cv"] = (desc["std"] / desc["mean"]).abs()   # coefficient of variation
print(desc[["count", "mean", "median", "std", "min", "max", "skew", "kurtosis", "cv"]])
```

### FUNDAMENTALS — What each statistic tells you:

```
STATISTIC       WHAT IT IS                          INTERVIEW INTERPRETATION
─────────────────────────────────────────────────────────────────────────────
mean            Average value                       Central tendency (sensitive to outliers)
median          Middle value (50th percentile)      Central tendency (robust to outliers)
mean ≫ median   → Right-skewed distribution         "A few very large values are pulling the mean up"
mean ≪ median   → Left-skewed distribution          "A few very small values are pulling the mean down"
mean ≈ median   → Roughly symmetric                 "The distribution is fairly symmetric"

std             Spread around the mean              Higher = more variation = potentially noisy feature
IQR             Q3 − Q1 (middle 50% spread)         Robust measure of spread (ignores outliers)

skewness        Asymmetry of distribution
  |skew| < 0.5  → approximately symmetric           "This feature looks normally distributed"
  0.5-1.0        → moderately skewed                "There's some skew; I may apply a log transform"
  |skew| > 1.0   → highly skewed                    "This is heavily skewed. Log/sqrt transform needed"

kurtosis        Tail heaviness (excess kurtosis, where normal = 0)
  kurtosis > 0   → heavy tails (leptokurtic)        "More outliers than a normal distribution"
  kurtosis < 0   → light tails (platykurtic)        "Fewer extreme values than normal"
  kurtosis > 3   → VERY heavy tails                 "Definitely outliers to handle"

CV              std/mean (coefficient of variation)  
  CV > 1          → high relative variability        "This feature varies wildly relative to its mean"
  CV < 0.1        → low variability                  "Nearly constant — may not be useful as a feature"
```

## 3.2 Target Variable Analysis

### INTUITION: This is the SINGLE MOST IMPORTANT EDA step. Everything flows from understanding your target.

```python
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats

sns.set_theme(style="whitegrid", palette="husl", font_scale=1.1)
target = "target_col"  # ← replace

# ── FOR CLASSIFICATION ──────────────────────────────────────────
if df[target].nunique() <= 20:
    counts = df[target].value_counts()
    pcts = df[target].value_counts(normalize=True) * 100
    balance_ratio = counts.min() / counts.max()
    
    print("CLASS DISTRIBUTION:")
    for cls in counts.index:
        print(f"  Class {cls}: {counts[cls]:,} samples ({pcts[cls]:.1f}%)")
    print(f"\nBalance ratio: {balance_ratio:.3f}")
    
    fig, ax = plt.subplots(figsize=(8, 5))
    counts.plot.bar(ax=ax, color=sns.color_palette("husl", len(counts)))
    for i, (v, p) in enumerate(zip(counts.values, pcts.values)):
        ax.text(i, v + 0.5, f"{v:,}\n({p:.1f}%)", ha="center", fontsize=10)
    ax.set_title("Target Distribution")
    ax.set_ylabel("Count")
    plt.tight_layout()
    plt.show()
```

### INTERPRETATION — Class Imbalance:

```
BALANCE RATIO    SEVERITY          WHAT TO DO                    INTERVIEW NARRATION
──────────────────────────────────────────────────────────────────────────────────────
> 0.6            Balanced          Nothing special needed        "Classes are fairly balanced, 
                                                                  I'll use standard F1/accuracy"
0.2 - 0.6        Moderate          class_weight="balanced"      "There's moderate imbalance. I'll 
                                   in the model                  use class weights and track F1"
0.05 - 0.2       Significant       SMOTE + class_weight +       "Significant imbalance — accuracy 
                                   PR-AUC as metric              is misleading here. A dummy model
                                                                  predicting majority gets 90%+. 
                                                                  I'll use PR-AUC and F1 instead"
< 0.05           Severe            SMOTE-Tomek + undersampling  "Extreme imbalance. I'll focus on
                                   + PR-AUC + threshold tuning   precision-recall tradeoffs"
```

```python
# ── FOR REGRESSION ──────────────────────────────────────────────
if df[target].nunique() > 20:
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))
    
    # Raw distribution
    sns.histplot(df[target], kde=True, ax=axes[0], bins=50)
    axes[0].axvline(df[target].mean(), color="red", ls="--", label=f"Mean: {df[target].mean():.2f}")
    axes[0].axvline(df[target].median(), color="green", ls="--", label=f"Median: {df[target].median():.2f}")
    axes[0].legend()
    axes[0].set_title("Target Distribution")
    
    # Q-Q Plot (normality check)
    stats.probplot(df[target].dropna(), dist="norm", plot=axes[1])
    axes[1].set_title("Q-Q Plot")
    
    # Log-transformed
    log_target = np.log1p(df[target].clip(lower=0))
    sns.histplot(log_target, kde=True, ax=axes[2], bins=50)
    axes[2].set_title("Log-Transformed Target")
    
    plt.tight_layout()
    plt.show()
    
    print(f"Skewness: {df[target].skew():.3f}")
    print(f"Kurtosis: {df[target].kurtosis():.3f}")
```

### INTERPRETATION — Regression Target:

```
Q-Q PLOT: Points should follow the diagonal line
  ✓ Points ON the line → Normal distribution → Linear regression assumptions met
  ✗ S-curve at ends → Heavy tails (outliers)
  ✗ Curve upward at right → Right-skewed → Apply log transform to target
  ✗ Steps/flat parts → Discrete or censored values

SKEWED TARGET → INTERVIEW NARRATION:
"The target is right-skewed (skewness=2.1). I'll train on log-transformed target 
and exponentiate predictions back. This helps because: (1) RMSE on raw values would 
be dominated by expensive houses, and (2) most models assume roughly normal error distribution."
```

## 3.3 Univariate Analysis — Understanding Each Feature

### INTUITION: Before looking at feature-target relationships, understand each feature independently. This catches data quality issues.

```python
# ── Numeric Features: Distribution + Outliers ──────────────────
for col in numeric_cols[:10]:  # limit for interview setting
    fig, axes = plt.subplots(1, 3, figsize=(16, 4))
    
    # Histogram + KDE
    sns.histplot(df[col].dropna(), kde=True, ax=axes[0], bins=40)
    axes[0].axvline(df[col].mean(), color="r", ls="--", label="mean")
    axes[0].axvline(df[col].median(), color="g", ls="--", label="median")
    axes[0].legend()
    axes[0].set_title(f"{col} — Distribution")
    
    # Box plot
    sns.boxplot(x=df[col], ax=axes[1])
    axes[1].set_title(f"{col} — Box Plot")
    
    # Violin plot
    sns.violinplot(y=df[col], ax=axes[2], inner="quartile")
    axes[2].set_title(f"{col} — Violin Plot")
    
    plt.tight_layout()
    plt.show()
```

### HOW TO READ THESE PLOTS (Interview Narration):

```
HISTOGRAM + KDE:
  "I see a bell-shaped curve → roughly normal"
  "Long right tail → right-skewed, may need log transform"
  "Two peaks → bimodal, possibly two sub-populations"
  "Spike at zero → many zero values, consider zero-inflation"
  "Flat/uniform → not much discriminating power on its own"

BOX PLOT:
  ┌─────────────────────────────────────────────────────┐
  │     ○   ├──┤   ┌──────┬──────┐   ├──┤   ○   ○     │
  │  outliers│   │  Q1    │median│ Q3  │  │ outliers    │
  │         min* └──────────────────┘ max*              │
  │              *whiskers = Q1/Q3 ± 1.5×IQR            │
  └─────────────────────────────────────────────────────┘
  "The box is the IQR (middle 50% of data)"
  "The line inside the box is the median"
  "Dots beyond whiskers are outliers (> 1.5×IQR from box)"
  "If box is far left with long right whisker → right-skewed"

VIOLIN PLOT:
  "Like a box plot but shows the density"
  "Wide areas = many values, narrow = few values"
  "Better than box plots for seeing bimodal distributions"
```

```python
# ── Categorical Features ────────────────────────────────────────
for col in cat_cols:
    print(f"\n{col}: {df[col].nunique()} unique values")
    top10 = df[col].value_counts().head(10)
    print(top10)
    
    if df[col].nunique() <= 20:
        fig, ax = plt.subplots(figsize=(10, 5))
        df[col].value_counts().plot.bar(ax=ax)
        ax.set_title(f"{col} — Value Counts")
        plt.xticks(rotation=45, ha="right")
        plt.tight_layout()
        plt.show()
```

## 3.4 Bivariate Analysis — Feature ↔ Target Relationships

### INTUITION: NOW we look at which features actually relate to the target. This is the core of feature selection by human judgment.

```python
# ═══════════════════════════════════════════════════════════════
# A. CORRELATION MATRIX (Numeric ↔ Numeric)
# ═══════════════════════════════════════════════════════════════

corr = df[numeric_cols].corr()

# Heatmap
mask = np.triu(np.ones_like(corr, dtype=bool))
fig, ax = plt.subplots(figsize=(12, 10))
sns.heatmap(corr, mask=mask, annot=True, fmt=".2f", cmap="RdBu_r",
            center=0, vmin=-1, vmax=1, square=True, ax=ax,
            linewidths=0.5)
ax.set_title("Pearson Correlation Matrix")
plt.tight_layout()
plt.show()
```

### FUNDAMENTALS — Correlation:

```
PEARSON CORRELATION (r):
  What: Measures LINEAR relationship between two variables
  Range: -1 to +1
  Assumptions: Both variables roughly normal, linear relationship
  
  r = 0.0      → No linear relationship (could still have non-linear!)
  |r| = 0.1-0.3 → Weak correlation
  |r| = 0.3-0.7 → Moderate correlation
  |r| = 0.7-1.0 → Strong correlation
  
  CRITICAL: Correlation ≠ Causation
  CRITICAL: Pearson misses non-linear relationships!
  
SPEARMAN CORRELATION (ρ):
  What: Measures MONOTONIC relationship (preserves rank order)
  When to use: Non-normal data, ordinal data, non-linear but monotonic
  No assumption of normality
  
KENDALL TAU (τ):
  What: Measures ordinal association
  When to use: Small samples, many tied values
  More robust than Spearman but slower
```

### INTERVIEW NARRATION for Correlation Matrix:

> *"I see that `rooms` and `area` are strongly correlated (r=0.89). This multicollinearity could inflate coefficients in linear models. I'll either drop one, use PCA, or rely on tree-based models which handle this naturally."*
>
> *"The correlation of `income` with our target `churn` is only -0.15. But that's Pearson — it only catches linear relationships. I'll check the distribution across classes next."*

```python
# ═══════════════════════════════════════════════════════════════
# B. FEATURE vs TARGET (Classification)
# ═══════════════════════════════════════════════════════════════
if df[target].nunique() <= 10:
    for col in numeric_cols:
        if col == target: continue
        fig, axes = plt.subplots(1, 2, figsize=(14, 5))
        
        # Box plot by class
        sns.boxplot(data=df, x=target, y=col, ax=axes[0])
        axes[0].set_title(f"{col} by {target}")
        
        # Overlapping KDE by class
        for cls in df[target].unique():
            subset = df[df[target] == cls][col].dropna()
            sns.kdeplot(subset, label=f"Class {cls}", ax=axes[1])
        axes[1].set_title(f"{col} — KDE by Class")
        axes[1].legend()
        
        plt.tight_layout()
        plt.show()
```

### HOW TO INTERPRET Feature vs Target Plots:

```
BOX PLOTS BY CLASS:
  ✓ Boxes at DIFFERENT heights → feature discriminates between classes → USEFUL
  ✗ Boxes at SAME height → feature doesn't help separate classes → may drop
  
  "I see that class 1 has significantly higher 'balance' values than class 0.
   The medians are clearly separated and the IQR ranges barely overlap. 
   This tells me 'balance' will be a strong predictor."

KDE OVERLAY:
  ✓ Curves are SEPARATED → feature is discriminative
  ✗ Curves OVERLAP completely → feature has no discriminating power
  
  "The KDE curves for 'age' overlap almost entirely between churners 
   and non-churners. Age alone won't separate the classes, but it may
   still contribute in combination with other features."
```

```python
# ═══════════════════════════════════════════════════════════════
# C. FEATURE vs TARGET (Regression)
# ═══════════════════════════════════════════════════════════════
if df[target].nunique() > 20:
    for col in numeric_cols[:8]:
        if col == target: continue
        fig, ax = plt.subplots(figsize=(8, 5))
        sns.scatterplot(data=df.sample(min(2000, len(df))), x=col, y=target, alpha=0.3, ax=ax)
        sns.regplot(data=df, x=col, y=target, scatter=False, lowess=True, color="red", ax=ax)
        r, p = stats.pearsonr(df[col].dropna(), df[target].dropna())
        ax.set_title(f"{col} vs {target}  (r={r:.3f}, p={p:.2e})")
        plt.show()
```

### INTERPRETATION:

```
SCATTER + LOWESS LINE:
  Straight diagonal up → positive linear relationship → good for linear regression
  Straight diagonal down → negative linear relationship
  Curved (e.g., U-shape) → non-linear → trees will capture, linear models won't
  Random cloud → no clear relationship → weak feature
  Funnel shape (wider spread on one end) → heteroscedasticity → violates 
    linear regression assumption → consider log transform or robust regression
```

```python
# ═══════════════════════════════════════════════════════════════
# D. CATEGORICAL vs TARGET
# ═══════════════════════════════════════════════════════════════
for col in cat_cols:
    if col == target: continue
    
    # For classification: stacked proportions
    if df[target].nunique() <= 10:
        ct = pd.crosstab(df[col], df[target], normalize="index")
        ct.plot.bar(stacked=True, figsize=(10, 5), title=f"{col} vs {target}")
        plt.ylabel("Proportion")
        plt.tight_layout()
        plt.show()
    
    # For regression: mean target per category
    else:
        means = df.groupby(col)[target].agg(["mean", "count"]).sort_values("mean", ascending=False)
        print(f"\n{col} — Mean {target}:")
        print(means.head(15))
```

## 3.5 Multicollinearity Check (VIF)

### FUNDAMENTALS:

```
VARIANCE INFLATION FACTOR (VIF):
  What: Measures how much a feature is linearly predicted by OTHER features
  How: For each feature, regress it against all other features. 
       VIF = 1 / (1 - R²)
  Why: High multicollinearity → unstable coefficients in linear models,
       inflated standard errors, unreliable p-values
  
  VIF = 1      → No multicollinearity (impossible to predict from others)
  VIF 1-5      → Acceptable
  VIF 5-10     → Moderate multicollinearity (investigate)
  VIF > 10     → Severe multicollinearity (action needed)
  
  ACTIONS:
  - Drop one of the correlated features
  - Use PCA to combine correlated features
  - Use Ridge/Lasso (regularization handles multicollinearity)
  - Tree-based models are IMMUNE to multicollinearity
  
  INTERVIEW: "I'm checking VIF because I plan to try Logistic Regression,
  which assumes features are reasonably independent."
```

```python
from sklearn.preprocessing import StandardScaler
from statsmodels.stats.outliers_influence import variance_inflation_factor

X_vif = df[numeric_cols].dropna()
X_scaled = StandardScaler().fit_transform(X_vif)

vif = pd.DataFrame({
    "Feature": numeric_cols,
    "VIF": [variance_inflation_factor(X_scaled, i) for i in range(X_scaled.shape[1])]
}).sort_values("VIF", ascending=False)
print(vif)
```

## 3.6 Statistical Hypothesis Tests

### INTUITION: EDA plots give you visual intuition. Statistical tests give you mathematical confidence. In an interview, saying "this looks different" is weaker than "this is statistically significantly different (p < 0.001)."

### FUNDAMENTALS — Hypothesis Testing:

```
THE FRAMEWORK:
  H0 (null hypothesis): "There is NO difference / NO relationship"
  H1 (alternative):     "There IS a difference / relationship"
  
  p-value: Probability of seeing this data IF H0 were true
  
  p < 0.05  → Reject H0 → "Statistically significant" (convention)
  p < 0.01  → Strongly significant
  p < 0.001 → Highly significant
  p > 0.05  → Fail to reject H0 → "Not statistically significant"
  
  CRITICAL: p-value is NOT the probability that H0 is true!
  CRITICAL: Statistical significance ≠ practical significance
            (with enough data, even tiny differences become "significant")
            
  → Always report EFFECT SIZE alongside p-value
```

### DECISION TREE — Which Test to Use:

```
Comparing NUMERIC feature across 2 GROUPS:
├── Both groups approximately normal?
│   ├── YES → Welch's t-test (ttest_ind with equal_var=False)
│   │         Assumption: normality (robust if n>30 by CLT)
│   └── NO  → Mann-Whitney U test (non-parametric)
│             Assumption: independent samples
│
Comparing NUMERIC feature across 3+ GROUPS:
├── All groups approximately normal + equal variances?
│   ├── YES → One-way ANOVA (f_oneway)
│   │         Assumption: normality + equal variance (Levene's test)
│   └── NO  → Kruskal-Wallis test (non-parametric)
│
Testing if two CATEGORICAL variables are related:
└── Chi-Square test of independence (chi2_contingency)
    Assumption: Expected frequency ≥ 5 in each cell
    
Testing NORMALITY:
├── n < 5000 → Shapiro-Wilk (most powerful for small samples)
├── n ≥ 5000 → D'Agostino-Pearson (normaltest)
└── Any n    → Kolmogorov-Smirnov (less powerful but general)
```

```python
from scipy.stats import (
    shapiro, normaltest, ttest_ind, mannwhitneyu,
    f_oneway, kruskal, chi2_contingency, pearsonr, spearmanr, levene
)

# ═══════════════════════════════════════════════════════════════
# NORMALITY TEST (always do first — it determines which tests to use)
# ═══════════════════════════════════════════════════════════════
for col in numeric_cols[:5]:
    data = df[col].dropna()
    sample = data.sample(min(5000, len(data)), random_state=42)
    stat, p = shapiro(sample)
    verdict = "✓ Normal" if p > 0.05 else "✗ Not Normal"
    print(f"{col}: Shapiro p={p:.4e} → {verdict}")

# ═══════════════════════════════════════════════════════════════
# BINARY CLASSIFICATION: Feature differences between classes
# ═══════════════════════════════════════════════════════════════
if df[target].nunique() == 2:
    classes = df[target].unique()
    print(f"\nComparing features: {target}={classes[0]} vs {target}={classes[1]}")
    print("-" * 70)
    
    test_results = []
    for col in numeric_cols:
        if col == target: continue
        g0 = df.loc[df[target] == classes[0], col].dropna()
        g1 = df.loc[df[target] == classes[1], col].dropna()
        
        # Welch's t-test (parametric)
        t_stat, t_p = ttest_ind(g0, g1, equal_var=False)
        
        # Mann-Whitney (non-parametric)
        u_stat, u_p = mannwhitneyu(g0, g1, alternative="two-sided")
        
        # Cohen's d (effect size)
        pooled_std = np.sqrt(((len(g0)-1)*g0.std()**2 + (len(g1)-1)*g1.std()**2) 
                             / (len(g0)+len(g1)-2))
        d = abs(g0.mean() - g1.mean()) / pooled_std if pooled_std > 0 else 0
        
        test_results.append({
            "Feature": col,
            "t-test p": t_p,
            "Mann-Whitney p": u_p,
            "Cohen_d": round(d, 3),
            "Effect": "small" if d < 0.5 else "medium" if d < 0.8 else "LARGE"
        })
    
    test_df = pd.DataFrame(test_results).sort_values("Cohen_d", ascending=False)
    print(test_df.to_string(index=False))

# ═══════════════════════════════════════════════════════════════
# CHI-SQUARE: Categorical features vs categorical target
# ═══════════════════════════════════════════════════════════════
for col in cat_cols:
    if col == target: continue
    ct = pd.crosstab(df[col], df[target])
    chi2, p, dof, expected = chi2_contingency(ct)
    n = ct.sum().sum()
    min_dim = min(ct.shape) - 1
    cramers_v = np.sqrt(chi2 / (n * min_dim)) if min_dim > 0 else 0
    
    print(f"\n{col} vs {target}:")
    print(f"  Chi²={chi2:.2f}, p={p:.4e}, Cramér's V={cramers_v:.3f}")
    print(f"  → {'SIGNIFICANT' if p < 0.05 else 'Not significant'}"
          f" | Effect: {'weak' if cramers_v < 0.1 else 'moderate' if cramers_v < 0.3 else 'STRONG'}")
```

### EFFECT SIZE — What to Say in Interview:

```
COHEN'S d (for continuous features, 2 groups):
  d < 0.2  → Negligible  → "Barely any practical difference"
  d = 0.2  → Small       → "Small but potentially meaningful"
  d = 0.5  → Medium      → "Moderate practical difference"
  d = 0.8+ → Large       → "Substantial difference — strong predictor"

CRAMÉR'S V (for categorical features):
  V < 0.1  → Negligible  → "Barely any association"
  V = 0.1  → Small       
  V = 0.3  → Medium      → "Moderate association — worth keeping"
  V = 0.5+ → Large       → "Strong association — definitely predictive"

ETA-SQUARED η² (for ANOVA, 3+ groups):
  η² < 0.01 → Negligible
  η² = 0.06 → Small-Medium
  η² = 0.14 → Large

INTERVIEW TEMPLATE:
"Feature X has Cohen's d = 0.72, which is a medium-to-large effect. 
Even though the p-value is very small (p < 0.001), I focus on effect size 
because with large datasets, even trivial differences become statistically 
significant. The effect size tells me this is practically meaningful."
```

## 3.7 Multivariate Visualization (PCA, t-SNE)

### FUNDAMENTALS — PCA:

```
WHAT: Principal Component Analysis — finds new axes (components) that 
      capture maximum variance in the data
HOW:  Decomposes the covariance matrix into eigenvectors (directions) 
      and eigenvalues (variance captured)
WHY:  Visualize high-dimensional data in 2D, check for natural clusters
ASSUMPTION: Linear relationships between features

SCREE PLOT: Shows cumulative variance explained
  "First 2 components explain 75% of variance → good 2D representation"
  "Need 15 components for 95% → data is truly high-dimensional"
```

```python
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

X_viz = df[numeric_cols].dropna()
X_scaled = StandardScaler().fit_transform(X_viz)

# PCA
pca = PCA(n_components=2)
X_pca = pca.fit_transform(X_scaled)

fig, ax = plt.subplots(figsize=(10, 7))
if df[target].nunique() <= 10:
    for cls in df[target].unique():
        mask = df.loc[X_viz.index, target] == cls
        ax.scatter(X_pca[mask, 0], X_pca[mask, 1], label=f"Class {cls}", alpha=0.5, s=15)
    ax.legend()
else:
    scatter = ax.scatter(X_pca[:, 0], X_pca[:, 1], 
                         c=df.loc[X_viz.index, target], cmap="viridis", alpha=0.5, s=15)
    plt.colorbar(scatter)
ax.set_xlabel(f"PC1 ({pca.explained_variance_ratio_[0]*100:.1f}% var)")
ax.set_ylabel(f"PC2 ({pca.explained_variance_ratio_[1]*100:.1f}% var)")
ax.set_title("PCA 2D Projection")
plt.show()

# Scree plot
pca_full = PCA().fit(X_scaled)
cumvar = np.cumsum(pca_full.explained_variance_ratio_)
fig, ax = plt.subplots(figsize=(8, 5))
ax.plot(range(1, len(cumvar)+1), cumvar, "bo-")
ax.axhline(0.95, color="r", ls="--", label="95% variance")
ax.set_xlabel("# Components")
ax.set_ylabel("Cumulative Variance Explained")
ax.set_title("Scree Plot")
ax.legend()
plt.show()
n95 = np.argmax(cumvar >= 0.95) + 1
print(f"Components for 95% variance: {n95} (out of {len(cumvar)})")
```

### INTERPRETATION of PCA Plot:

```
WHAT TO LOOK FOR:                      INTERVIEW NARRATION
───────────────────────────────────────────────────────────────────
Distinct clusters by color          "Classes are well-separated in PCA space.
                                     Even a linear model should perform well."

Overlapping clouds                  "Classes overlap significantly in the first
                                     2 PCs. We'll need non-linear models (trees,
                                     SVM with RBF kernel) or more features."

One elongated direction             "PC1 captures most variance — there's one
                                     dominant source of variation (often a
                                     'size' effect)."

Outlier points far from cluster     "There are potential outliers visible at
                                     the edges — worth investigating."
```

## 3.8 Automated EDA (Quick Wins)

```python
# ── ydata-profiling (formerly pandas-profiling) ─────────────────
# pip install ydata-profiling
from ydata_profiling import ProfileReport
report = ProfileReport(df, title="EDA Report", explorative=True)
report.to_file("eda_report.html")

# ── Sweetviz ────────────────────────────────────────────────────
# pip install sweetviz
import sweetviz as sv
report = sv.analyze(df, target_feat=target)
report.show_html("sweetviz.html")
```

> *"I'll use automated profiling to get a quick overview, then deep-dive into specific features based on what looks interesting."*

# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# SECTION 4: PREPROCESS THE DATA
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

## INTUITION: Why preprocess?

> Raw data is messy. Models are mathematical functions. You can't feed "NaN", "??", or "Male/Female" directly into a matrix multiplication. Preprocessing bridges the gap between real-world data and what algorithms can consume. Every preprocessing choice is a modeling choice — it embeds your assumptions into the data.

## 4.1 Handle Missing Values

### FUNDAMENTALS — Types of Missingness:

```
TYPE    NAME                    MEANING                            EXAMPLE
─────────────────────────────────────────────────────────────────────────────
MCAR    Missing Completely      Missingness is random,             Sensor randomly
        At Random               unrelated to any variable          malfunctions

MAR     Missing At Random       Missingness depends on             Rich people skip
                                OBSERVED variables                 income question

MNAR    Missing Not At          Missingness depends on             Sick patients miss
        Random                  the MISSING value itself           follow-up appointments
        
WHY IT MATTERS:
  MCAR → Any imputation method works
  MAR  → Multiple imputation (MICE/IterativeImputer) is best
  MNAR → Simple imputation WILL introduce bias → need domain knowledge
         or model-based approach

HOW TO DETECT:
  MCAR: missingness of X is uncorrelated with any other variable
  MAR:  missingness of X correlates with observed variable Y
  MNAR: can't be fully verified from data alone (need domain knowledge)
```

```python
# ── Visualize missingness patterns ──────────────────────────────
import missingno as msno  # pip install missingno

msno.matrix(df, figsize=(14, 6), fontsize=10)
plt.title("Missing Value Matrix")
plt.show()
# INTERPRETATION: White = missing. Look for PATTERNS:
#   Random white spots → MCAR (good)
#   Columns missing together → correlated missingness → MAR
#   Blocks of white → systematic data collection issues

msno.heatmap(df, figsize=(10, 8))
plt.title("Missing Value Correlation")
plt.show()
# INTERPRETATION: Correlation of missingness between columns
#   High positive = "when A is missing, B tends to be missing too"
#   → They may come from the same source/process
```

### DECISION FRAMEWORK — Which Imputation to Use:

```
MISSING %    FEATURE TYPE    STRATEGY              RATIONALE
─────────────────────────────────────────────────────────────────────
< 5%         Numeric         Median imputation     Simple, robust to outliers
< 5%         Categorical     Mode imputation       Most common value
5-30%        Numeric         KNN Imputer           Uses similar rows
5-30%        Numeric         IterativeImputer      Models feature from others (MICE)
5-30%        Categorical     "Missing" category    Missingness may be informative
> 30%        Any             Consider dropping      Too much noise from imputation
Any %        Any             Create binary flag     Let model learn from missingness pattern
Time series  Any             Forward/backward fill  Temporal continuity
```

```python
from sklearn.impute import SimpleImputer, KNNImputer
from sklearn.experimental import enable_iterative_imputer
from sklearn.impute import IterativeImputer

# ── STEP 1: Create missing flags BEFORE imputing ───────────────
# WHY: The fact that a value is missing can itself be a signal
for col in df.columns[df.isnull().any()]:
    df[f"{col}_is_missing"] = df[col].isnull().astype(int)
# INTERVIEW: "I create missing indicators because in contexts like
# credit scoring, a missing income field might signal the applicant
# chose not to disclose — which is itself informative."

# ── STEP 2: Impute ─────────────────────────────────────────────

# Median (robust to outliers, good default for skewed data)
df["income"].fillna(df["income"].median(), inplace=True)

# Mean (preserves distribution mean, but pulled by outliers)
df["score"].fillna(df["score"].mean(), inplace=True)

# Mode (for categorical)
df["city"].fillna(df["city"].mode()[0], inplace=True)

# GroupBy + Median (smarter — impute within context)
# WHY: "A missing salary for an engineer should be imputed differently
#        than for a salesperson"
df["salary"] = df.groupby("department")["salary"].transform(
    lambda x: x.fillna(x.median())
)

# KNN Imputer (uses K nearest rows based on other features)
# ASSUMPTION: Similar samples have similar values
# WHEN: Features have meaningful distance relationships
knn_imp = KNNImputer(n_neighbors=5, weights="distance")
df[numeric_cols] = knn_imp.fit_transform(df[numeric_cols])

# IterativeImputer (MICE — Multiple Imputation by Chained Equations)
# HOW: For each feature with missing values, build a regression model
#      using all other features as predictors. Iterate until convergence.
# WHEN: MAR mechanism, complex inter-feature relationships
# ASSUMPTION: Linear relationships between features (by default)
iter_imp = IterativeImputer(max_iter=10, random_state=42)
df[numeric_cols] = iter_imp.fit_transform(df[numeric_cols])

# Constant fill (categorical — "Unknown" or "Missing")
df["category"].fillna("Unknown", inplace=True)
# INTERVIEW: "I use 'Unknown' instead of mode because mode imputation
# assumes missing values follow the same distribution as observed,
# which may not be true."
```

## 4.2 Handle Outliers

### FUNDAMENTALS:

```
WHAT IS AN OUTLIER? A data point significantly different from others.
Not all outliers are errors! They could be:
  ✓ Genuine extreme values (a billionaire in income data)
  ✓ Measurement errors (age = -5 or 999)
  ✓ Data entry errors (salary = 1 instead of 100000)

DETECTION METHODS:
──────────────────────────────────────────────────────────────────────

IQR METHOD:
  How: Lower = Q1 - 1.5×IQR,  Upper = Q3 + 1.5×IQR
  Assumption: Roughly symmetric distribution
  Strength: Non-parametric, robust
  Weakness: Can flag too many points in skewed distributions
  
Z-SCORE:
  How: z = (x - mean) / std.  Outlier if |z| > 3
  Assumption: Normal distribution
  Strength: Simple, intuitive (">3 std from mean")
  Weakness: Mean and std are THEMSELVES affected by outliers
  
MODIFIED Z-SCORE (preferred):
  How: Uses MEDIAN and MAD instead of mean/std
  Strength: Not affected by the very outliers it's trying to detect
  
ISOLATION FOREST:
  How: Randomly splits data; outliers are isolated in fewer splits
  Assumption: None (model-based)
  Strength: Catches MULTIVARIATE outliers (point normal in each dim
            individually, but anomalous in combination)
  When: High-dimensional data, complex outlier patterns

TREATMENT DECISION:
  "Is this a real value or an error?"
  ├── ERROR → Fix or remove
  ├── REAL but extreme → Winsorize/cap (don't lose the information)
  └── UNSURE → Cap at 1st/99th percentile (safe default)
```

```python
# ── IQR Detection + Capping ─────────────────────────────────────
def cap_outliers_iqr(series, factor=1.5):
    """Cap outliers at IQR boundaries. Returns capped series."""
    Q1, Q3 = series.quantile(0.25), series.quantile(0.75)
    IQR = Q3 - Q1
    lower, upper = Q1 - factor * IQR, Q3 + factor * IQR
    n_outliers = ((series < lower) | (series > upper)).sum()
    pct = n_outliers / len(series) * 100
    print(f"  {series.name}: {n_outliers} outliers ({pct:.1f}%) | "
          f"Capping to [{lower:.2f}, {upper:.2f}]")
    return series.clip(lower=lower, upper=upper)

for col in numeric_cols:
    df[col] = cap_outliers_iqr(df[col])
# INTERVIEW: "I'm using winsorization rather than removal because I don't
# want to lose samples. Capping at IQR bounds preserves the rank order."

# ── Isolation Forest (multivariate) ─────────────────────────────
from sklearn.ensemble import IsolationForest
iso = IsolationForest(contamination=0.05, random_state=42, n_jobs=-1)
df["is_outlier"] = iso.fit_predict(df[numeric_cols]) == -1
print(f"Multivariate outliers: {df['is_outlier'].sum()} ({df['is_outlier'].mean()*100:.1f}%)")
# DECISION: Investigate these points. Remove only if clearly erroneous.

# ── Log Transform for skewed features ───────────────────────────
# WHY: Pulls in extreme values, makes distribution more normal-like
# WHEN: Right-skewed features (income, price, count data)
# ALWAYS USE np.log1p (log(1+x)) to handle zeros safely
skewed_cols = df[numeric_cols].skew().abs().sort_values(ascending=False)
skewed_features = skewed_cols[skewed_cols > 1.0].index.tolist()
for col in skewed_features:
    df[f"{col}_log"] = np.log1p(df[col].clip(lower=0))
    print(f"  {col}: skew {df[col].skew():.2f} → {df[f'{col}_log'].skew():.2f} (after log)")
```

## 4.3 Encode Categorical Variables

### FUNDAMENTALS — Encoding Decision Map:

```
          ┌─── Is there a natural ORDER? ───┐
          │                                   │
         YES                                  NO
          │                                   │
   Ordinal Encoding                    ┌── Cardinality? ──┐
   (low=1, med=2, high=3)             │                    │
                                     LOW (2-10)        HIGH (10+)
                                       │                    │
                                  One-Hot Encoding    Target Encoding
                                  (creates N-1 cols)  (or Frequency Encoding)
                                  
SPECIAL CASES:
  Binary (2 values) → Label Encoding (0/1) — always safe
  Tree models → Label Encoding works fine (trees split on thresholds)
  Linear models → Must use One-Hot (trees handle arbitrary orderings, 
                   linear models assume the numbers have magnitude meaning)
```

```python
from sklearn.preprocessing import LabelEncoder, OrdinalEncoder, OneHotEncoder
import category_encoders as ce  # pip install category_encoders

# ── One-Hot (low cardinality, no ordinal relationship) ──────────
# HOW: Creates binary column for each category
# WHY: No artificial ordering imposed
# WHEN: < 10 categories, linear models, neural nets
# GOTCHA: drop_first=True → avoids multicollinearity (dummy trap)
df = pd.get_dummies(df, columns=["color", "city"], drop_first=True, dtype=int)

# ── Ordinal Encoding (natural order exists) ─────────────────────
# HOW: Maps categories to integers preserving order
# WHY: Captures "low < medium < high" relationship
# WHEN: Education level, satisfaction rating, severity
size_map = {"small": 0, "medium": 1, "large": 2, "xlarge": 3}
df["size_encoded"] = df["size"].map(size_map)

# ── Label Encoding (binary OR for tree-based models) ────────────
# HOW: Arbitrary integer per category
# WHY: Trees split on thresholds → order doesn't matter for them
# WHEN: Tree models (RF, XGBoost, LightGBM)
# WARNING: For linear models, this implies order that doesn't exist!
le = LabelEncoder()
df["brand_encoded"] = le.fit_transform(df["brand"])

# ── Target Encoding (high cardinality) ──────────────────────────
# HOW: Replace category with mean target value for that category
# WHY: Captures predictive signal in a single column
# WHEN: 10+ categories (zip code, product ID, etc.)
# RISK: Target leakage → always use with CV or smoothing
from sklearn.preprocessing import TargetEncoder  # sklearn ≥ 1.3
te = TargetEncoder(smooth="auto")
df["city_te"] = te.fit_transform(df[["city"]], df[target])
# INTERVIEW: "I use target encoding with smoothing to handle high-cardinality
# categoricals. The smoothing shrinks rare category means toward the global
# mean, preventing overfitting on categories with few samples."

# ── Frequency Encoding (no leakage risk) ────────────────────────
# HOW: Replace category with its frequency in the dataset
# WHY: Simple, no target leakage, frequency often correlates with importance
freq = df["brand"].value_counts(normalize=True)
df["brand_freq"] = df["brand"].map(freq)
```

## 4.4 Scale & Transform Features

### FUNDAMENTALS — Why Scale?

```
Models that NEED scaling (distance or gradient based):
  ✓ Linear Regression, Logistic Regression (gradient descent converges faster)
  ✓ SVM (distance-based kernel)
  ✓ KNN (distance-based)
  ✓ Neural Networks (gradient-based)
  ✓ PCA (maximizes variance)

Models that DON'T need scaling (tree-based, use thresholds):
  ✗ Decision Tree, Random Forest, XGBoost, LightGBM, CatBoost
  
WHICH SCALER?
───────────────────────────────────────────────────────────────────
StandardScaler:    z = (x - mean) / std  →  mean=0, std=1
  When: Normal-ish data, most common default
  Sensitive to outliers (mean and std shift)

MinMaxScaler:      x' = (x - min) / (max - min)  →  [0, 1]
  When: Neural networks, bounded features
  Very sensitive to outliers (min/max shift dramatically)

RobustScaler:      x' = (x - median) / IQR
  When: Data WITH outliers (median and IQR are robust)
  Best choice if you haven't removed outliers

PowerTransformer:  Applies Yeo-Johnson or Box-Cox to make data Gaussian
  When: Heavily skewed features + using models that assume normality
  
QuantileTransformer: Forces data to uniform or normal distribution
  When: You need exactly normal features (aggressive transform)
```

```python
from sklearn.preprocessing import StandardScaler, RobustScaler, PowerTransformer

# ── StandardScaler (default choice) ─────────────────────────────
scaler = StandardScaler()
df[numeric_cols] = scaler.fit_transform(df[numeric_cols])
# INTERVIEW: "I'm using StandardScaler because I plan to use Logistic
# Regression as a baseline. It needs features on similar scales so
# coefficients are interpretable and gradient descent converges."

# ── RobustScaler (if outliers present) ──────────────────────────
scaler = RobustScaler()
df[numeric_cols] = scaler.fit_transform(df[numeric_cols])
# INTERVIEW: "RobustScaler uses median and IQR instead of mean/std,
# so outliers don't distort the scaling."

# ── PowerTransformer (make Gaussian) ────────────────────────────
pt = PowerTransformer(method="yeo-johnson", standardize=True)
df[numeric_cols] = pt.fit_transform(df[numeric_cols])
# Yeo-Johnson: handles zero and negative values
# Box-Cox: only positive values (use clip(lower=1e-6) if needed)

# CRITICAL: fit on TRAINING data only, transform both train and test
# scaler.fit(X_train)
# X_train_scaled = scaler.transform(X_train)
# X_test_scaled = scaler.transform(X_test)  ← NOT fit_transform!
```

## 4.5 Handle Class Imbalance

### FUNDAMENTALS — SMOTE:

```
SMOTE (Synthetic Minority Over-sampling Technique):
  WHAT: Creates SYNTHETIC minority class samples
  HOW:  For each minority sample:
        1. Find its K nearest minority neighbors
        2. Pick one neighbor randomly
        3. Create a new point BETWEEN the original and the neighbor
        4. new_point = original + random(0,1) × (neighbor - original)
  WHY:  Increases minority class without exact duplication
  ASSUMPTION: The space between minority samples is also minority territory
  RISK: Can create noisy samples if classes overlap heavily
  
  CRITICAL: Apply SMOTE only to TRAINING data, NEVER to test data!
  
ALTERNATIVES:
  ADASYN: Like SMOTE but generates MORE samples in harder regions
  Random Oversampling: Simple duplication (risk of overfitting to duplicates)
  Random Undersampling: Remove majority samples (loses information)
  SMOTE-Tomek: SMOTE + remove Tomek links (borderline samples) → cleaner boundary
  Class Weights: No resampling — adjust loss function instead (safest approach)
```

```python
from imblearn.over_sampling import SMOTE
from imblearn.combine import SMOTETomek

# ALWAYS split BEFORE resampling
from sklearn.model_selection import train_test_split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, 
                                                      stratify=y, random_state=42)

# Then resample ONLY training data
smote = SMOTE(random_state=42, k_neighbors=5)
X_train_res, y_train_res = smote.fit_resample(X_train, y_train)
print(f"Before SMOTE: {pd.Series(y_train).value_counts().to_dict()}")
print(f"After SMOTE:  {pd.Series(y_train_res).value_counts().to_dict()}")

# OR simply use class_weight in the model (no resampling needed):
# model = LogisticRegression(class_weight="balanced")
# model = XGBClassifier(scale_pos_weight=ratio_negative/ratio_positive)
# model = LGBMClassifier(is_unbalance=True)
```

---

# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# SECTION 5: FEATURE ENGINEERING
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

## INTUITION: Why engineer features?

> **The single highest-ROI activity in ML.** A mediocre model with great features beats a great model with mediocre features. Feature engineering is where domain knowledge meets data science. This is what separates a junior from a senior data scientist.

## 5.1 Create New Features

```python
# ═══════════════════════════════════════════════════════════════
# A. ARITHMETIC FEATURES (Domain-driven)
# ═══════════════════════════════════════════════════════════════
# INTUITION: Combine features to capture relationships the model
# might not discover on its own (especially linear models)

# Ratios (one of the most powerful feature types)
df["debt_to_income"] = df["debt"] / (df["income"] + 1)         # +1 avoids div-by-zero
df["price_per_sqft"] = df["price"] / (df["sqft"] + 1)
df["utilization_rate"] = df["credit_used"] / (df["credit_limit"] + 1)

# Differences
df["profit_margin"] = df["revenue"] - df["cost"]
df["salary_gap"] = df["salary"] - df.groupby("department")["salary"].transform("median")
# INTERVIEW: "salary_gap captures how much above/below the department 
# median each person earns — a relative measure is often more predictive
# than the absolute value."

# Aggregation across columns
cols_scores = ["math_score", "reading_score", "writing_score"]
df["total_score"] = df[cols_scores].sum(axis=1)
df["avg_score"] = df[cols_scores].mean(axis=1)
df["max_score"] = df[cols_scores].max(axis=1)
df["min_score"] = df[cols_scores].min(axis=1)
df["score_range"] = df["max_score"] - df["min_score"]
df["score_std"] = df[cols_scores].std(axis=1)
# INTERVIEW: "score_std captures how consistent a student is across 
# subjects. High std = specialist, low std = generalist."

# Boolean / Flag features
df["is_high_spender"] = (df["spending"] > df["spending"].quantile(0.9)).astype(int)
df["has_dependents"] = (df["num_children"] > 0).astype(int)
df["is_outlier_age"] = ((df["age"] < 18) | (df["age"] > 80)).astype(int)

# ═══════════════════════════════════════════════════════════════
# B. GROUPBY FEATURES (Behavioral / Aggregate features)
# ═══════════════════════════════════════════════════════════════
# INTUITION: Capture entity-level patterns (per customer, per product, etc.)

# Customer-level aggregates
cust_agg = df.groupby("customer_id").agg(
    total_spend=("amount", "sum"),
    avg_spend=("amount", "mean"),
    num_transactions=("amount", "count"),
    max_single_purchase=("amount", "max"),
    spend_std=("amount", "std"),
    unique_categories=("category", "nunique"),
    days_active=("date", lambda x: (x.max() - x.min()).days),
    recency=("date", lambda x: (pd.Timestamp.now() - x.max()).days),
).reset_index()
df = df.merge(cust_agg, on="customer_id", how="left")

# Relative features (compared to group)
df["spend_vs_avg"] = df["amount"] / df.groupby("customer_id")["amount"].transform("mean")
df["rank_in_group"] = df.groupby("category")["revenue"].rank(pct=True)

# ═══════════════════════════════════════════════════════════════
# C. DATETIME FEATURES
# ═══════════════════════════════════════════════════════════════
df["date"] = pd.to_datetime(df["date"])
df["year"] = df["date"].dt.year
df["month"] = df["date"].dt.month
df["day_of_week"] = df["date"].dt.dayofweek
df["is_weekend"] = df["date"].dt.dayofweek.isin([5, 6]).astype(int)
df["is_month_start"] = df["date"].dt.is_month_start.astype(int)
df["is_month_end"] = df["date"].dt.is_month_end.astype(int)
df["quarter"] = df["date"].dt.quarter
df["hour"] = df["date"].dt.hour

# Cyclical encoding (critical for models to understand circularity)
# WHY: Month 12 (Dec) is close to Month 1 (Jan), but numerically 12 is 
# far from 1. Sin/cos encoding places them close in 2D space.
df["month_sin"] = np.sin(2 * np.pi * df["month"] / 12)
df["month_cos"] = np.cos(2 * np.pi * df["month"] / 12)
df["dow_sin"] = np.sin(2 * np.pi * df["day_of_week"] / 7)
df["dow_cos"] = np.cos(2 * np.pi * df["day_of_week"] / 7)

# ═══════════════════════════════════════════════════════════════
# D. BINNING / DISCRETIZATION
# ═══════════════════════════════════════════════════════════════
# WHEN: Continuous feature has non-linear/step-wise relationship with target
# WHY: Captures thresholds (e.g., "above 60 years → risk jumps sharply")
df["age_group"] = pd.cut(df["age"], bins=[0, 18, 35, 55, 100],
                          labels=["youth", "young_adult", "middle", "senior"])
df["income_quartile"] = pd.qcut(df["income"], q=4, labels=["Q1", "Q2", "Q3", "Q4"])

# ═══════════════════════════════════════════════════════════════
# E. POLYNOMIAL / INTERACTION FEATURES
# ═══════════════════════════════════════════════════════════════
# WHEN: You suspect the effect of one feature depends on another
from sklearn.preprocessing import PolynomialFeatures
poly = PolynomialFeatures(degree=2, interaction_only=True, include_bias=False)
# interaction_only=True → only x1*x2, not x1² (reduces explosion)
X_interactions = poly.fit_transform(df[["feature_a", "feature_b"]])
```

## 5.2 Feature Selection

### INTUITION: Not all features help. Irrelevant features add noise, slow training, and can hurt performance (curse of dimensionality). Feature selection is about finding the signal.

### THREE FAMILIES:

```
FILTER METHODS:
  What: Score each feature independently using a statistical test
  Pro:  Very fast, model-agnostic
  Con:  Ignores feature interactions
  When: First pass to remove obvious noise

WRAPPER METHODS (RFE, Forward/Backward Selection):
  What: Use model performance to select features
  Pro:  Considers feature combinations
  Con:  Slow (trains many models)
  When: Medium dataset, want optimal subset

EMBEDDED METHODS (Lasso, Tree importance, SHAP):
  What: Feature selection is part of model training
  Pro:  Efficient, considers interactions
  Con:  Model-specific
  When: Final selection alongside model training
```

```python
from sklearn.feature_selection import (
    VarianceThreshold, SelectKBest, f_classif, mutual_info_classif, RFECV
)
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LassoCV

# ═══════════════════════════════════════════════════════════════
# FILTER: Variance Threshold (remove near-constant features)
# ═══════════════════════════════════════════════════════════════
vt = VarianceThreshold(threshold=0.01)
vt.fit(X_train)
low_var = [c for c, s in zip(X_train.columns, vt.get_support()) if not s]
print(f"Low-variance features to drop: {low_var}")
# INTERVIEW: "A feature with near-zero variance is essentially constant 
# — it provides no information for the model to learn from."

# ═══════════════════════════════════════════════════════════════
# FILTER: Univariate statistical tests
# ═══════════════════════════════════════════════════════════════
# f_classif: F-statistic (assumes linearity + normality)
# mutual_info_classif: Mutual information (captures non-linear relationships)
# chi2: Chi-square (for non-negative features only)

selector = SelectKBest(score_func=mutual_info_classif, k=20)
selector.fit(X_train, y_train)
scores = pd.DataFrame({
    "feature": X_train.columns,
    "MI_score": selector.scores_
}).sort_values("MI_score", ascending=False)
print(scores.head(20))
# INTERVIEW: "Mutual information measures general dependency — not just 
# linear — between each feature and the target. A score of 0 means 
# completely independent; higher means more predictive."

# ═══════════════════════════════════════════════════════════════
# WRAPPER: Recursive Feature Elimination with CV
# ═══════════════════════════════════════════════════════════════
rfecv = RFECV(
    estimator=RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1),
    step=1, cv=5, scoring="roc_auc", n_jobs=-1, min_features_to_select=5
)
rfecv.fit(X_train, y_train)
print(f"Optimal features: {rfecv.n_features_}")
print(f"Selected: {X_train.columns[rfecv.support_].tolist()}")

# Plot
plt.figure(figsize=(10, 5))
plt.plot(range(1, len(rfecv.cv_results_["mean_test_score"])+1),
         rfecv.cv_results_["mean_test_score"])
plt.xlabel("Number of Features")
plt.ylabel("Cross-Validation AUC")
plt.title("RFECV — Optimal Feature Count")
plt.show()

# ═══════════════════════════════════════════════════════════════
# EMBEDDED: Tree-based Feature Importance
# ═══════════════════════════════════════════════════════════════
rf = RandomForestClassifier(n_estimators=200, random_state=42, n_jobs=-1)
rf.fit(X_train, y_train)

importance = pd.DataFrame({
    "feature": X_train.columns,
    "importance": rf.feature_importances_
}).sort_values("importance", ascending=False)
print(importance.head(20))

# Plot top 20
fig, ax = plt.subplots(figsize=(10, 8))
importance.head(20).plot.barh(x="feature", y="importance", ax=ax)
ax.invert_yaxis()
ax.set_title("Feature Importance (Random Forest)")
plt.tight_layout()
plt.show()

# ═══════════════════════════════════════════════════════════════
# EMBEDDED: SHAP (most reliable and interpretable)
# ═══════════════════════════════════════════════════════════════
import shap
explainer = shap.TreeExplainer(rf)
shap_values = explainer.shap_values(X_test)

# Global importance
shap.summary_plot(shap_values[1], X_test)  # class 1 for binary
# INTERPRETATION:
# Each dot = one sample
# X-axis = SHAP value (impact on prediction)
# Color = feature value (red=high, blue=low)
# "High values of feature X push prediction TOWARD class 1" 
#    → red dots on the right

# Bar plot (simpler)
shap.summary_plot(shap_values[1], X_test, plot_type="bar")

# ═══════════════════════════════════════════════════════════════
# EMBEDDED: Permutation Importance (gold standard, model-agnostic)
# ═══════════════════════════════════════════════════════════════
from sklearn.inspection import permutation_importance
perm = permutation_importance(rf, X_test, y_test, n_repeats=10, 
                               random_state=42, n_jobs=-1, scoring="roc_auc")
perm_df = pd.DataFrame({
    "feature": X_test.columns,
    "importance": perm.importances_mean,
    "std": perm.importances_std
}).sort_values("importance", ascending=False)
print(perm_df.head(20))
# HOW: Shuffle one feature at a time → measure performance drop
# WHY: If shuffling a feature drops AUC significantly, it was important
# ADVANTAGE: Works with ANY model, measures actual impact on performance
```

---

# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# SECTION 6: MODELLING, SELECTION, BUILD & TEST
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

## INTUITION: Why try multiple models?

> No single model is best for all problems (No Free Lunch Theorem). Start with simple interpretable baselines, then add complexity. If XGBoost beats Logistic Regression by only 0.5%, the simpler model wins — it's faster, more interpretable, and less likely to overfit.

## 6.1 Data Splitting

### FUNDAMENTALS:

```
TRAIN SET (70-80%): Model learns patterns from this data
TEST SET (20-30%):  Held-out data to estimate real-world performance
                    NEVER used during training or tuning

CROSS-VALIDATION (on training set):
  WHY: A single train/val split is unstable — different splits give 
       different results. CV averages over K splits for robust estimate.
  
  K-Fold CV:
  ┌──────┬──────┬──────┬──────┬──────┐
  │ Val  │Train │Train │Train │Train │  Fold 1 → Score 1
  ├──────┼──────┼──────┼──────┼──────┤
  │Train │ Val  │Train │Train │Train │  Fold 2 → Score 2
  ├──────┼──────┼──────┼──────┼──────┤
  │Train │Train │ Val  │Train │Train │  Fold 3 → Score 3
  ├──────┼──────┼──────┼──────┼──────┤
  │Train │Train │Train │ Val  │Train │  Fold 4 → Score 4
  ├──────┼──────┼──────┼──────┼──────┤
  │Train │Train │Train │Train │ Val  │  Fold 5 → Score 5
  └──────┴──────┴──────┴──────┴──────┘
  Final Score = Mean(Score 1..5) ± Std(Score 1..5)
  
  STRATIFIED K-Fold: Preserves class ratio in each fold (ALWAYS use for classification)
  TIME SERIES SPLIT: Training always before validation (NEVER shuffle time data!)
  GROUP K-Fold: Ensures same group (e.g., patient) not in both train and val
```

```python
from sklearn.model_selection import (
    train_test_split, StratifiedKFold, cross_val_score, TimeSeriesSplit
)

# ── Basic stratified split ──────────────────────────────────────
X = df.drop(columns=[target])
y = df[target]
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42,
    stratify=y  # CRITICAL for classification — preserves class ratio
)

# ── Cross-validation setup ──────────────────────────────────────
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
```

## 6.2 Model Zoo — With Fundamentals

### CLASSIFICATION MODELS:

```
MODEL               HOW IT WORKS (1-liner)                      WHEN TO USE
─────────────────────────────────────────────────────────────────────────────
Logistic Regression Sigmoid function on linear combination      Baseline, interpretable,
                    of features → probability                   fast, small data
                    ASSUMPTIONS: features ~ independent,
                    linear decision boundary

Decision Tree       Recursively splits data on feature           Interpretable,
                    thresholds to maximize purity (Gini/entropy) handles non-linearity
                    GOTCHA: Overfits easily without pruning

Random Forest       Ensemble of many decision trees,             General purpose,
                    each on random subset of data+features,      robust, hard to overfit
                    final prediction = majority vote              
                    WHY IT WORKS: Decorrelates trees (bagging)

XGBoost             Gradient Boosting: build trees sequentially, State-of-art for
                    each tree corrects errors of previous ones.   tabular data.
                    Uses L1/L2 regularization + column sampling.  Many competitions won.
                    
LightGBM            Like XGBoost but uses leaf-wise growth       Fastest boosting,
                    (vs level-wise). Handles categoricals         large datasets
                    natively. Uses histogram binning for speed.   (1M+ rows)

CatBoost            Handles categoricals without encoding.       Best when you have
                    Uses ordered boosting to avoid target          many categoricals
                    leakage. Slow but accurate.                   

SVM                 Finds hyperplane maximizing margin            Small data (<10K),
                    between classes. Kernel trick for non-linear.  high-dimensional
                    ASSUMPTION: Clear margin of separation

KNN                 Classify by majority vote of K nearest        Baseline, no training,
                    neighbors in feature space.                    non-parametric
                    ASSUMPTION: Similar inputs → similar outputs   
                    GOTCHA: Slow at prediction, curse of dimensionality
```

```python
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier
from sklearn.naive_bayes import GaussianNB
from xgboost import XGBClassifier
from lightgbm import LGBMClassifier
from catboost import CatBoostClassifier
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, average_precision_score, classification_report,
    confusion_matrix, matthews_corrcoef, log_loss
)

models = {
    "Logistic Regression": LogisticRegression(max_iter=1000, class_weight="balanced", random_state=42),
    "Random Forest": RandomForestClassifier(n_estimators=200, max_depth=15, class_weight="balanced", random_state=42, n_jobs=-1),
    "XGBoost": XGBClassifier(n_estimators=200, max_depth=6, learning_rate=0.1, random_state=42, n_jobs=-1, eval_metric="logloss"),
    "LightGBM": LGBMClassifier(n_estimators=200, learning_rate=0.1, is_unbalance=True, random_state=42, n_jobs=-1, verbose=-1),
    "CatBoost": CatBoostClassifier(iterations=200, depth=6, learning_rate=0.1, auto_class_weights="Balanced", random_state=42, verbose=0),
    "SVM (RBF)": SVC(kernel="rbf", probability=True, class_weight="balanced", random_state=42),
    "KNN": KNeighborsClassifier(n_neighbors=5, n_jobs=-1),
}

# ── Train + Evaluate All ────────────────────────────────────────
results = []
for name, model in models.items():
    # Cross-validation score
    cv_scores = cross_val_score(model, X_train, y_train, cv=cv, scoring="roc_auc", n_jobs=-1)
    
    # Fit on full training set + evaluate on test
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)
    y_prob = model.predict_proba(X_test)[:, 1] if hasattr(model, "predict_proba") else None
    
    row = {
        "Model": name,
        "CV_AUC_mean": cv_scores.mean(),
        "CV_AUC_std": cv_scores.std(),
        "Test_Accuracy": accuracy_score(y_test, y_pred),
        "Test_Precision": precision_score(y_test, y_pred, average="weighted", zero_division=0),
        "Test_Recall": recall_score(y_test, y_pred, average="weighted"),
        "Test_F1": f1_score(y_test, y_pred, average="weighted"),
        "Test_AUC": roc_auc_score(y_test, y_prob) if y_prob is not None else None,
        "Test_PR_AUC": average_precision_score(y_test, y_prob) if y_prob is not None else None,
        "MCC": matthews_corrcoef(y_test, y_pred),
    }
    results.append(row)
    print(f"\n{'='*60}")
    print(f"{name} | CV AUC: {cv_scores.mean():.4f} ± {cv_scores.std():.4f}")
    print(f"{'='*60}")
    print(classification_report(y_test, y_pred))

results_df = pd.DataFrame(results).sort_values("CV_AUC_mean", ascending=False)
print("\n" + "="*80)
print("MODEL COMPARISON (sorted by CV AUC)")
print("="*80)
print(results_df.to_string(index=False, float_format="%.4f"))
```

## 6.3 Evaluation Metrics — Deep Understanding

### CLASSIFICATION METRICS FUNDAMENTALS:

```
CONFUSION MATRIX:
                    Predicted Positive    Predicted Negative
Actual Positive         TP                    FN         ← Type II Error (missed)
Actual Negative         FP                    TN         ← 
                        ↑ Type I Error 
                        (false alarm)

METRIC          FORMULA                 WHAT IT ANSWERS                      WHEN TO PRIORITIZE
──────────────────────────────────────────────────────────────────────────────────────────────────
Accuracy        (TP+TN)/(Total)         "Of all predictions, how many       Balanced datasets only
                                         were correct?"                      MISLEADING for imbalanced!

Precision       TP/(TP+FP)              "When I predict positive, how       Spam filters (don't want
                                         often am I right?"                  legitimate email in spam)

Recall          TP/(TP+FN)              "Of all actual positives, how       Fraud, disease detection
(Sensitivity)                            many did I catch?"                  (can't afford to miss cases)

F1-Score        2×(P×R)/(P+R)          "Harmonic mean of precision         Default when imbalanced,
                                         and recall"                         balances both concerns

ROC-AUC         Area under TPR vs FPR   "How well does the model rank      General discrimination
                curve                    positives above negatives?"         ability, threshold-free

PR-AUC          Area under Precision    "Performance across thresholds"     Imbalanced datasets
                vs Recall curve          Focuses on the positive class       (more informative than ROC-AUC)

MCC             Correlation between      "Overall quality considering all    Best single metric for
                predicted and actual      4 cells of confusion matrix"       imbalanced binary classification
                Range: [-1, +1]          +1 = perfect, 0 = random

INTERVIEW KEY INSIGHT:
  "On a 95/5 imbalanced dataset, a model predicting ALL negative gets 95% accuracy.
   That's why I use F1 and PR-AUC instead — they focus on how well we detect the 
   minority class, which is what actually matters for the business."
```

### REGRESSION METRICS:

```
METRIC    FORMULA                           INTERPRETATION
────────────────────────────────────────────────────────────────────────────
MAE       mean(|y_true - y_pred|)           Average absolute error in original units
                                             "On average, we're off by $X"
                                             Robust to outliers

MSE       mean((y_true - y_pred)²)          Penalizes large errors quadratically
                                             Units are squared (not intuitive)

RMSE      √MSE                              Same units as target, penalizes large errors
                                             "We're off by $X on average, with big 
                                              misses penalized more"

R²        1 - SS_res/SS_total               Proportion of variance explained
                                             R²=0.85 → "Model explains 85% of variance"
                                             R²=0 → no better than predicting the mean
                                             R²<0 → WORSE than predicting the mean

MAPE      mean(|error/actual|) × 100        Percentage error
                                             "On average, off by X%"
                                             GOTCHA: undefined when actual=0
```

## 6.4 Evaluation Visualizations — With Interpretation

```python
from sklearn.metrics import (
    RocCurveDisplay, PrecisionRecallDisplay, 
    ConfusionMatrixDisplay, roc_curve, precision_recall_curve
)

best_model = models["XGBoost"]  # or whichever is best

# ═══════════════════════════════════════════════════════════════
# CONFUSION MATRIX
# ═══════════════════════════════════════════════════════════════
fig, axes = plt.subplots(1, 2, figsize=(14, 5))
ConfusionMatrixDisplay.from_estimator(best_model, X_test, y_test, ax=axes[0], cmap="Blues")
axes[0].set_title("Confusion Matrix (Counts)")
ConfusionMatrixDisplay.from_estimator(best_model, X_test, y_test, ax=axes[1], 
                                       cmap="Blues", normalize="true")
axes[1].set_title("Confusion Matrix (Normalized)")
plt.tight_layout()
plt.show()
```

### HOW TO READ Confusion Matrix:

```
NORMALIZED CONFUSION MATRIX:
               Predicted 0    Predicted 1
Actual 0         0.92           0.08       ← 8% False Positive Rate
Actual 1         0.25           0.75       ← 75% Recall (caught 75% of positives)

INTERVIEW: "The model correctly identifies 92% of negatives (specificity)
but only catches 75% of positives (recall). If the business needs higher 
recall (e.g., fraud detection), I can lower the classification threshold 
from 0.5 to 0.3 — trading some precision for more recall."
```

```python
# ═══════════════════════════════════════════════════════════════
# ROC CURVE
# ═══════════════════════════════════════════════════════════════
fig, ax = plt.subplots(figsize=(8, 7))
for name, model in models.items():
    if hasattr(model, "predict_proba"):
        RocCurveDisplay.from_estimator(model, X_test, y_test, ax=ax, name=name, alpha=0.7)
ax.plot([0, 1], [0, 1], "k--", label="Random (AUC=0.5)")
ax.set_title("ROC Curves")
ax.legend(loc="lower right")
plt.show()
```

### HOW TO READ ROC Curve:

```
ROC CURVE:
  X-axis: False Positive Rate (FPR) = FP / (FP + TN)
  Y-axis: True Positive Rate (TPR) = TP / (TP + FN) = Recall
  
  ┌────────────────────────────────┐
  │ Perfect (AUC=1.0) ┐           │
  │ ┌─────────────────┤           │
  │ │                 │           │
  │ │   Good model    │           │
  │ │  (AUC=0.85)    │           │
  │ │               /  │          │
  │ │             /    │          │
  │ │           / Random (0.5)    │
  │ │         / /      │          │
  │ │       / /        │          │
  │ └─────/───────────┘           │
  └────────────────────────────────┘
  
  CLOSER to top-left corner = BETTER
  AUC = 0.5 → random guessing (diagonal line)
  AUC = 0.7 → acceptable
  AUC = 0.8 → good
  AUC = 0.9+ → excellent
  
  INTERVIEW: "The ROC curve shows performance across ALL thresholds. 
  AUC tells me how well the model separates classes regardless of 
  threshold choice. But for imbalanced data, PR curve is more informative."
```

```python
# ═══════════════════════════════════════════════════════════════
# PRECISION-RECALL CURVE
# ═══════════════════════════════════════════════════════════════
fig, ax = plt.subplots(figsize=(8, 7))
for name, model in models.items():
    if hasattr(model, "predict_proba"):
        PrecisionRecallDisplay.from_estimator(model, X_test, y_test, ax=ax, name=name)
ax.set_title("Precision-Recall Curves")
ax.legend()
plt.show()
```

### HOW TO READ PR Curve:

```
PR CURVE:
  X-axis: Recall (how many positives did we find?)
  Y-axis: Precision (of those we flagged, how many were truly positive?)
  
  HIGHER curve = BETTER (closer to top-right)
  
  The TRADEOFF:
  ├── Move threshold DOWN (0.5 → 0.3): More things flagged as positive
  │   → Recall goes UP (catch more positives)
  │   → Precision goes DOWN (more false alarms)
  │
  └── Move threshold UP (0.5 → 0.7): Fewer things flagged
      → Precision goes UP (more confident predictions)
      → Recall goes DOWN (miss more positives)
  
  INTERVIEW: "I prefer PR-AUC over ROC-AUC for this imbalanced problem 
  because ROC-AUC can look good even when the model generates many false 
  positives (since TN is large, FPR stays small). PR-AUC focuses purely 
  on positive class performance."
```

```python
# ═══════════════════════════════════════════════════════════════
# LEARNING CURVE (Bias-Variance Diagnostic)
# ═══════════════════════════════════════════════════════════════
from sklearn.model_selection import learning_curve

train_sizes, train_scores, val_scores = learning_curve(
    best_model, X_train, y_train, cv=5, scoring="f1",
    train_sizes=np.linspace(0.1, 1.0, 10), n_jobs=-1
)
fig, ax = plt.subplots(figsize=(10, 6))
ax.fill_between(train_sizes, train_scores.mean(1)-train_scores.std(1),
                train_scores.mean(1)+train_scores.std(1), alpha=0.1, color="blue")
ax.fill_between(train_sizes, val_scores.mean(1)-val_scores.std(1),
                val_scores.mean(1)+val_scores.std(1), alpha=0.1, color="orange")
ax.plot(train_sizes, train_scores.mean(1), "o-", color="blue", label="Training")
ax.plot(train_sizes, val_scores.mean(1), "o-", color="orange", label="Validation")
ax.set_xlabel("Training Set Size")
ax.set_ylabel("F1 Score")
ax.set_title("Learning Curve")
ax.legend()
plt.show()
```

### HOW TO READ Learning Curve:

```
LEARNING CURVE PATTERNS:
───────────────────────────────────────────────────────────────────

PATTERN 1: HIGH BIAS (Underfitting)
  Train: LOW and FLAT       ┌──────────────────────
  Val:   LOW and FLAT       │  Train ────────── 0.65
                            │  Val   ────────── 0.62
  Both curves converge LOW  │
  → Model too simple        │
  FIX: More features, more complex model, polynomial features

PATTERN 2: HIGH VARIANCE (Overfitting)
  Train: HIGH               │  Train ────────── 0.98
  Val:   LOW                │
  BIG GAP between curves    │  Val   ────────── 0.72
  → Model memorizes training│
  FIX: More data, regularization, feature selection, simpler model

PATTERN 3: GOOD FIT
  Train: HIGH               │  Train ────────── 0.90
  Val:   Close to train     │  Val   ────────── 0.87
  Small gap, both HIGH      │
  → Model generalizes well  │
  
INTERVIEW: "The learning curve shows a gap of 15% between train and 
validation scores — indicating overfitting. I'll try: (1) adding L2 
regularization, (2) reducing max_depth, (3) using fewer features."
```

## 6.5 Hyperparameter Tuning

### INTUITION: Default hyperparameters are rarely optimal. Tuning finds the best configuration for YOUR specific data.

```python
from sklearn.model_selection import RandomizedSearchCV
import optuna

# ═══════════════════════════════════════════════════════════════
# RANDOMIZED SEARCH (good starting point)
# ═══════════════════════════════════════════════════════════════
from scipy.stats import randint, uniform
param_dist = {
    "n_estimators": randint(100, 1000),
    "max_depth": randint(3, 15),
    "learning_rate": uniform(0.01, 0.29),
    "subsample": uniform(0.5, 0.5),
    "colsample_bytree": uniform(0.3, 0.7),
    "min_child_weight": randint(1, 10),
}
search = RandomizedSearchCV(
    XGBClassifier(random_state=42, eval_metric="logloss", n_jobs=-1),
    param_dist, n_iter=50, cv=cv, scoring="roc_auc",
    random_state=42, n_jobs=-1, verbose=1
)
search.fit(X_train, y_train)
print(f"Best AUC: {search.best_score_:.4f}")
print(f"Best params: {search.best_params_}")

# ═══════════════════════════════════════════════════════════════
# OPTUNA (Bayesian Optimization — best approach)
# ═══════════════════════════════════════════════════════════════
# WHY: Uses previous results to guide search → finds optimum faster
# HOW: TPE (Tree-structured Parzen Estimator) models the probability
#      of a parameter being good vs bad

def objective(trial):
    params = {
        "n_estimators": trial.suggest_int("n_estimators", 100, 800),
        "max_depth": trial.suggest_int("max_depth", 3, 12),
        "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.3, log=True),
        "subsample": trial.suggest_float("subsample", 0.5, 1.0),
        "colsample_bytree": trial.suggest_float("colsample_bytree", 0.3, 1.0),
        "min_child_weight": trial.suggest_int("min_child_weight", 1, 10),
        "reg_alpha": trial.suggest_float("reg_alpha", 1e-8, 10, log=True),
        "reg_lambda": trial.suggest_float("reg_lambda", 1e-8, 10, log=True),
    }
    model = XGBClassifier(**params, random_state=42, n_jobs=-1, eval_metric="logloss")
    scores = cross_val_score(model, X_train, y_train, cv=cv, scoring="roc_auc", n_jobs=-1)
    return scores.mean()

study = optuna.create_study(direction="maximize")
study.optimize(objective, n_trials=100, show_progress_bar=True)
print(f"Best AUC: {study.best_value:.4f}")
print(f"Best params: {study.best_params}")
```

## 6.6 Model Interpretability

```python
import shap

# ── SHAP: Global Explanation ────────────────────────────────────
final_model = XGBClassifier(**study.best_params, random_state=42, n_jobs=-1, eval_metric="logloss")
final_model.fit(X_train, y_train)

explainer = shap.TreeExplainer(final_model)
shap_values = explainer.shap_values(X_test)

# Summary plot (beeswarm)
shap.summary_plot(shap_values, X_test)

# ── SHAP: Single Prediction Explanation ─────────────────────────
idx = 0  # explain first test sample
shap.waterfall_plot(shap.Explanation(
    values=shap_values[idx],
    base_values=explainer.expected_value,
    data=X_test.iloc[idx],
    feature_names=X_test.columns.tolist()
))

# ── Partial Dependence Plots ────────────────────────────────────
from sklearn.inspection import PartialDependenceDisplay
fig, ax = plt.subplots(figsize=(12, 5))
PartialDependenceDisplay.from_estimator(final_model, X_train, 
    features=["top_feature_1", "top_feature_2"], ax=ax, n_jobs=-1)
plt.tight_layout()
plt.show()
```

### INTERPRETATION:

```
SHAP SUMMARY PLOT (Beeswarm):
  Each dot = one sample
  X-axis = SHAP value (+ pushes toward positive class, - pushes toward negative)
  Color = feature value (Red = high, Blue = low)
  
  "Red dots on the RIGHT for income" → HIGH income pushes prediction toward class 1
  "Blue dots on the RIGHT for age"   → LOW age pushes prediction toward class 1

SHAP WATERFALL (Single prediction):
  Shows how each feature contributes to THIS specific prediction
  Starting from base value (average prediction) → adding/subtracting 
  each feature's contribution → final prediction
  
  INTERVIEW: "For this specific customer, the model predicts 87% churn 
  probability. SHAP shows the top drivers: their high balance (pushes 
  +15%), low activity (pushes +12%), and long tenure (pushes -8%)."

PARTIAL DEPENDENCE PLOT:
  X-axis: Feature value
  Y-axis: Average predicted probability (or target value)
  Shows the MARGINAL effect of one feature on prediction
  
  "As income increases from 20K to 60K, churn probability drops sharply.
   Beyond 60K, the effect plateaus — there's a diminishing return."
```

---

# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# SECTION 7: DEPLOY THE MODEL
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

## INTUITION: A model in a notebook is worth nothing. Deployment is the bridge between experiment and impact.

## 7.1 Production-Ready Pipeline

```python
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.impute import SimpleImputer
import joblib

# ── Define column groups ────────────────────────────────────────
numeric_features = ["age", "income", "tenure"]
categorical_features = ["city", "gender"]

# ── Build full pipeline ─────────────────────────────────────────
# WHY: Encapsulates ALL preprocessing + model in one object
# → No preprocessing code needed at prediction time
# → Prevents train/test inconsistency
numeric_pipe = Pipeline([
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler())
])
categorical_pipe = Pipeline([
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("encoder", OneHotEncoder(drop="first", handle_unknown="ignore"))
])
preprocessor = ColumnTransformer([
    ("num", numeric_pipe, numeric_features),
    ("cat", categorical_pipe, categorical_features),
])
full_pipeline = Pipeline([
    ("preprocessor", preprocessor),
    ("model", XGBClassifier(**study.best_params, random_state=42))
])

full_pipeline.fit(X_train, y_train)
joblib.dump(full_pipeline, "production_pipeline.joblib")
# NOW: joblib.load → pipeline.predict(raw_data) → prediction
# No manual preprocessing needed!
```

## 7.2 FastAPI Deployment

```python
# app.py
from fastapi import FastAPI
from pydantic import BaseModel
import joblib, numpy as np

app = FastAPI(title="ML Prediction API")
pipeline = joblib.load("production_pipeline.joblib")

class Request(BaseModel):
    features: dict  # {"age": 35, "income": 50000, ...}

@app.post("/predict")
def predict(req: Request):
    import pandas as pd
    X = pd.DataFrame([req.features])
    pred = int(pipeline.predict(X)[0])
    prob = pipeline.predict_proba(X)[0].tolist()
    return {"prediction": pred, "probabilities": {str(i): round(p, 4) for i, p in enumerate(prob)}}

@app.get("/health")
def health():
    return {"status": "ok"}

# Run: uvicorn app:app --host 0.0.0.0 --port 8000
```

## 7.3 Monitoring & Retraining

```
WHAT TO MONITOR:
  1. Data Drift: Are input distributions changing? (Evidently AI, PSI)
  2. Prediction Drift: Are predictions shifting? (mean prediction trending)
  3. Performance: Is accuracy dropping? (requires ground truth labels)
  4. Latency: Is prediction time increasing?
  
WHEN TO RETRAIN:
  - Scheduled: Monthly/quarterly
  - Drift-triggered: When drift exceeds threshold
  - Performance-triggered: When metric drops below threshold
```

---

# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# QUICK REFERENCE CARDS (tear-off cheatsheets)
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

## CARD 1: STEP-BY-STEP NARRATION (What to Say)

```
1. "Let me first understand the problem — this is a [classification/regression] task
    targeting [column]. The key metric should be [metric] because [reason]."

2. "The dataset has [N rows, M features]. Let me check data types, missing values, 
    and basic statistics."

3. "The target distribution shows [balanced/imbalanced with ratio X]. 
    [Feature Y] has the strongest correlation/effect size with the target."

4. "For preprocessing, I'll handle the [X%] missing values in [column] using 
    [strategy] because [reason]. I'll encode categoricals using [method] and 
    scale numerics using [scaler] since I'm planning to use [model type]."

5. "I've engineered [N] new features including [ratios/aggregates/datetime features].
    SHAP/RFE identified [top features] as most important."

6. "I trained [N] models. [Model X] performed best with CV AUC of [score].
    After Optuna tuning, the final AUC improved to [score]."

7. "For production, I've wrapped everything in a sklearn Pipeline and would 
    deploy via FastAPI with drift monitoring."
```

## CARD 2: RED FLAGS TO WATCH FOR

```
🚩 Test score MUCH higher than CV score → Data leakage
🚩 Train accuracy 99%, Test accuracy 70% → Overfitting
🚩 All features have low importance → Wrong features or wrong target encoding
🚩 One feature dominates importance → Possible leakage (feature derived from target)
🚩 AUC = 0.50 → Model is random guessing (check target encoding, data quality)
🚩 High accuracy on imbalanced data → Misleading (model just predicts majority class)
🚩 Negative R² → Model is worse than predicting the mean (something is fundamentally wrong)
🚩 VIF > 10 for many features → Severe multicollinearity (use Ridge or PCA)
```

## CARD 3: MODEL SELECTION QUICKFIRE

```
"I always have enough time for..."  → Start with LogReg/RF as baselines
"I need the best accuracy..."       → XGBoost/LightGBM + Optuna tuning
"I need interpretability..."        → Logistic Regression + SHAP
"I have very few samples (<500)..." → LogReg, SVM, or small RF
"I have text data..."              → TF-IDF + LogReg baseline, then transformers
"I have many categoricals..."      → CatBoost (handles natively)
"I need fastest training..."       → LightGBM
"I need a deadline ensemble..."    → VotingClassifier(XGB, LGBM, RF)
```
