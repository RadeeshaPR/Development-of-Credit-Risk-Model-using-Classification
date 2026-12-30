# Development of Credit Risk Model using Classification

![Python](https://img.shields.io/badge/Python-3.12%2B-blue)
![Jupyter Notebook](https://img.shields.io/badge/Jupyter-Notebook-orange)
![scikit-learn](https://img.shields.io/badge/scikit--learn-1.9.0-F7931E)
![XGBoost](https://img.shields.io/badge/XGBoost-3.4.1-189AB4)
![Streamlit](https://img.shields.io/badge/Streamlit-1.68.0-FF4B4B)

An end-to-end **Credit Risk Classification & Credit Scoring** project developed for **Lauki Finance** (Phase 1, based on the Codebasics ML Course project). The project predicts the probability of loan default from customer demographic, loan, and credit bureau data, converts predicted default probabilities into a **300–900 credit score** with risk rating tiers, and serves interactive predictions through a **Streamlit** web application.

---

## Table of Contents

- [Project Overview](#project-overview)
- [Key Features](#key-features)
- [Dataset Description](#dataset-description)
- [Technologies & Libraries](#technologies--libraries)
- [Project Structure](#project-structure)
- [Machine Learning Workflow](#machine-learning-workflow)
- [Models Used](#models-used)
- [Model Evaluation](#model-evaluation)
- [Installation & Setup](#installation--setup)
- [How to Run](#how-to-run)
- [Results & Insights](#results--insights)
- [Known Limitations & Technical Notes](#known-limitations--technical-notes)
- [Future Improvements](#future-improvements)
- [Author](#author)

---

## Project Overview

Financial lenders need reliable, interpretable models to assess whether a loan applicant is likely to default before approving credit. This project frames credit risk assessment as a **binary classification problem** (`default = 0` for non-default, `default = 1` for default) using historical customer, loan, and bureau records.

### Objectives & Success Criteria

The primary objective is to build a model that a risk unit can use to measure and interpret borrower credit risk, evaluated against standard credit-scoring benchmarks:

| Success Criterion | Target | Achieved (Final Logistic Regression) |
| --- | --- | --- |
| **ROC-AUC** | > 85% | **98.36%** (`0.9836`) |
| **Gini Coefficient** | > 85% | **96.73%** (`0.9673`) |
| **Maximum KS Statistic** | > 40% | **86.09%** |
| **Max KS in Top 3 Deciles** | Yes | **Yes** (Decile 8 — 2nd highest risk decile) |
| **Model Interpretability** | Interpretable | **Yes** (Logistic Regression coefficients) |

---

## Key Features

- **Multi-table data integration**: Joins customer demographics, loan application records, and credit bureau history on `cust_id` (50,000 borrowers, 33 merged columns).
- **Data cleaning & outlier handling**: Imputes missing `residence_type` values using the training-set mode (`'Owned'`), fixes the `'Personaal'` typo in `loan_purpose`, and filters anomalous `processing_fee / loan_amount` records.
- **Domain-driven feature engineering**: Creates `loan_to_income`, `delinquent_ratio`, and `avg_dpd_per_deliquency`.
- **Statistical feature selection**: Combines **Variance Inflation Factor (VIF)** for multicollinearity removal with **Weight of Evidence / Information Value (WoE/IV)** for predictive-power screening.
- **Class imbalance handling**: Benchmarks no resampling, `RandomUnderSampler`, and `SMOTETomek` on an imbalanced portfolio (`8.59%` default rate).
- **Hyperparameter tuning**: Compares `RandomizedSearchCV` and **Optuna** Bayesian optimization across 50 trials per model.
- **Credit-risk evaluation suite**: Reports classification metrics, ROC curve & AUC, Gini coefficient, decile rank ordering, and Kolmogorov–Smirnov (KS) statistics.
- **Interactive scoring app**: Streamlit UI (`app/main.py`) backed by `app/prediction_helper.py` and the serialized `app/artifacts/model_data.joblib` bundle that returns **default probability**, **credit score (300–900)**, and **rating tier** (`Poor`, `Average`, `Good`, `Excellent`).

---

## Dataset Description

The project uses three CSV datasets located in `dataset/`, merged via inner join on `cust_id` (`50,000` unique customers and `50,000` unique loans, zero duplicate IDs).

| File | Records | Columns | Description |
| --- | ---: | ---: | --- |
| `dataset/customers.csv` | 50,000 | 12 | Customer demographics, income, residence, and location |
| `dataset/loans.csv` | 50,000 | 15 | Loan attributes, amounts, fees, dates, and `default` target |
| `dataset/bureau_data.csv` | 50,000 | 8 | Credit bureau accounts, delinquency history, DPD, and utilization |

- **Loan disbursal date range**: `2019-07-24` to `2024-07-22`.
- **Target variable**: `default` (boolean in CSV, cast to integer `0` / `1` in the notebook).
  - Non-default (`0`): `45,703` (`91.41%`)
  - Default (`1`): `4,297` (`8.59%`)
- **Missing values**: Only `residence_type` has nulls (`62` rows total: `47` in train, `15` in test).
- **Geographic coverage**: 10 cities across 9 Indian states (`Ahmedabad`, `Bangalore`, `Chennai`, `Delhi`, `Hyderabad`, `Jaipur`, `Kolkata`, `Lucknow`, `Mumbai`, `Pune`).

### Important Variables

#### Customer Features (`customers.csv`)
| Column | Description |
| --- | --- |
| `cust_id` | Unique customer identifier (join key, dropped before modeling) |
| `age` | Age of the customer (`18`–`70`) |
| `gender`, `marital_status`, `employment_status` | Demographic categorical variables |
| `income` | Annual income (`0`–`11,999,000`; combined into `loan_to_income`) |
| `number_of_dependants` | Number of dependants |
| `residence_type` | `Owned`, `Mortgage`, or `Rented` (62 missing values) |
| `years_at_current_address` | Tenure at current address |
| `city`, `state`, `zipcode` | Customer location fields |

#### Loan Features (`loans.csv`)
| Column | Description |
| --- | --- |
| `loan_id` | Unique loan identifier (dropped before modeling) |
| `loan_purpose` | `Personal`, `Home`, `Auto`, `Education` (plus 22 `'Personaal'` typos) |
| `loan_type` | `Secured` or `Unsecured` |
| `sanction_amount`, `loan_amount` | Sanctioned and requested/approved loan amounts |
| `processing_fee`, `gst`, `net_disbursement` | Loan fee, tax, and net disbursed amount |
| `loan_tenure_months` | Repayment tenure in months |
| `principal_outstanding`, `bank_balance_at_application` | Outstanding principal and applicant bank balance |
| `disbursal_date`, `installment_start_dt` | Disbursal and first installment dates (dropped before modeling) |
| `default` *(Target)* | Binary indicator of loan default (`True`/`1` = Default, `False`/`0` = No Default) |

#### Bureau Features (`bureau_data.csv`)
| Column | Description |
| --- | --- |
| `number_of_open_accounts` | Active open credit accounts |
| `number_of_closed_accounts` | Closed credit accounts |
| `total_loan_months` | Total loan duration in months (combined into `delinquent_ratio`) |
| `delinquent_months` | Total delinquent months (`19,998` zeros; used in engineered ratios) |
| `total_dpd` | Total days past due (used in `avg_dpd_per_deliquency`) |
| `enquiry_count` | Total credit enquiries |
| `credit_utilization_ratio` | Percentage of available credit utilized |

---

## Technologies & Libraries

| Technology / Library | Version | Purpose |
| --- | --- | --- |
| **Python** | `3.12+` (verified `3.12.10`) | Core programming language |
| **Jupyter Notebook** (`notebook`) | `7.6.0` | Interactive development, EDA, training, and evaluation |
| **pandas** | `3.0.3` | Data loading, merging, cleaning, encoding, and decile analysis |
| **NumPy** | `2.5.1` | Numerical computation, conditional feature creation, sigmoid scoring |
| **Matplotlib** | `3.11.1` | Plot layout, ROC curve, and coefficient importance charts |
| **Seaborn** | `0.13.2` | Boxplots, histograms, KDE distributions, and correlation heatmap |
| **SciPy** | `1.18.0` | Scientific utilities (`uniform`, `randint` imported in notebook; required by scikit-learn/statsmodels) |
| **scikit-learn** | `1.9.0` | Train/test splitting, `MinMaxScaler`, Logistic Regression, Random Forest, `RandomizedSearchCV`, cross-validation, metrics |
| **statsmodels** | `0.15.0` | Variance Inflation Factor (`variance_inflation_factor`) multicollinearity checks |
| **imbalanced-learn** | `0.14.2` | `RandomUnderSampler` and `SMOTETomek` resampling |
| **XGBoost** | `3.4.1` | Gradient-boosted decision tree classifier (`XGBClassifier`) |
| **Optuna** | `5.1.0` | Bayesian hyperparameter optimization for Logistic Regression and XGBoost |
| **Joblib** | `1.5.3` | Saving and loading the model artifact (`model_data.joblib`) |
| **Streamlit** | `1.68.0` | Interactive web interface for real-time default probability and credit-score prediction |

> **Compatibility note:** The notebook uses **Python 3.12.10** (required by `numpy==2.5.1`, `scipy==1.18.0`, and `xgboost==3.4.1`) and **pandas 3.x** (Cell 71 explicitly checks `dtype == 'str'`, which differs from `object` dtype in pandas 2.x).

---

## Project Structure

```text
Development-of-Credit-Risk-Model-using-Classification/
├── app/
│   ├── artifacts/
│   │   └── model_data.joblib        # Saved Logistic Regression model, scaler & feature metadata
│   ├── main.py                      # Streamlit web application UI
│   └── prediction_helper.py         # Preprocessing, sigmoid probability & credit-score logic
├── dataset/
│   ├── bureau_data.csv              # Credit bureau history (50,000 × 8)
│   ├── customers.csv                # Customer demographics (50,000 × 12)
│   └── loans.csv                    # Loan details and default target (50,000 × 15)
├── credit_risk_model.ipynb          # End-to-end EDA, feature engineering, modeling & evaluation
├── requirements.txt                 # Pinned Python dependencies
└── README.md                        # Project documentation
```

*(IDE configuration files in `.idea/`, `app/.idea/`, Jupyter checkpoints in `.ipynb_checkpoints/`, and Python bytecode in `__pycache__/` are omitted for clarity.)*

---

## Machine Learning Workflow

1. **Data Loading & Integration**
   - Loads `customers.csv`, `loans.csv`, and `bureau_data.csv` and merges them on `cust_id` into a single `50,000 × 33` DataFrame.
   - Casts `default` from boolean to integer (`0`/`1`).

2. **Train–Test Split**
   - Stratified 75% / 25% split (`train_test_split(..., stratify=y, test_size=0.25, random_state=42)`): `37,500` training rows and `12,500` test rows.

3. **Data Cleaning**
   - Imputes missing `residence_type` values (`47` train, `15` test) with the training-set mode (`'Owned'`).
   - Verifies zero duplicate rows in the training set.
   - Filters `processing_fee / loan_amount < 0.03`, removing `12` rows from train (`37,488` remaining: `34,265` non-default, `3,223` default) and `3` rows from test (`12,497` remaining: `11,423` non-default, `1,074` default). Across the full dataset, `7` rows had ratios `> 0.03` and `8` rows had `processing_fee = 0` and `loan_amount = 0` (`NaN` ratio).
   - Replaces `'Personaal'` typo in `loan_purpose` with `'Personal'` in both train and test sets (`22` rows total across dataset).

4. **Exploratory Data Analysis (EDA)**
   - Boxplots and histograms for all 19 continuous columns.
   - KDE plots grouped by `default` status across continuous variables.
   - Observed higher default density for younger borrowers and for higher `loan_tenure_months`, `delinquent_months`, `total_dpd`, and `credit_utilization_ratio`.
   - Correlation heatmap of VIF-filtered numeric variables plus `default`.

5. **Feature Engineering**
   - `loan_to_income = loan_amount / income`
   - `delinquent_ratio = delinquent_months * 100 / total_loan_months`
   - `avg_dpd_per_deliquency = total_dpd / delinquent_months` when `delinquent_months != 0`, else `0`
   - Drops IDs (`cust_id`, `loan_id`), date strings (`disbursal_date`, `installment_start_dt`), and raw component columns (`loan_amount`, `income`, `total_loan_months`, `delinquent_months`, `total_dpd`).

6. **Scaling, Multicollinearity (VIF) & Feature Selection (WoE/IV)**
   - Scales 18 numerical columns with `MinMaxScaler`. *(See [Known Limitations & Technical Notes](#known-limitations--technical-notes) regarding `fit_transform` on `X_test`.)*
   - Drops 5 high-VIF features: `sanction_amount` (`65.35`), `processing_fee`, `gst`, `net_disbursement` (each `~1.00e15`), and `principal_outstanding` (`7.63`). All remaining 13 numerical features have VIF `≤ 1.77`.
   - Computes **Information Value (IV)** using 10 bins for numerical features and selects features with `IV > 0.02`:

   | Rank | Feature | IV |
   | ---: | --- | ---: |
   | 1 | `credit_utilization_ratio` | `2.353` |
   | 2 | `delinquent_ratio` | `0.717` |
   | 3 | `loan_to_income` | `0.476` |
   | 4 | `avg_dpd_per_deliquency` | `0.402` |
   | 5 | `loan_purpose` | `0.369` |
   | 6 | `residence_type` | `0.247` |
   | 7 | `loan_tenure_months` | `0.219` |
   | 8 | `loan_type` | `0.163` |
   | 9 | `age` | `0.089` |
   | 10 | `number_of_open_accounts` | `0.085` |

   - Applies one-hot encoding (`pd.get_dummies(..., drop_first=True, dtype=int)`) to the 3 selected categorical variables (`residence_type`, `loan_purpose`, `loan_type`), producing **13 final model features**.

7. **Model Development & Class Imbalance Experiments**
   - **Attempt 1**: Baseline and `RandomizedSearchCV`-tuned models without resampling.
   - **Attempt 2**: `RandomUnderSampler` (`3,223` samples per class).
   - **Attempt 3**: `SMOTETomek` (`34,197` samples per class) + Logistic Regression tuned with **Optuna** (`50` trials, 3-fold CV `f1_macro`).
   - **Attempt 4**: `SMOTETomek` (`34,197` samples per class) + XGBoost tuned with **Optuna** (`50` trials, 3-fold CV `f1_macro`).

8. **Model Serialization & Prediction Pipeline**
   - Selects Optuna-tuned **Logistic Regression** (`best_model_logistic`) as `final_model` for its strong default recall (`0.94`), ROC-AUC (`0.9836`), Gini (`0.9673`), KS (`86.09%`), and interpretability.
   - Saves a dictionary containing `model`, `features`, `scaler`, and `cols_to_scale` using `joblib.dump`.
   - `app/prediction_helper.py` loads `app/artifacts/model_data.joblib`, constructs and scales the input row, computes the default probability via the logistic sigmoid function:

   $$p(\text{default}) = \frac{1}{1 + e^{-(X \cdot \beta^T + \beta_0)}}$$

   and maps the non-default probability to a **300–900 credit score**:

   $$\text{Credit Score} = 300 + (1 - p(\text{default})) \times 600$$

   | Score Range | Rating |
   | --- | --- |
   | `300 – 499` | Poor |
   | `500 – 649` | Average |
   | `650 – 749` | Good |
   | `750 – 900` | Excellent |

---

## Models Used

| Algorithm | Library | Purpose in This Project |
| --- | --- | --- |
| **Logistic Regression** | `scikit-learn` | Interpretable linear baseline and **final deployed model**; produces well-structured log-odds coefficients for scorecard conversion. |
| **Random Forest Classifier** | `scikit-learn` | Bagged decision-tree ensemble baseline to test non-linear feature interactions (Attempt 1). |
| **XGBoost Classifier** | `xgboost` | Gradient-boosted tree ensemble benchmarked across raw, undersampled, and `SMOTETomek`-resampled data with both `RandomizedSearchCV` and Optuna tuning. |

---

## Model Evaluation

All test metrics below are taken directly from `credit_risk_model.ipynb` outputs on the held-out test set (`12,497` records: `11,423` class `0`, `1,074` class `1`).

### Classification Report Comparison

| Attempt | Model | Resampling / Tuning | Accuracy | Class 0 (P / R / F1) | Class 1 Default (P / R / F1) | Macro F1 |
| --- | --- | --- | ---: | :---: | :---: | ---: |
| 1 | Logistic Regression | None / Default | `0.96` | `0.97 / 0.99 / 0.98` | `0.85 / 0.71 / 0.78` | `0.88` |
| 1 | Random Forest | None / Default | `0.97` | `0.97 / 0.99 / 0.98` | `0.86 / 0.70 / 0.78` | `0.88` |
| 1 | XGBoost | None / Default | `0.96` | `0.98 / 0.98 / 0.98` | `0.82 / 0.75 / 0.78` | `0.88` |
| 1 | Logistic Regression | None / `RandomizedSearchCV` (CV F1: `0.7571`) | `0.96` | `0.98 / 0.99 / 0.98` | `0.84 / 0.73 / 0.78` | `0.88` |
| 1 | XGBoost | None / `RandomizedSearchCV` (CV F1: `0.7879`) | `0.96` | `0.98 / 0.98 / 0.98` | `0.77 / 0.82 / 0.80` | `0.89` |
| 2 | Logistic Regression | `RandomUnderSampler` / Default | `0.92` | `1.00 / 0.91 / 0.95` | `0.51 / 0.95 / 0.67` | `0.81` |
| 2 | XGBoost | `RandomUnderSampler` / Attempt 1 best params | `0.92` | `1.00 / 0.91 / 0.95` | `0.52 / 0.98 / 0.68` | `0.82` |
| 3 | Logistic Regression | `SMOTETomek` / Default | `0.93` | `0.99 / 0.93 / 0.96` | `0.56 / 0.94 / 0.70` | `0.83` |
| **3 (Final)** | **Logistic Regression** | **`SMOTETomek` / Optuna (CV macro F1: `0.9459`)** | **`0.93`** | **`0.99 / 0.93 / 0.96`** | **`0.56 / 0.94 / 0.70`** | **`0.83`** |
| 4 | XGBoost | `SMOTETomek` / Optuna (CV macro F1: `0.9772`) | `0.96` | `0.99 / 0.97 / 0.98` | `0.73 / 0.85 / 0.78` | `0.88` |

**Final Logistic Regression Best Hyperparameters (Optuna Trial 42):**
- `C = 3.574543053130344`
- `solver = 'lbfgs'`
- `tol = 0.00015251046124112205`
- `class_weight = 'balanced'`

**Optuna XGBoost Best Hyperparameters (Trial 38, not selected for deployment):**
- `lambda = 0.1166`, `alpha = 0.5140`, `subsample = 0.8926`, `colsample_bytree = 0.8518`, `max_depth = 10`, `eta = 0.1513`, `gamma = 0.2122`, `scale_pos_weight = 1.4371`, `min_child_weight = 2`, `max_delta_step = 7`

### Credit-Risk Discrimination Metrics (Final Logistic Regression)

- **ROC-AUC**: `0.9836` (`0.9836266665101657`)
- **Gini Coefficient** (`2 × AUC − 1`): `0.9673` (`0.9672533330203315`)
- **Maximum KS Statistic**: `86.090` (achieved at Decile 8)
- **Top 3 Deciles Default Capture Rate** (Deciles 9, 8, 7): `99.534%` (`1,069` of `1,074` defaults)

### Decile Rank-Order & KS Table

| Decile | Prob. Range | Events (Defaults) | Non-events | Cum. Event Rate (%) | Cum. Non-event Rate (%) | KS |
| ---: | :---: | ---: | ---: | ---: | ---: | ---: |
| 9 | `0.818 – 1.000` | 898 | 352 | `83.613` | `3.082` | `80.531` |
| **8** | **`0.207 – 0.818`** | **162** | **1,088** | **`98.696`** | **`12.606`** | **`86.090`** |
| 7 | `0.028 – 0.207` | 9 | 1,240 | `99.534` | `23.461` | `76.073` |
| 6 | `0.004 – 0.028` | 5 | 1,245 | `100.000` | `34.361` | `65.639` |
| 5 | `0.001 – 0.004` | 0 | 1,249 | `100.000` | `45.295` | `54.705` |
| 4 | `0.000 – 0.001` | 0 | 1,250 | `100.000` | `56.237` | `43.763` |
| 3 | `0.000 – 0.000` | 0 | 1,250 | `100.000` | `67.180` | `32.820` |
| 2 | `0.000 – 0.000` | 0 | 1,249 | `100.000` | `78.114` | `21.886` |
| 1 | `0.000 – 0.000` | 0 | 1,250 | `100.000` | `89.057` | `10.943` |
| 0 | `0.000 – 0.000` | 0 | 1,250 | `100.000` | `100.000` | `0.000` |

### Final Logistic Regression Coefficients

Intercept: **`-20.8589`**

| Feature | Coefficient | Direction on Default Risk |
| --- | ---: | --- |
| `loan_to_income` | `+17.3784` | Strongly increases risk |
| `credit_utilization_ratio` | `+16.0099` | Strongly increases risk |
| `delinquent_ratio` | `+13.8077` | Strongly increases risk |
| `avg_dpd_per_deliquency` | `+2.0315` | Increases risk |
| `residence_type_Rented` | `+1.8578` | Increases risk (vs. `Mortgage`) |
| `number_of_open_accounts` | `+1.2018` | Increases risk |
| `loan_purpose_Personal` | `+1.0560` | Increases risk (vs. `Auto`) |
| `loan_type_Unsecured` | `+1.0560` | Increases risk (vs. `Secured`) |
| `loan_purpose_Education` | `+0.9810` | Increases risk (vs. `Auto`) |
| `loan_tenure_months` | `+0.6799` | Slightly increases risk |
| `age` | `-0.0632` | Slightly decreases risk |
| `residence_type_Owned` | `-1.8486` | Decreases risk (vs. `Mortgage`) |
| `loan_purpose_Home` | `-3.4631` | Strongly decreases risk (vs. `Auto`) |

---

## Installation & Setup

### Prerequisites

- **Python 3.12+** (verified on Python `3.12.10`)
- **Git**

### 1. Clone the Repository

```bash
git clone https://github.com/RadeeshaPR/Development-of-Credit-Risk-Model-using-Classification.git
cd Development-of-Credit-Risk-Model-using-Classification
```

### 2. Create and Activate a Virtual Environment

**Windows (PowerShell):**
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

**Windows (Command Prompt):**
```cmd
python -m venv .venv
.venv\Scripts\activate.bat
```

**macOS / Linux:**
```bash
python3 -m venv .venv
source .venv/bin/activate
```

### 3. Install Dependencies

```bash
pip install --upgrade pip
pip install -r requirements.txt
```

---

## How to Run

### Option A: Run the Training & Analysis Notebook

1. Launch Jupyter Notebook from the project root:

   ```bash
   jupyter notebook
   ```

2. Open and execute **`credit_risk_model.ipynb`** from top to bottom (**Kernel → Restart & Run All**). This is the only notebook in the repository and contains the full workflow from data loading to model export.

> **Note on artifact path:** Cell 120 saves the model to `'artifacts/model_data.joblib'`, whereas the Streamlit app loads `'app/artifacts/model_data.joblib'`. Create an `artifacts/` folder before re-running Cell 120, or copy the generated file into `app/artifacts/model_data.joblib` if you want the app to use a newly trained model.

### Option B: Run the Streamlit Web App

From the **project root directory** (required so the relative path `app/artifacts/model_data.joblib` resolves correctly):

```bash
streamlit run app/main.py
```

Enter applicant details (age, income, loan amount, tenure, average DPD, delinquency ratio, credit utilization ratio, open loan accounts, residence type, loan purpose, and loan type) and click **Calculate Risk** to view the predicted default probability, credit score (`300–900`), and rating tier.

---

## Results & Insights

- **Resampling trades precision for default recall**: Without resampling, models achieve `0.96–0.97` accuracy but only `0.70–0.82` recall on defaults (`class 1`). Applying `RandomUnderSampler` or `SMOTETomek` raises default recall sharply (`0.94–0.98`) at the cost of lower precision (`0.51–0.56`)—a typical risk-management trade-off when missed defaults are costlier than false alarms.
- **Top risk drivers**: `loan_to_income` (`+17.38`), `credit_utilization_ratio` (`+16.01`), and `delinquent_ratio` (`+13.81`) dominate default risk in the final Logistic Regression model, while `loan_purpose_Home` (`-3.46`) and `residence_type_Owned` (`-1.85`) are associated with lower default risk.
- **Strong rank ordering**: The highest-risk decile (`Decile 9`) captures `83.61%` of all defaults, the top two deciles capture `98.70%`, and the top three deciles capture `99.53%` (`1,069` / `1,074`), with a peak KS of `86.09%`.
- **Perfect collinearity between two categorical indicators**: In this dataset, every `Personal` (and `Personaal`) loan is `Unsecured`, and every `Auto`, `Education`, and `Home` loan is `Secured`. Consequently, `loan_purpose_Personal` and `loan_type_Unsecured` are identical columns and received the exact same Logistic Regression coefficient (`+1.0560`).

---

## Known Limitations & Technical Notes

These findings were identified during code inspection and are documented here transparently (no existing notebook or application code was modified):

1. **Test-set scaler refit (`credit_risk_model.ipynb`, Cell 60)**: The notebook calls `scaler.fit_transform(X_test[cols_to_scale])` instead of `scaler.transform(...)`. This introduces test-set scaling leakage during evaluation and leaves the saved `MinMaxScaler` inside `app/artifacts/model_data.joblib` fitted on `X_test` rather than `X_train`.
2. **Suspiciously high IV for `credit_utilization_ratio` (`2.353`)**: Under standard credit-risk guidelines, `IV > 0.5` indicates either an unusually strong (possibly synthetic) signal or potential leakage; it should be validated against real-world/out-of-time production data.
3. **Collinear encoded features**: `loan_purpose_Personal` and `loan_type_Unsecured` carry identical information (100% overlap in the dataset).
4. **WoE label naming swap (Cell 69)**: The `calculate_woe_iv` helper renames `sum` of `default` (bad events) to `'good'`. IV is mathematically symmetric and unaffected, but WoE signs are inverted relative to standard credit-risk convention.
5. **Notebook vs. presentation differences**: The Phase 1 presentation mentions an out-of-time validation split (`Feb 2022–Feb 2024` train vs. `Mar 2024–May 2024` test) and replacing invalid `loan_purpose` values with the mode. The actual notebook uses a stratified random 75%/25% split across the full `2019-07-24` to `2024-07-22` dataset, fixes `'Personaal'` → `'Personal'`, and imputes missing `residence_type` with the mode.
6. **Artifact path & minor UI/code typos**:
   - Cell 120 saves to `'artifacts/model_data.joblib'`, while `app/prediction_helper.py` loads `'app/artifacts/model_data.joblib'` (relative to the project root).
   - Feature name spelling `avg_dpd_per_deliquency` (missing second `n`) is used consistently across the notebook and `app/prediction_helper.py`.
   - `app/main.py` contains minor display typos (`"Luki Finance:Credit Risk Modeling"`, `"Deafult Probability"`).
   - `df_grouped['Event Rate']` and `Non-event Rate` changed between Cells 109 and 110 due to an out-of-order cell execution (`exec=208` → `exec=214`).
   - `from scipy.stats import uniform, randint` in Cell 86 is imported but not used.

---

## Future Improvements

- **Fix preprocessing leakage**: Use `scaler.transform(X_test[cols_to_scale])` (or wrap scaling, encoding, and resampling inside an `imblearn.pipeline.Pipeline` / `sklearn.compose.ColumnTransformer`) so cross-validation and test evaluation are strictly leak-free.
- **Fit the scaler only on final model features**: Avoid storing dummy placeholder values (`number_of_dependants`, `zipcode`, `sanction_amount`, etc.) in `app/prediction_helper.py` by fitting the scaler exclusively on the numerical features consumed by the model.
- **Implement true out-of-time (OOT) validation**: Evaluate temporal stability using `disbursal_date` (e.g., training on older loans and validating on the most recent quarter(s)) in addition to stratified CV.
- **Probability calibration & threshold tuning**: Because `SMOTETomek` and `class_weight='balanced'` distort predicted probabilities, apply Platt scaling or isotonic calibration before converting probabilities into 300–900 credit scores, and tune decision thresholds using business cost ratios.
- **Resolve collinearity & naming consistency**: Drop one of the redundant `loan_purpose_Personal` / `loan_type_Unsecured` indicators (or test L1/ElasticNet regularization), correct minor typos (`avg_dpd_per_deliquency`, UI labels), and standardize the `app/artifacts/model_data.joblib` path.
- **Add automated tests & CI**: Add unit tests for `prepare_df`, `calculate_credit_score`, and schema validation, plus a GitHub Actions workflow.
- **Add model explainability**: Integrate SHAP or LIME explanations into the notebook and Streamlit app to explain individual applicant credit scores.

---

## Author

- **RadeeshaPR** — [GitHub Repository](https://github.com/RadeeshaPR/Development-of-Credit-Risk-Model-using-Classification)
