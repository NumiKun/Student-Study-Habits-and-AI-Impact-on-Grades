# Student Study Habits & AI Impact on Grades

An end-to-end machine learning, explainability, and scenario-simulation project investigating how everyday study habits and different styles of AI tool usage relate to students' final exam performance.

## Project Overview

Artificial intelligence tools have quickly become part of daily student life, yet their academic impact remains widely debated. Does using AI improve exam scores, or can over-reliance on AI shortcuts hurt long-term learning?

This project answers that question using a dataset of 5,000 students. Rather than stopping at a black-box prediction model, the pipeline delivers three practical components:

1. **Accurate Score Prediction with Uncertainty Quantification:** A tuned CatBoost regression model that explains approximately **84% of the variance** (`R2 = 0.8395`) in final exam scores, paired with calibrated **90% conformal prediction intervals** so every estimate communicates its margin of uncertainty.
2. **Transparent Model Explainability (XAI):** Global and local explanations using **SHAP values** and **Partial Dependence / ICE plots**, revealing how study time, attendance, sleep, prior GPA, and AI usage purpose interact.
3. **What-If Study Simulator:** Reusable inference functions that allow educators, students, or downstream web applications to simulate how changing specific habits (such as sleeping more or shifting how AI is used) alters expected exam outcomes.

---

## Key Findings at a Glance

- **How AI is used matters more than whether AI is used.** Across all four AI usage groups, students share nearly identical baseline study hours (~4.5 hours/day) and prior GPAs (~3.00). Yet their average final exam scores diverge sharply:
  - **Concept Understanding:** `72.84` average score (highest)
  - **Summarization:** `69.62` average score
  - **Not Used:** `66.60` average score
  - **Direct Assignment Solving:** `65.69` average score (lowest — even lower than students who do not use AI at all)
- **Switching AI habits carries a large model-implied effect.** Holding study time, attendance, sleep, and prior GPA constant, shifting from *Direct Assignment Solving* to *Concept Understanding* is associated with an average **+7.28-point** increase in predicted exam score. Even stopping AI use altogether is associated with a **+1.10-point** improvement over *Direct Assignment Solving*.
- **Consistent effort and attendance remain the strongest drivers.** Engineered features capturing combined effort — `Effective_Study_Hours` (`Study Hours x Attendance`) and `GPA_Study_Interaction` — account for nearly **38.5%** of the model's total SHAP attribution, followed by raw study hours, prior GPA, attendance, AI usage purpose, and sleep.
- **Honest model benchmarking shows a largely additive signal.** Regularized linear regression (`Ridge Regression`, hold-out RMSE `4.72`) and tuned `CatBoost` (hold-out RMSE `4.78`, 95% CI `4.55` to `5.03`) perform within statistical sampling noise of each other. CatBoost is selected as the primary production model for its native handling of missing values, non-linear interaction modeling, and exact TreeSHAP explanations.

---

## Dataset Source and Description

The dataset used in this project is sourced from Kaggle:
- **Dataset:** [Student Study Habits and AI Impact on Grades (Kaggle)](https://www.kaggle.com/datasets/engammaratef/student-study-habits-and-ai-impact-on-grades)
- **Local File:** `Dataset/student_study_habits_ai_impact.csv`
- **Dimensions:** 5,000 rows x 8 columns (zero duplicate rows, unique `Student_ID` per record)

### Feature Summary

| Column | Type | Range / Categories | Missing Values | Description |
| :--- | :--- | :--- | :--- | :--- |
| `Student_ID` | Identifier | `S00001` to `S05000` | 0 (0.0%) | Unique anonymized student identifier |
| `Study_Hours_Per_Day` | Numeric | `0.00` to `11.57` | 75 (1.5%) | Average daily hours spent studying |
| `Attendance_Percentage` | Numeric | `40.00` to `100.00` | 75 (1.5%) | Percentage of classes attended |
| `AI_Tools_Usage_Hours` | Numeric | `0.00` to `6.00` | 75 (1.5%) | Daily hours spent using AI tools |
| `AI_Usage_Purpose` | Categorical | `Concept Understanding`, `Summarization`, `Direct Assignment Solving`, `Not Used` | 0 (0.0%) | Primary way the student uses AI tools |
| `Sleep_Hours_Per_Night` | Numeric | `4.00` to `10.00` | 75 (1.5%) | Average nightly hours of sleep |
| `Previous_GPA` | Numeric | `2.00` to `4.00` | 75 (1.5%) | Student's prior cumulative GPA |
| `Final_Exam_Score` | Numeric (Target) | `32.20` to `100.00` | 0 (0.0%) | Final exam score (0 to 100 scale) |

### Data Audit Notes

- Missing values are small and isolated (~1.5% per numeric feature) and never affect the target variable.
- Fourteen records labeled `AI_Usage_Purpose = "Not Used"` have missing `AI_Tools_Usage_Hours`; these are deterministically imputed to `0.0` before modeling rather than filled with a statistical average.
- A subset of 436 students report `AI_Tools_Usage_Hours > Study_Hours_Per_Day`, indicating heavy AI reliance relative to independent study. These records are retained and explicitly captured via engineered ratio features.

---

## Repository Structure

```text
Student Study Habits & AI Impact on Grades/
|-- Dataset/
|   `-- student_study_habits_ai_impact.csv
|-- Model/
|   |-- Student_Score_Prediction_Pipeline.ipynb
|   `-- model_artifacts/
|       |-- catboost_final_model.cbm         # Production model refitted on all 5,000 rows
|       |-- catboost_holdout_model.cbm       # Model trained on the 80% training split
|       |-- preprocessing.py                 # Shared cleaning, feature engineering, and inference module
|       |-- model_metadata.json              # Metrics, hyperparameters, features, and conformal bounds
|       |-- cv_model_comparison.csv          # 5-fold cross-validation benchmark table
|       |-- optuna_trials.csv                # Hyperparameter optimization history
|       |-- shap_importance.csv              # Global SHAP feature attribution rankings
|       |-- holdout_predictions.csv          # Hold-out predictions, intervals, and residuals
|       `-- figures/                         # 17 exported EDA, diagnostic, XAI, and simulator charts
|-- LICENSE
`-- README.md
```

---

## Methodology and Pipeline Architecture

All preprocessing and feature engineering logic is encapsulated in `Model/model_artifacts/preprocessing.py` and imported directly into the notebook. This guarantees that training, validation, and downstream inference execute identical transformations with zero train-serve skew.

### 1. Data Cleaning and Feature Engineering

Stateless cleaning enforces valid physical bounds (for example, `0` to `24` hours/day, `0` to `100` attendance, `0` to `4` GPA) and applies the logical zero-imputation rule for `Not Used` records. From the 6 raw inputs, the pipeline constructs 18 model features:

- **`Effective_Study_Hours`:** `Study_Hours_Per_Day * Attendance_Percentage / 100` — weights study effort by class engagement.
- **`GPA_Study_Interaction`:** `Previous_GPA * Study_Hours_Per_Day` — captures the compounding effect of prior academic foundation and current effort.
- **`Study_Sleep_Ratio`:** `Study_Hours_Per_Day / Sleep_Hours_Per_Night` — proxies academic workload relative to rest (burnout risk).
- **`AI_Share`:** `AI_Tools_Usage_Hours / (Study_Hours_Per_Day + AI_Tools_Usage_Hours)` — measures proportion of total learning time spent on AI.
- **`AI_Exceeds_Study` & `AI_Used`:** Binary flags indicating whether AI usage exceeds independent study and whether AI is used at all.
- **Purpose Encoding & Interaction Terms:** One-hot indicators for `AI_Usage_Purpose` paired with `AI_Tools_Usage_Hours x Purpose` interactions so both linear and tree models can separate the impact of duration from intent.

Remaining missing values are handled strictly inside cross-validation folds (median imputation for linear/bagged baselines; native missing-value handling for gradient boosting models) to prevent data leakage.

### 2. Validation and Model Benchmarking

The dataset is partitioned into an **80% training set (4,000 rows)** and a **20% hold-out test set (1,000 rows)**, stratified by `AI_Usage_Purpose`. Eight models are evaluated on identical 5-fold cross-validation splits:

| Model | CV RMSE (Mean +/- SD) | CV MAE | CV R2 (Mean +/- SD) |
| :--- | :---: | :---: | :---: |
| Ridge Regression | `4.6952 +/- 0.2199` | `3.7341` | `0.8419 +/- 0.0141` |
| **CatBoost (Tuned via Optuna)** | **`4.7317 +/- 0.2171`** | **`3.7505`** | **`0.8394 +/- 0.0142`** |
| XGBoost | `4.8046 +/- 0.2219` | `3.7945` | `0.8344 +/- 0.0147` |
| CatBoost (Default) | `4.8239 +/- 0.2668` | `3.8171` | `0.8330 +/- 0.0179` |
| LightGBM | `4.8853 +/- 0.2382` | `3.8644` | `0.8287 +/- 0.0165` |
| HistGradientBoosting | `4.8876 +/- 0.2229` | `3.8681` | `0.8286 +/- 0.0150` |
| Extra Trees | `4.9216 +/- 0.1947` | `3.9036` | `0.8264 +/- 0.0119` |
| Random Forest | `4.9393 +/- 0.1957` | `3.9056` | `0.8251 +/- 0.0127` |
| Mean Baseline | `11.8208 +/- 0.1741` | `9.3948` | `-0.0008 +/- 0.0010` |

### 3. Hyperparameter Optimization and Uncertainty Calibration

- **Optuna (TPE Sampler, 30 trials):** Tuning reduced CatBoost's 5-fold CV RMSE from `4.8239` to `4.7317`, selecting shallow, well-regularized trees (`depth = 3`, `iterations = 1000`, `learning_rate = 0.0335`, `l2_leaf_reg = 8.97`).
- **Split-Conformal Prediction Intervals:** Using the 90th percentile of out-of-fold absolute residuals on the training partition produces a calibrated symmetric half-width of **`+/- 7.71` exam points**. Evaluated on the untouched hold-out set, this interval achieves **89.70% empirical coverage** (closely matching the 90% nominal target).

---

## Hold-Out Evaluation and Visual Insights

Evaluated once on the stratified 1,000-student hold-out set with 2,000-sample bootstrap confidence intervals:

| Metric | Tuned CatBoost | 95% Bootstrap CI | Ridge Regression | Mean Baseline |
| :--- | :---: | :---: | :---: | :---: |
| **RMSE** | `4.7847` | `[4.5517, 5.0275]` | `4.7183` | `11.9726` |
| **MAE** | `3.7532` | `[3.5735, 3.9399]` | `3.7081` | `9.4762` |
| **R2** | `0.8395` | `[0.8181, 0.8573]` | `0.8439` | `-0.0048` |

Residuals are centered near zero (mean `-0.024`, standard deviation `4.785`), and segment error checks confirm stable MAE (roughly `3.5` to `4.1` points) across AI usage purposes, study hour bands, and GPA tiers.

### Correlation and Score Distribution by AI Usage Purpose

![Correlation and Purpose Distribution](Model/model_artifacts/figures/02_correlation_and_purpose.png)

### Global Feature Importance (SHAP Summary)

| Rank | Feature | Mean Absolute SHAP | Share of Impact |
| :---: | :--- | :---: | :---: |
| 1 | `Effective_Study_Hours` | `3.26` | `20.04%` |
| 2 | `GPA_Study_Interaction` | `3.00` | `18.46%` |
| 3 | `Study_Hours_Per_Day` | `1.79` | `11.00%` |
| 4 | `Previous_GPA` | `1.29` | `7.94%` |
| 5 | `Attendance_Percentage` | `1.23` | `7.58%` |
| 6 | `Purpose_Concept_Understanding` | `0.96` | `5.90%` |
| 7 | `AI_Hours_x_Purpose_Concept_Understanding` | `0.89` | `5.47%` |
| 8 | `Sleep_Hours_Per_Night` | `0.89` | `5.46%` |

![SHAP Summary Plot](Model/model_artifacts/figures/11_shap_summary.png)

### Interaction Between AI Usage Hours and Purpose

Partial dependence curves computed through the full feature-engineering pipeline show that increasing AI hours is associated with higher scores across purposes, but **purpose creates a substantial vertical gap**: students using AI for *Concept Understanding* consistently outperform all other groups at every usage duration.

![Purpose and AI Hours Interaction](Model/model_artifacts/figures/14_purpose_hours_interaction.png)

### What-If Simulator: Switching AI Usage Purpose

The matrix below aggregates individual what-if simulations across the training population, showing the average model-implied score change when moving from one AI usage strategy to another while keeping all other student habits constant.

![Purpose Switch Matrix](Model/model_artifacts/figures/17_purpose_switch_matrix.png)

---

## Getting Started

### Prerequisites

- Python 3.10 or higher (tested on Python 3.14)
- Recommended packages:

```bash
pip install numpy pandas scipy scikit-learn catboost xgboost lightgbm optuna shap matplotlib seaborn statsmodels jupyter
```

### Running the Full Notebook

1. Clone this repository and navigate into the project directory.
2. Open `Model/Student_Score_Prediction_Pipeline.ipynb` in Jupyter Lab, Jupyter Notebook, or VS Code.
3. Run all cells from top to bottom to reproduce the EDA, cross-validation benchmark, Optuna tuning, explainability plots, and saved artifacts.

### Using the Saved Model for Inference

Because the model and preprocessing module are self-contained inside `Model/model_artifacts/`, you can run predictions directly on new student records (including records with missing values) without retraining:

```python
import sys
from pathlib import Path
import pandas as pd

artifact_dir = Path("Model/model_artifacts")
sys.path.insert(0, str(artifact_dir))

from preprocessing import load_artifacts, predict_scores

model, metadata = load_artifacts(artifact_dir)

students = pd.DataFrame([
    {
        "Study_Hours_Per_Day": 5.5,
        "Attendance_Percentage": 88.0,
        "AI_Tools_Usage_Hours": 1.5,
        "AI_Usage_Purpose": "Concept Understanding",
        "Sleep_Hours_Per_Night": 7.5,
        "Previous_GPA": 3.2,
    },
    {
        "Study_Hours_Per_Day": 3.0,
        "Attendance_Percentage": 72.0,
        "AI_Tools_Usage_Hours": 2.5,
        "AI_Usage_Purpose": "Direct Assignment Solving",
        "Sleep_Hours_Per_Night": 5.5,
        "Previous_GPA": 2.8,
    },
])

results = predict_scores(
    students,
    model=model,
    feature_names=metadata["model_feature_names"],
    half_width=metadata["prediction_interval"]["half_width"],
)

print(results)
```

---

## Limitations and Considerations

- **Observational Data, Not Causal Proof:** All findings and what-if simulations reflect statistical patterns learned from observational records. Unmeasured factors such as intrinsic student motivation, course difficulty, or instructor quality may confound the relationship between AI usage purpose and grades.
- **Ceiling Effects:** Both `Attendance_Percentage` and `Final_Exam_Score` are capped at `100`, which slightly compresses predictions and residuals at the upper tail.
- **External Generalizability:** Performance was verified using cross-validation and a stratified hold-out split from a single dataset. Before applying the model in a real academic environment, it should be re-validated on out-of-time or multi-institution data.

---

## Future Directions

- Deploy an interactive **Streamlit or Gradio** web interface on top of `Model/model_artifacts/` so students can explore the what-if simulator directly in a browser.
- Extend the study with **Causal Machine Learning** (such as Double Machine Learning or Causal Forests) to estimate heterogeneous treatment effects across different GPA and study-habit subgroups.
- Add automated data-drift monitoring if the pipeline is integrated into recurring semester evaluations.

---

## License and Attribution

- **Code License:** This project is licensed under the **MIT License** — see the [LICENSE](LICENSE) file for details. Anyone reusing or adapting the code must include the original copyright and license notice.
- **Dataset Credit:** Data originally published on Kaggle by Eng. Ammar Atef: [Student Study Habits and AI Impact on Grades](https://www.kaggle.com/datasets/engammaratef/student-study-habits-and-ai-impact-on-grades).
