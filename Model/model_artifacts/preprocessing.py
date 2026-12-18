import numpy as np
import pandas as pd

TARGET = "Final_Exam_Score"
ID_COL = "Student_ID"
PURPOSES = ["Concept Understanding", "Summarization", "Direct Assignment Solving", "Not Used"]
NUMERIC_BOUNDS = {
    "Study_Hours_Per_Day": (0.0, 24.0),
    "Attendance_Percentage": (0.0, 100.0),
    "AI_Tools_Usage_Hours": (0.0, 24.0),
    "Sleep_Hours_Per_Night": (0.0, 24.0),
    "Previous_GPA": (0.0, 4.0),
}
RAW_FEATURES = list(NUMERIC_BOUNDS) + ["AI_Usage_Purpose"]


def purpose_column(purpose):
    return "Purpose_" + purpose.replace(" ", "_")


def clean_raw(df):
    out = df.copy()
    out["AI_Usage_Purpose"] = out["AI_Usage_Purpose"].astype(str).str.strip()
    for column, (low, high) in NUMERIC_BOUNDS.items():
        out[column] = pd.to_numeric(out[column], errors="coerce").clip(low, high)
    not_used = out["AI_Usage_Purpose"].eq("Not Used")
    missing_hours = out["AI_Tools_Usage_Hours"].isna()
    out.loc[not_used & missing_hours, "AI_Tools_Usage_Hours"] = 0.0
    return out


def engineer_features(df):
    data = clean_raw(df)
    study = data["Study_Hours_Per_Day"]
    attendance = data["Attendance_Percentage"]
    ai_hours = data["AI_Tools_Usage_Hours"]
    sleep = data["Sleep_Hours_Per_Night"]
    gpa = data["Previous_GPA"]
    purpose = data["AI_Usage_Purpose"]

    features = pd.DataFrame(index=data.index)
    features["Study_Hours_Per_Day"] = study
    features["Attendance_Percentage"] = attendance
    features["AI_Tools_Usage_Hours"] = ai_hours
    features["Sleep_Hours_Per_Night"] = sleep
    features["Previous_GPA"] = gpa

    total_time = study + ai_hours
    share = ai_hours / total_time.replace(0, np.nan)
    features["AI_Share"] = share.mask(total_time.eq(0), 0.0)
    features["Study_Sleep_Ratio"] = study / sleep.replace(0, np.nan)
    features["Effective_Study_Hours"] = study * attendance / 100.0
    features["GPA_Study_Interaction"] = gpa * study
    both_known = ai_hours.notna() & study.notna()
    features["AI_Exceeds_Study"] = (ai_hours > study).astype(float).where(both_known)
    features["AI_Used"] = (~purpose.eq("Not Used")).astype(float)

    for name in PURPOSES:
        features[purpose_column(name)] = purpose.eq(name).astype(float)
    for name in PURPOSES[:-1]:
        features["AI_Hours_x_" + purpose_column(name)] = ai_hours * purpose.eq(name).astype(float)
    return features


def predict_scores(raw_df, model, feature_names, half_width=None):
    features = engineer_features(raw_df)[feature_names]
    prediction = np.clip(model.predict(features), 0.0, 100.0)
    result = pd.DataFrame({"Predicted_Score": prediction}, index=raw_df.index)
    if half_width is not None:
        result["Lower_Bound"] = np.clip(prediction - half_width, 0.0, 100.0)
        result["Upper_Bound"] = np.clip(prediction + half_width, 0.0, 100.0)
    return result


def load_artifacts(directory):
    import json
    from pathlib import Path
    from catboost import CatBoostRegressor

    directory = Path(directory)
    model = CatBoostRegressor()
    model.load_model(str(directory / "catboost_final_model.cbm"))
    with open(directory / "model_metadata.json", "r", encoding="utf-8") as handle:
        metadata = json.load(handle)
    return model, metadata
