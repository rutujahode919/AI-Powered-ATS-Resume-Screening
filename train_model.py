# =========================================================
# AI-POWERED ATS
# ML MODEL TRAINING
# =========================================================

import os
import glob
import random
import joblib
import warnings

import numpy as np
import pandas as pd
import kagglehub

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.impute import SimpleImputer

from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import (
    RandomForestClassifier,
    GradientBoostingClassifier
)

from sklearn.metrics import roc_auc_score

from xgboost import XGBClassifier


warnings.filterwarnings("ignore")

SEED = 42

np.random.seed(SEED)
random.seed(SEED)


# =========================================================
# 1. DOWNLOAD DATASET
# =========================================================

print("=" * 60)
print("AI-POWERED ATS ML MODEL TRAINING")
print("=" * 60)

print("\nDownloading dataset...")

dataset_path = kagglehub.dataset_download(
    "rhythmghai/resume-screening-dataset-200k-candidates"
)

print("Dataset downloaded.")


# =========================================================
# 2. FIND CSV
# =========================================================

csv_files = glob.glob(
    os.path.join(
        dataset_path,
        "**",
        "*.csv"
    ),
    recursive=True
)

if not csv_files:
    raise FileNotFoundError(
        "No CSV file found."
    )

csv_path = csv_files[0]

print("\nCSV:")
print(csv_path)


# =========================================================
# 3. LOAD DATA
# =========================================================

df = pd.read_csv(csv_path)

print("\nDataset loaded.")
print("Shape:", df.shape)


# =========================================================
# 4. FEATURES
# =========================================================

features = [
    "age",
    "education_level",
    "university_tier",
    "cgpa",
    "internships",
    "projects",
    "programming_languages",
    "certifications",
    "experience_years",
    "hackathons",
    "research_papers",
    "skills_score",
    "soft_skills_score",
    "resume_length_words",
    "company_type"
]

target = "hired"


X = df[features].copy()
y = df[target].copy()


# =========================================================
# 5. TRAIN TEST SPLIT
# =========================================================

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=SEED,
    stratify=y
)

print("\nTrain size:", X_train.shape)
print("Test size :", X_test.shape)


# =========================================================
# 6. COLUMN TYPES
# =========================================================

numeric_features = [
    "age",
    "cgpa",
    "internships",
    "projects",
    "programming_languages",
    "certifications",
    "experience_years",
    "hackathons",
    "research_papers",
    "skills_score",
    "soft_skills_score",
    "resume_length_words"
]

categorical_features = [
    "education_level",
    "university_tier",
    "company_type"
]


# =========================================================
# 7. PREPROCESSOR
# =========================================================

numeric_pipeline = Pipeline(
    steps=[
        (
            "imputer",
            SimpleImputer(strategy="median")
        ),
        (
            "scaler",
            StandardScaler()
        )
    ]
)


categorical_pipeline = Pipeline(
    steps=[
        (
            "imputer",
            SimpleImputer(strategy="most_frequent")
        ),
        (
            "encoder",
            OneHotEncoder(
                handle_unknown="ignore"
            )
        )
    ]
)


preprocessor = ColumnTransformer(
    transformers=[
        (
            "num",
            numeric_pipeline,
            numeric_features
        ),
        (
            "cat",
            categorical_pipeline,
            categorical_features
        )
    ]
)


# =========================================================
# 8. MODELS
# =========================================================

models = {

    "Logistic Regression":
        LogisticRegression(
            max_iter=1000,
            random_state=SEED
        ),

    "Random Forest":
        RandomForestClassifier(
            n_estimators=100,
            random_state=SEED,
            n_jobs=-1
        ),

    "Gradient Boosting":
        GradientBoostingClassifier(
            random_state=SEED
        ),

    "XGBoost":
        XGBClassifier(
            n_estimators=100,
            max_depth=5,
            learning_rate=0.1,
            random_state=SEED,
            eval_metric="logloss",
            n_jobs=-1
        )
}


# =========================================================
# 9. TRAIN MODELS
# =========================================================

results = []
trained_models = {}


for model_name, classifier in models.items():

    print("\n" + "-" * 50)
    print("Training:", model_name)

    model = Pipeline(
        steps=[
            (
                "preprocessor",
                preprocessor
            ),
            (
                "classifier",
                classifier
            )
        ]
    )

    model.fit(
        X_train,
        y_train
    )

    probabilities = model.predict_proba(
        X_test
    )[:, 1]

    roc_auc = roc_auc_score(
        y_test,
        probabilities
    )

    print(
        "ROC-AUC:",
        round(roc_auc, 4)
    )

    results.append({
        "Model": model_name,
        "ROC-AUC": roc_auc
    })

    trained_models[model_name] = model


# =========================================================
# 10. RESULTS
# =========================================================

results_df = pd.DataFrame(
    results
).sort_values(
    by="ROC-AUC",
    ascending=False
).reset_index(
    drop=True
)

print("\n" + "=" * 60)
print("MODEL COMPARISON")
print("=" * 60)

print(
    results_df.to_string(
        index=False
    )
)


# =========================================================
# 11. BEST MODEL
# =========================================================

best_model_name = results_df.loc[
    0,
    "Model"
]

best_model = trained_models[
    best_model_name
]

best_score = results_df.loc[
    0,
    "ROC-AUC"
]


print("\n" + "=" * 60)
print("BEST MODEL")
print("=" * 60)

print(
    "Best Model:",
    best_model_name
)

print(
    "Best ROC-AUC:",
    round(
        best_score,
        4
    )
)


# =========================================================
# 12. SAVE FINAL MODEL
# =========================================================

model_path = os.path.join(
    os.path.dirname(
        os.path.abspath(__file__)
    ),
    "ats_final_model.joblib"
)


joblib.dump(
    best_model,
    model_path
)


print("\nFinal model saved successfully.")
print(
    "File:",
    model_path
)


# =========================================================
# 13. SAVE FEATURE LIST
# =========================================================

feature_path = os.path.join(
    os.path.dirname(
        os.path.abspath(__file__)
    ),
    "ats_feature_list.joblib"
)

joblib.dump(
    features,
    feature_path
)


# =========================================================
# 14. SAVE MODEL INFORMATION
# =========================================================

model_info = {

    "best_model": best_model_name,

    "roc_auc": float(
        best_score
    ),

    "features": features,

    "target": target

}


info_path = os.path.join(
    os.path.dirname(
        os.path.abspath(__file__)
    ),
    "ats_model_info.joblib"
)


joblib.dump(
    model_info,
    info_path
)


print("Feature list saved.")
print("Model information saved.")


# =========================================================
# COMPLETE
# =========================================================

print("\n" + "=" * 60)
print("ML TRAINING COMPLETED SUCCESSFULLY")
print("=" * 60)