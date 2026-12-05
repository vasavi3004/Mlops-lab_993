
import os
import pandas as pd
import joblib
import mlflow
import mlflow.sklearn

from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix
)

# =====================================
# 1. SETUP
# =====================================

os.makedirs("models", exist_ok=True)

FEATURES = [
    "connected_users",
    "bandwidth_capacity",
    "current_bandwidth_usage",
    "video_usage_pct",
    "download_usage_pct",
    "scheduled_exam",
    "scheduled_users",
    "current_utilization",
    "users_per_100mbps"
]

TARGET = "congestion"

# =====================================
# 2. LOAD FEATURE DATA
# =====================================

v1 = pd.read_csv("features/features_v1.csv")
v2 = pd.read_csv("features/features_v2.csv")

regular = v1.copy()

exam = v2[
    v2["scheduled_exam"] == 1
].copy()

print("Regular records:", regular.shape)
print("Exam records:", exam.shape)


# =====================================
# 3. VALIDATION SPLIT
# =====================================

def split_validation(df):
    return train_test_split(
        df,
        test_size=0.20,
        random_state=42,
        stratify=df[TARGET]
    )


regular_train, regular_val = split_validation(regular)
exam_train, exam_val = split_validation(exam)

validation = pd.concat(
    [regular_val, exam_val],
    ignore_index=True
)

X_val = validation[FEATURES]
y_val = validation[TARGET]


# =====================================
# 4. LOGISTIC REGRESSION - V1
# =====================================

baseline = Pipeline([
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler()),
    ("classifier", LogisticRegression(max_iter=1000))
])

baseline.fit(
    regular_train[FEATURES],
    regular_train[TARGET]
)

print("\nLogistic Regression training completed")


# =====================================
# 5. RANDOM FOREST - V2
# =====================================

v2_training = pd.concat(
    [regular_train, exam_train],
    ignore_index=True
)

retrained = Pipeline([
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler()),
    ("classifier", RandomForestClassifier(
        n_estimators=150,
        max_depth=10,
        random_state=42,
        class_weight="balanced"
    ))
])

retrained.fit(
    v2_training[FEATURES],
    v2_training[TARGET]
)

print("Random Forest training completed")


# =====================================
# 6. VALIDATION EVALUATION
# =====================================

def evaluate_model(model, X, y, name):

    predictions = model.predict(X)

    accuracy = accuracy_score(y, predictions)
    precision = precision_score(
        y, predictions, zero_division=0
    )
    recall = recall_score(
        y, predictions, zero_division=0
    )
    f1 = f1_score(
        y, predictions, zero_division=0
    )

    cm = confusion_matrix(
        y, predictions, labels=[0, 1]
    )

    print("\nModel:", name)
    print("Accuracy:", round(accuracy, 4))
    print("Precision:", round(precision, 4))
    print("Recall:", round(recall, 4))
    print("F1 Score:", round(f1, 4))
    print("Confusion Matrix:\n", cm)

    return {
        "accuracy": accuracy,
        "precision": precision,
        "recall": recall,
        "f1": f1
    }


print("\n===== VALIDATION RESULTS =====")

baseline_metrics = evaluate_model(
    baseline, X_val, y_val,
    "Logistic Regression V1"
)

retrained_metrics = evaluate_model(
    retrained, X_val, y_val,
    "Random Forest V2"
)

# =====================================
# 7. SELECT MODEL USING VALIDATION F1
# =====================================

if retrained_metrics["f1"] > baseline_metrics["f1"]:
    selected_model = retrained
    selected_name = "Random Forest V2"
else:
    selected_model = baseline
    selected_name = "Logistic Regression V1"

print("\nSelected Production Model:", selected_name)

# Save artifacts
joblib.dump(baseline, "models/baseline_v1.pkl")
joblib.dump(retrained, "models/retrained_v2.pkl")
joblib.dump(selected_model, "models/network_model.pkl")


# =====================================
# 8. MLFLOW CONFIGURATION
# =====================================

mlflow.set_tracking_uri("sqlite:///mlflow.db")

mlflow.set_experiment("Campus_Network_Congestion")


# =====================================
# 9. REGISTER LOGISTIC REGRESSION V1
# =====================================

with mlflow.start_run(run_name="Baseline_V1"):

    mlflow.log_param("dataset_version", "V1")
    mlflow.log_param("algorithm", "Logistic Regression")

    mlflow.log_metrics({
        "validation_accuracy": baseline_metrics["accuracy"],
        "validation_precision": baseline_metrics["precision"],
        "validation_recall": baseline_metrics["recall"],
        "validation_f1": baseline_metrics["f1"]
    })

    mlflow.sklearn.log_model(
        sk_model=baseline,
        name="baseline_model",
        registered_model_name="Campus_Network_Model",
        skops_trusted_types=["numpy.dtype"]
    )

print("Baseline V1 registered successfully!")


# =====================================
# 10. REGISTER RANDOM FOREST V2
# =====================================

with mlflow.start_run(run_name="Retrained_V2"):

    mlflow.log_param("dataset_version", "V2")
    mlflow.log_param("algorithm", "Random Forest")

    mlflow.log_metrics({
        "validation_accuracy": retrained_metrics["accuracy"],
        "validation_precision": retrained_metrics["precision"],
        "validation_recall": retrained_metrics["recall"],
        "validation_f1": retrained_metrics["f1"]
    })

    mlflow.sklearn.log_model(
        sk_model=retrained,
        name="retrained_model",
        registered_model_name="Campus_Network_Model",
        skops_trusted_types=[
            "numpy.dtype",
            "sklearn.tree._tree.Tree"
        ]
    )

print("Retrained V2 registered successfully!")


# =====================================
# 11. FINAL RESULT
# =====================================

print("\n===== MLFLOW REGISTRY =====")
print("Baseline V1 registered")
print("Random Forest V2 registered")

print("\n===== MODEL FILES =====")
print("baseline_v1.pkl saved")
print("retrained_v2.pkl saved")
print("network_model.pkl saved")

print("\nSelected Production Model:", selected_name)

print("\nTRAINING AND REGISTRATION COMPLETED!")
