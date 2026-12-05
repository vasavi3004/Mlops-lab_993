
import pandas as pd
import joblib
import os

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report
)

# =====================================
# 1. LOAD TRAINED MODELS
# =====================================

baseline = joblib.load("models/baseline_v1.pkl")

retrained = joblib.load("models/retrained_v2.pkl")

print("Both models loaded successfully!")


# =====================================
# 2. LOAD COMMON HELD-OUT DATA
# =====================================

test_data = pd.read_csv(
    "features/heldout_features.csv"
)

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

X_test = test_data[FEATURES]
y_test = test_data[TARGET]


# =====================================
# 3. EVALUATION FUNCTION
# =====================================

results = []


def evaluate(model, X, y, model_name, condition):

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

    print("\nModel:", model_name)
    print("Condition:", condition)

    print("Accuracy:", round(accuracy, 4))
    print("Precision:", round(precision, 4))
    print("Recall:", round(recall, 4))
    print("F1 Score:", round(f1, 4))

    print("Confusion Matrix:")
    print(cm)

    results.append({
        "Model": model_name,
        "Condition": condition,
        "Accuracy": accuracy,
        "Precision": precision,
        "Recall": recall,
        "F1_Score": f1
    })


# =====================================
# 4. OVERALL HELD-OUT EVALUATION
# =====================================

print("\n===== OVERALL HELD-OUT RESULTS =====")

evaluate(
    baseline,
    X_test,
    y_test,
    "Logistic Regression V1",
    "Overall"
)

evaluate(
    retrained,
    X_test,
    y_test,
    "Random Forest V2",
    "Overall"
)


# =====================================
# 5. REGULAR NETWORK EVALUATION
# =====================================

regular = test_data[
    test_data["network_condition"] == "Regular"
]

print("\n===== REGULAR NETWORK RESULTS =====")

evaluate(
    baseline,
    regular[FEATURES],
    regular[TARGET],
    "Logistic Regression V1",
    "Regular"
)

evaluate(
    retrained,
    regular[FEATURES],
    regular[TARGET],
    "Random Forest V2",
    "Regular"
)


# =====================================
# 6. EXAMINATION NETWORK EVALUATION
# =====================================

exam = test_data[
    test_data["network_condition"] == "Examination"
]

print("\n===== ONLINE EXAMINATION RESULTS =====")

evaluate(
    baseline,
    exam[FEATURES],
    exam[TARGET],
    "Logistic Regression V1",
    "Examination"
)

evaluate(
    retrained,
    exam[FEATURES],
    exam[TARGET],
    "Random Forest V2",
    "Examination"
)


# =====================================
# 7. SAVE COMPARISON RESULTS
# =====================================

os.makedirs("reports", exist_ok=True)

results_df = pd.DataFrame(results)

results_df.to_csv(
    "reports/model_comparison.csv",
    index=False
)

print("\n===== FINAL MODEL COMPARISON =====")

print(results_df.to_string(index=False))

print("\nResults saved in reports/model_comparison.csv")

print("\nMODEL EVALUATION COMPLETED SUCCESSFULLY!")
