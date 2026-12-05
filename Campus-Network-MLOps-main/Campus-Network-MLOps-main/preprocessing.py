
import pandas as pd
import os

from sklearn.model_selection import train_test_split

# Create required folders
os.makedirs("data", exist_ok=True)
os.makedirs("features", exist_ok=True)


# --------------------------------
# 1. Load dataset versions
# --------------------------------

v1 = pd.read_csv("data/network_v1.csv")
exam = pd.read_csv("data/exam_data_v2.csv")

print("V1 Dataset:", v1.shape)
print("Exam Dataset:", exam.shape)


# --------------------------------
# 2. Split regular network data
# --------------------------------

v1_train, regular_test = train_test_split(
    v1,
    test_size=0.20,
    random_state=42,
    stratify=v1["congestion"]
)


# --------------------------------
# 3. Split examination data
# --------------------------------

exam_train, exam_test = train_test_split(
    exam,
    test_size=0.20,
    random_state=42,
    stratify=exam["congestion"]
)


# --------------------------------
# 4. Create V2 training dataset
# --------------------------------

v2_train = pd.concat(
    [v1_train, exam_train],
    ignore_index=True
)


# --------------------------------
# 5. Create common held-out data
# --------------------------------

regular_test = regular_test.copy()
exam_test = exam_test.copy()

regular_test["network_condition"] = "Regular"
exam_test["network_condition"] = "Examination"

heldout = pd.concat(
    [regular_test, exam_test],
    ignore_index=True
)


# --------------------------------
# 6. Save dataset splits
# --------------------------------

v1_train.to_csv("data/train_v1.csv", index=False)

v2_train.to_csv("data/train_v2.csv", index=False)

regular_test.to_csv("data/test_regular.csv", index=False)

exam_test.to_csv("data/test_exam.csv", index=False)

heldout.to_csv("data/heldout.csv", index=False)


# --------------------------------
# 7. Feature Engineering
# --------------------------------

def create_features(df):

    df = df.copy()

    # Feature 1: Current bandwidth utilization
    df["current_utilization"] = (
        df["current_bandwidth_usage"]
        / df["bandwidth_capacity"]
    ) * 100

    # Feature 2: Users per 100 Mbps
    df["users_per_100mbps"] = (
        df["connected_users"]
        / df["bandwidth_capacity"]
    ) * 100

    return df


# --------------------------------
# 8. Generate reusable features
# --------------------------------

v1_features = create_features(v1_train)

v2_features = create_features(v2_train)

regular_features = create_features(regular_test)

exam_features = create_features(exam_test)

heldout_features = create_features(heldout)


# --------------------------------
# 9. Store Feature Files
# --------------------------------

v1_features.to_csv(
    "features/features_v1.csv", index=False
)

v2_features.to_csv(
    "features/features_v2.csv", index=False
)

regular_features.to_csv(
    "features/features_regular_test.csv", index=False
)

exam_features.to_csv(
    "features/features_exam_test.csv", index=False
)

heldout_features.to_csv(
    "features/heldout_features.csv", index=False
)


# --------------------------------
# 10. Display Results
# --------------------------------

print("\n===== DATA SPLITTING RESULTS =====")

print("V1 Training:", v1_train.shape)
print("Exam Training:", exam_train.shape)
print("V2 Training:", v2_train.shape)

print("Regular Testing:", regular_test.shape)
print("Exam Testing:", exam_test.shape)

print("Common Heldout:", heldout.shape)

print("\n===== FEATURE ENGINEERING =====")

print("Feature 1: current_utilization")
print("Feature 2: users_per_100mbps")

print("\nFeature Store V1:", v1_features.shape)
print("Feature Store V2:", v2_features.shape)

print("\n===== FEATURE REUSE =====")

reused_features = pd.read_csv(
    "features/features_v2.csv"
)

print(reused_features.head())

print("\nData preprocessing completed successfully!")
