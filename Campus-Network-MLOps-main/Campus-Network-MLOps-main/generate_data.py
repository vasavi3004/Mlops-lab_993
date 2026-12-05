
import numpy as np
import pandas as pd
import os

# Create data folder
os.makedirs("data", exist_ok=True)

# Reproducible random values
np.random.seed(42)

# Congestion threshold
THRESHOLD = 80


def generate_network_data(n, exam=False):

    # Number of connected users
    if exam:
        users = np.random.randint(300, 701, n)
    else:
        users = np.random.randint(80, 251, n)

    # Total bandwidth capacity
    capacity = np.random.choice(
        [500, 1000, 1500], n
    )

    # Application usage percentages
    video_usage = np.random.uniform(
        25, 70, n
    ) if exam else np.random.uniform(10, 45, n)

    download_usage = np.random.uniform(10, 40, n)

    # Current bandwidth usage
    current_usage = (
        users * np.random.uniform(0.5, 1.5, n)
        + video_usage * 3
        + download_usage * 2
    )

    current_usage = np.minimum(
        current_usage, capacity * 0.95
    )

    # Scheduled activity known before prediction
    scheduled_exam = np.ones(n) if exam else np.zeros(n)

    scheduled_users = (
        users * np.random.uniform(1.1, 1.4, n)
        if exam
        else users * np.random.uniform(0.9, 1.1, n)
    )

    # Estimate next-hour network usage
    future_usage = (
        current_usage
        + scheduled_users * 0.45
        + video_usage * 1.5
        + download_usage * 0.8
        + scheduled_exam * 70
        + np.random.normal(0, capacity * 0.04, n)
    )

    # Next-hour utilization percentage
    future_utilization = (
        future_usage / capacity
    ) * 100

    # Target: 1 = Congested, 0 = Normal
    congestion = (
        future_utilization >= THRESHOLD
    ).astype(int)

    # Create DataFrame
    df = pd.DataFrame({
        "connected_users": users,
        "bandwidth_capacity": capacity,
        "current_bandwidth_usage": current_usage.round(2),
        "video_usage_pct": video_usage.round(2),
        "download_usage_pct": download_usage.round(2),
        "scheduled_exam": scheduled_exam.astype(int),
        "scheduled_users": scheduled_users.round(2),
        "congestion": congestion
    })

    return df


# --------------------------------
# V1: Regular network conditions
# --------------------------------

v1 = generate_network_data(300, exam=False)

v1.to_csv("data/network_v1.csv", index=False)


# --------------------------------
# V2: Add examination conditions
# --------------------------------

exam_data = generate_network_data(150, exam=True)

v2 = pd.concat(
    [v1, exam_data],
    ignore_index=True
)

v2.to_csv("data/network_v2.csv", index=False)

exam_data.to_csv(
    "data/exam_data_v2.csv", index=False
)


# --------------------------------
# Dataset information
# --------------------------------

print("\n===== DATASET GENERATION =====")

print("\nV1 Dataset Shape:", v1.shape)
print("V2 Dataset Shape:", v2.shape)

print("\nV1 Congestion Distribution:")
print(v1["congestion"].value_counts())

print("\nV2 Congestion Distribution:")
print(v2["congestion"].value_counts())

print("\nV1 Preview:")
print(v1.head())

print("\nV2 Preview:")
print(v2.head())

print("\n===== DATA VERSIONING =====")
print("V1: 300 Regular network records")
print("V2: 450 records (300 Regular + 150 Exam)")
print("Congestion Threshold:", THRESHOLD, "%")

print("\nDataset files saved successfully!")
