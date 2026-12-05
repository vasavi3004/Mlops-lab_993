
import subprocess
import sys
from prefect import flow, task


# =====================================
# TASK 1: DATA PREPROCESSING
# =====================================

@task(name="Data Preprocessing")
def run_preprocessing():

    print("Starting data preprocessing...")

    subprocess.run(
        [sys.executable, "preprocessing.py"],
        check=True
    )

    print("Preprocessing completed successfully!")


# =====================================
# TASK 2: MODEL TRAINING
# =====================================

@task(name="Model Training and Registration")
def run_training():

    print("Starting model training...")

    subprocess.run(
        [sys.executable, "train.py"],
        check=True
    )

    print("Model training and MLflow registration completed!")


# =====================================
# TASK 3: MODEL EVALUATION
# =====================================

@task(name="Model Evaluation")
def run_evaluation():

    print("Starting model evaluation...")

    subprocess.run(
        [sys.executable, "evaluate.py"],
        check=True
    )

    print("Model evaluation completed!")


# =====================================
# MAIN PREFECT FLOW
# =====================================

@flow(name="Campus Network MLOps Workflow")
def campus_network_mlops():

    print("\n===== CAMPUS NETWORK MLOPS STARTED =====")

    run_preprocessing()

    run_training()

    run_evaluation()

    print("\n===== MLOPS WORKFLOW COMPLETED =====")


# =====================================
# EXECUTION
# =====================================

if __name__ == "__main__":

    campus_network_mlops()
