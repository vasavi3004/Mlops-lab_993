import mlflow
import mlflow.sklearn
import joblib

mlflow.set_tracking_uri("sqlite:///mlflow.db")

mlflow.set_experiment("Campus_Network_Congestion")

retrained = joblib.load("models/retrained_v2.pkl")

with mlflow.start_run(run_name="Retrained_V2"):

    mlflow.log_param("dataset_version", "V2")
    mlflow.log_param("algorithm", "Random Forest")

    mlflow.sklearn.log_model(
        sk_model=retrained,
        name="retrained_model",
        registered_model_name="Campus_Network_Model",
        skops_trusted_types=[
            "numpy.dtype",
            "sklearn.tree._tree.Tree"
        ]
    )

print("Random Forest V2 registered successfully!")