
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
import joblib
import pandas as pd

app = FastAPI(
    title="Campus Network Congestion Prediction API",
    description="Predict next-hour campus network congestion",
    version="1.0"
)

model = joblib.load("models/network_model.pkl")


class NetworkInput(BaseModel):
    connected_users: int = Field(ge=0)
    bandwidth_capacity: float = Field(gt=0)
    current_bandwidth_usage: float = Field(ge=0)
    video_usage_pct: float = Field(ge=0, le=100)
    download_usage_pct: float = Field(ge=0, le=100)
    scheduled_exam: int = Field(ge=0, le=1)
    scheduled_users: int = Field(ge=0)


@app.get("/health")
def health():
    return {"status": "healthy", "model_loaded": True}


@app.post("/predict")
def predict(data: NetworkInput):

    if data.current_bandwidth_usage > data.bandwidth_capacity:
        raise HTTPException(
            status_code=400,
            detail="Bandwidth usage cannot exceed capacity"
        )

    current_utilization = (
        data.current_bandwidth_usage /
        data.bandwidth_capacity
    ) * 100

    users_per_100mbps = (
        data.connected_users /
        data.bandwidth_capacity
    ) * 100

    input_data = pd.DataFrame([{
        "connected_users": data.connected_users,
        "bandwidth_capacity": data.bandwidth_capacity,
        "current_bandwidth_usage": data.current_bandwidth_usage,
        "video_usage_pct": data.video_usage_pct,
        "download_usage_pct": data.download_usage_pct,
        "scheduled_exam": data.scheduled_exam,
        "scheduled_users": data.scheduled_users,
        "current_utilization": current_utilization,
        "users_per_100mbps": users_per_100mbps
    }])

    prediction = int(model.predict(input_data)[0])

    return {
        "prediction": "Congested" if prediction == 1 else "Normal",
        "congestion_status": prediction
    }
