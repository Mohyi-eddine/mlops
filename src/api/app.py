import json
import os
from typing import List

import mlflow
import mlflow.sklearn
import numpy as np
from fastapi import FastAPI
from pydantic import BaseModel

app = FastAPI(title="Fraud Detection API", version="1.0")
DEFAULT_SELECTION_CONFIG_PATH = os.path.join("configs", "eval_selection.json")


class PredictRequest(BaseModel):
    # one row = one transaction => 30 features
    features: List[float]


class PredictResponse(BaseModel):
    proba_fraud: float
    prediction: int  # 1 = fraud, 0 = normal


def get_model_uri() -> str:
    """
    1) If MODEL_URI is provided => use it
    2) Else if MODEL_NAME + MODEL_ALIAS are provided => use Model Registry alias URI
    3) Else => use latest run model in MLflow experiment
    """
    explicit = os.getenv("MODEL_URI")
    if explicit:
        return explicit

    model_name = os.getenv("MODEL_NAME")
    model_alias = os.getenv("MODEL_ALIAS")
    if model_name and model_alias:
        return f"models:/{model_name}@{model_alias}"

    tracking_uri = os.getenv("MLFLOW_TRACKING_URI", "http://127.0.0.1:5000")
    mlflow.set_tracking_uri(tracking_uri)

    exp_name = os.getenv("MLFLOW_EXPERIMENT_NAME", "fraud-detection-mlops")
    client = mlflow.tracking.MlflowClient()

    exp = client.get_experiment_by_name(exp_name)
    if exp is None:
        raise RuntimeError(f"MLflow experiment not found: {exp_name}")

    runs = client.search_runs(
        experiment_ids=[exp.experiment_id],
        order_by=["attributes.start_time DESC"],
        max_results=1,
    )
    if not runs:
        raise RuntimeError("No MLflow run found to load a model.")

    run_id = runs[0].info.run_id
    return f"runs:/{run_id}/model"


MODEL = None
DECISION_THRESHOLD = 0.5


def get_decision_threshold() -> float:
    explicit = os.getenv("THRESHOLD")
    if explicit is not None:
        return float(explicit)

    selection_path = os.getenv("SELECTION_CONFIG_PATH", DEFAULT_SELECTION_CONFIG_PATH)
    if os.path.exists(selection_path):
        try:
            with open(selection_path, "r", encoding="utf-8") as f:
                cfg = json.load(f)
            if isinstance(cfg, dict) and "selected_threshold" in cfg:
                return float(cfg["selected_threshold"])
        except Exception as exc:
            print(
                f"[WARN] Could not read selected_threshold from {selection_path}: {exc}. "
                "Fallback to 0.5."
            )

    return 0.5


@app.on_event("startup")
def load_model():
    global MODEL
    global DECISION_THRESHOLD
    tracking_uri = os.getenv("MLFLOW_TRACKING_URI", "http://127.0.0.1:5000")
    mlflow.set_tracking_uri(tracking_uri)

    model_uri = get_model_uri()
    MODEL = mlflow.sklearn.load_model(model_uri)
    DECISION_THRESHOLD = get_decision_threshold()
    print(f"Model loaded from: {model_uri}")
    print(f"Decision threshold: {DECISION_THRESHOLD}")


@app.get("/health")
def health():
    return {
        "status": "ok",
        "model_loaded": MODEL is not None,
        "decision_threshold": DECISION_THRESHOLD,
    }


@app.post("/predict", response_model=PredictResponse)
def predict(payload: PredictRequest):
    if MODEL is None:
        raise RuntimeError("Model not loaded.")

    x = np.array(payload.features, dtype=float).reshape(1, -1)
    proba = float(MODEL.predict_proba(x)[0, 1])
    pred = int(proba >= DECISION_THRESHOLD)
    return PredictResponse(proba_fraud=proba, prediction=pred)
