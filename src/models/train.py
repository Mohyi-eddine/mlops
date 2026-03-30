import argparse
import copy
import json
import os
from typing import Any

import mlflow
import mlflow.sklearn
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import MinMaxScaler, RobustScaler, StandardScaler

try:
    from imblearn.over_sampling import SMOTE
    from imblearn.pipeline import Pipeline as ImbPipeline
except Exception:
    SMOTE = None
    ImbPipeline = None

DATA_PATH = os.path.join("data", "raw", "creditcard.csv")
TRAIN_CONFIG_PATH = os.path.join("configs", "train_config.json")
TRAIN_SELECTION_PATH = os.path.join("configs", "train_selection.json")
DATA_FINGERPRINT_PATH = os.path.join("configs", "data_fingerprint.txt")
DEFAULT_METRICS_THRESHOLD = 0.5


def parse_args():
    parser = argparse.ArgumentParser(
        description="Train fraud models from config and select best on validation."
    )
    parser.add_argument("--data-path", default=DATA_PATH, help="Path to creditcard.csv")
    parser.add_argument(
        "--config-path",
        default=TRAIN_CONFIG_PATH,
        help="Path to training config JSON",
    )
    parser.add_argument(
        "--tracking-uri",
        default=os.getenv("MLFLOW_TRACKING_URI"),
        help="MLflow tracking URI (defaults to env or local sqlite fallback)",
    )
    parser.add_argument(
        "--experiment-name",
        default=os.getenv("MLFLOW_EXPERIMENT_NAME"),
        help="MLflow experiment name (overrides config)",
    )
    parser.add_argument(
        "--metrics-threshold",
        type=float,
        default=DEFAULT_METRICS_THRESHOLD,
        help="Threshold used to compute train/val/test precision/recall/f1 metrics",
    )
    return parser.parse_args()


def choose_tracking_uri(cli_value: str | None) -> str:
    if cli_value:
        return cli_value
    local_db = os.path.join("mlruns", "mlflow.db")
    if os.path.exists(local_db):
        return f"sqlite:///{local_db.replace(os.sep, '/')}"
    return "http://127.0.0.1:5000"


def load_data(path: str) -> pd.DataFrame:
    if not os.path.exists(path):
        raise FileNotFoundError(f"Dataset not found: {path}")
    return pd.read_csv(path)


def load_json_config(path: str) -> dict[str, Any]:
    if not os.path.exists(path):
        raise FileNotFoundError(f"Config not found: {path}")
    with open(path, "r", encoding="utf-8") as f:
        payload = json.load(f)
    if not isinstance(payload, dict):
        raise ValueError(f"Expected a JSON object in: {path}")
    return payload


def load_train_config(path: str) -> dict[str, Any]:
    cfg = load_json_config(path)
    candidates = cfg.get("candidates", [])
    if not isinstance(candidates, list) or not candidates:
        raise ValueError("Training config must define a non-empty 'candidates' list.")
    return cfg


def load_data_fingerprint(path: str) -> dict[str, str]:
    if not os.path.exists(path):
        return {}
    payload: dict[str, str] = {}
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            if "=" not in line:
                continue
            key, value = line.strip().split("=", 1)
            payload[key] = value
    return payload


def set_run_tags(tags: dict[str, Any]):
    for key, value in tags.items():
        if value is None:
            continue
        mlflow.set_tag(key, str(value))


def split_data(df: pd.DataFrame, split_cfg: dict[str, Any]):
    test_size = float(split_cfg.get("test_size", 0.2))
    validation_size = float(split_cfg.get("validation_size", 0.2))
    random_state = int(split_cfg.get("random_state", 42))

    x = df.drop("Class", axis=1)
    y = df["Class"]

    x_dev, x_test, y_dev, y_test = train_test_split(
        x, y, test_size=test_size, random_state=random_state, stratify=y
    )
    x_train, x_val, y_train, y_val = train_test_split(
        x_dev,
        y_dev,
        test_size=validation_size,
        random_state=random_state,
        stratify=y_dev,
    )
    return x_train, x_val, x_dev, x_test, y_train, y_val, y_dev, y_test


def build_estimator(
    model_type: str,
    normalization: str,
    params: dict[str, Any],
    use_smote: bool = False,
    smote_params: dict[str, Any] | None = None,
):
    if model_type == "logistic_regression":
        model = LogisticRegression(**params)
    elif model_type == "random_forest":
        model = RandomForestClassifier(**params)
    elif model_type == "hist_gradient_boosting":
        model = HistGradientBoostingClassifier(**params)
    else:
        raise ValueError(f"Unsupported model_type: {model_type}")

    if normalization == "standard":
        preprocess = StandardScaler()
    elif normalization == "minmax":
        preprocess = MinMaxScaler()
    elif normalization == "robust":
        preprocess = RobustScaler()
    elif normalization == "none":
        preprocess = "passthrough"
    else:
        raise ValueError(f"Unsupported normalization: {normalization}")

    steps = [("preprocess", preprocess)]
    if use_smote:
        if ImbPipeline is None or SMOTE is None:
            raise RuntimeError("SMOTE requested but imbalanced-learn is not available.")
        steps.append(("smote", SMOTE(**(smote_params or {}))))
    steps.append(("model", model))

    return ImbPipeline(steps) if use_smote else Pipeline(steps)


def compute_metrics(model, x, y, threshold: float = 0.5) -> dict[str, float]:
    y_proba = model.predict_proba(x)[:, 1]
    y_pred = (y_proba >= threshold).astype(int)
    return {
        "roc_auc": float(roc_auc_score(y, y_proba)),
        "pr_auc": float(average_precision_score(y, y_proba)),
        "precision": float(precision_score(y, y_pred, zero_division=0)),
        "recall": float(recall_score(y, y_pred, zero_division=0)),
        "f1": float(f1_score(y, y_pred, zero_division=0)),
    }


def flatten_candidate_params(candidate: dict[str, Any]) -> dict[str, Any]:
    flat = {
        "candidate_name": candidate["name"],
        "model_type": candidate["model_type"],
        "normalization": candidate.get("normalization", "none"),
        "use_smote": bool(candidate.get("use_smote", False)),
    }
    for key, value in candidate.get("params", {}).items():
        flat[f"model_{key}"] = value
    for key, value in candidate.get("smote_params", {}).items():
        flat[f"smote_{key}"] = value
    return flat


def write_json(path: str, payload: dict[str, Any]):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, ensure_ascii=False)


def main():
    args = parse_args()
    train_cfg = load_train_config(args.config_path)

    experiment_name = args.experiment_name or train_cfg.get(
        "experiment_name", "fraud-detection-mlops"
    )
    selection_metric = train_cfg.get("selection_metric", "pr_auc")
    if selection_metric not in {"roc_auc", "pr_auc", "precision", "recall", "f1"}:
        raise ValueError(f"Unsupported selection_metric: {selection_metric}")
    metrics_threshold = float(args.metrics_threshold)

    tracking_uri = choose_tracking_uri(args.tracking_uri)
    mlflow.set_tracking_uri(tracking_uri)
    mlflow.set_experiment(experiment_name)

    print("Loading data...")
    df = load_data(args.data_path)
    data_fingerprint = load_data_fingerprint(DATA_FINGERPRINT_PATH)

    split_cfg = train_cfg.get("split", {})
    x_train, x_val, x_dev, x_test, y_train, y_val, y_dev, y_test = split_data(df, split_cfg)

    best = None
    candidate_results = []

    print("Training candidate models...")
    for candidate in train_cfg["candidates"]:
        candidate_name = candidate["name"]
        model_type = candidate["model_type"]
        normalization = candidate.get("normalization", "none")
        params = candidate.get("params", {})
        use_smote = bool(candidate.get("use_smote", False))
        smote_params = candidate.get("smote_params", {})

        estimator = build_estimator(
            model_type,
            normalization,
            params,
            use_smote=use_smote,
            smote_params=smote_params,
        )

        with mlflow.start_run(run_name=f"candidate_{candidate_name}") as run:
            set_run_tags(
                {
                    "project": "fraud-detection",
                    "pipeline_stage": "training",
                    "run_type": "candidate",
                    "candidate_name": candidate_name,
                    "model_family": model_type,
                    "normalization": normalization,
                    "is_selected": "false",
                    "deployment_candidate": "false",
                    "data_path": args.data_path,
                    "data_fingerprint_sha256": data_fingerprint.get("sha256"),
                    "config_path": args.config_path,
                    "selection_metric": selection_metric,
                    "metrics_threshold": metrics_threshold,
                }
            )
            mlflow.log_params(flatten_candidate_params(candidate))
            mlflow.log_param("split_test_size", split_cfg.get("test_size", 0.2))
            mlflow.log_param("split_validation_size", split_cfg.get("validation_size", 0.2))
            mlflow.log_param("split_random_state", split_cfg.get("random_state", 42))
            mlflow.log_param("metrics_threshold", metrics_threshold)

            estimator.fit(x_train, y_train)
            train_metrics = compute_metrics(estimator, x_train, y_train, threshold=metrics_threshold)
            val_metrics = compute_metrics(estimator, x_val, y_val, threshold=metrics_threshold)

            for key, value in train_metrics.items():
                mlflow.log_metric(f"train_{key}", value)
            for key, value in val_metrics.items():
                mlflow.log_metric(f"val_{key}", value)

            mlflow.sklearn.log_model(estimator, "model", registered_model_name=None)

            row = {
                "candidate_name": candidate_name,
                "run_id": run.info.run_id,
                "selection_value": val_metrics[selection_metric],
                "val_metrics": val_metrics,
            }
            candidate_results.append(row)

            if best is None or row["selection_value"] > best["selection_value"]:
                best = {
                    "candidate": copy.deepcopy(candidate),
                    "run_id": run.info.run_id,
                    "selection_value": row["selection_value"],
                    "val_metrics": val_metrics,
                }

    if best is None:
        raise RuntimeError("No candidate was trained.")

    print(
        f"Best candidate: {best['candidate']['name']} "
        f"({selection_metric}={best['selection_value']:.4f} on validation)"
    )

    selected_candidate = best["candidate"]
    final_model = build_estimator(
        selected_candidate["model_type"],
        selected_candidate.get("normalization", "none"),
        selected_candidate.get("params", {}),
        use_smote=bool(selected_candidate.get("use_smote", False)),
        smote_params=selected_candidate.get("smote_params", {}),
    )

    print("Retraining selected model on train+val and logging final run...")
    with mlflow.start_run(run_name=f"selected_{selected_candidate['name']}") as run:
        set_run_tags(
            {
                "project": "fraud-detection",
                "pipeline_stage": "training",
                "run_type": "selected_final",
                "candidate_name": selected_candidate["name"],
                "model_family": selected_candidate["model_type"],
                "normalization": selected_candidate.get("normalization", "none"),
                "is_selected": "true",
                "deployment_candidate": "false",
                "deployment_candidate_reason": "pending_evaluation",
                "selected_from_candidate_run_id": best["run_id"],
                "data_path": args.data_path,
                "data_fingerprint_sha256": data_fingerprint.get("sha256"),
                "config_path": args.config_path,
                "selection_metric": selection_metric,
                "metrics_threshold": metrics_threshold,
            }
        )
        mlflow.log_params(flatten_candidate_params(selected_candidate))
        mlflow.log_param("selection_metric", selection_metric)
        mlflow.log_param("selected_from_candidate_run_id", best["run_id"])
        mlflow.log_param("split_test_size", split_cfg.get("test_size", 0.2))
        mlflow.log_param("split_validation_size", split_cfg.get("validation_size", 0.2))
        mlflow.log_param("split_random_state", split_cfg.get("random_state", 42))
        mlflow.log_param("metrics_threshold", metrics_threshold)

        final_model.fit(x_dev, y_dev)
        test_metrics = compute_metrics(final_model, x_test, y_test, threshold=metrics_threshold)
        for key, value in test_metrics.items():
            mlflow.log_metric(f"test_{key}", value)

        mlflow.sklearn.log_model(final_model, "model", registered_model_name=None)
        final_run_id = run.info.run_id

    client = mlflow.tracking.MlflowClient()
    client.set_tag(best["run_id"], "candidate_selected_for_retrain", "true")
    client.set_tag(final_run_id, "selected_candidate_source_run_id", best["run_id"])

    selection_payload = {
        "created_by": "src/models/train.py",
        "tracking_uri": tracking_uri,
        "experiment_name": experiment_name,
        "config_path": args.config_path,
        "data_path": args.data_path,
        "selection_metric": selection_metric,
        "metrics_threshold": metrics_threshold,
        "selected_candidate": selected_candidate,
        "selected_from_candidate_run_id": best["run_id"],
        "selected_final_run_id": final_run_id,
        "selected_validation_metrics": best["val_metrics"],
        "selected_test_metrics": test_metrics,
        "candidate_runs": candidate_results,
    }
    write_json(TRAIN_SELECTION_PATH, selection_payload)

    print("\nTraining complete")
    print(f"Tracking URI    : {tracking_uri}")
    print(f"Experiment      : {experiment_name}")
    print(f"Selected model  : {selected_candidate['name']}")
    print(f"Final run id    : {final_run_id}")
    print(f"Selection file  : {TRAIN_SELECTION_PATH}")
    print(
        "Test metrics    : roc_auc={roc_auc:.4f}, pr_auc={pr_auc:.4f}, "
        "precision={precision:.4f}, recall={recall:.4f}, f1={f1:.4f}".format(**test_metrics)
    )


if __name__ == "__main__":
    main()
