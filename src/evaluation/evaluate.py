import argparse
import csv
import json
import os
from datetime import datetime, timezone
from typing import Iterable

import mlflow
import mlflow.sklearn
import pandas as pd
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

DATA_PATH = os.path.join("data", "raw", "creditcard.csv")
DEFAULT_REPORTS_ROOT = os.path.join("reports", "evaluation")
DEFAULT_THRESHOLDS = [round(i / 100, 2) for i in range(1, 100)]
DEFAULT_EVALUATION_EXPERIMENT = "fraud-evaluation-experiments"
DEFAULT_TOP_K_VALUES = [100, 200, 300, 400, 500, 600, 1000, 2000, 5000]


def parse_args():
    parser = argparse.ArgumentParser(description="Evaluate latest MLflow fraud model.")
    parser.add_argument("--data-path", default=DATA_PATH, help="Path to creditcard.csv")
    parser.add_argument(
        "--tracking-uri",
        default=os.getenv("MLFLOW_TRACKING_URI"),
        help="MLflow tracking URI (defaults to env or local sqlite fallback)",
    )
    parser.add_argument(
        "--experiment-name",
        default=os.getenv("MLFLOW_EVALUATION_EXPERIMENT_NAME", DEFAULT_EVALUATION_EXPERIMENT),
        help="MLflow experiment name",
    )
    parser.add_argument(
        "--model-uri",
        default=os.getenv("MODEL_URI"),
        help="Explicit MLflow model URI (e.g. runs:/<run_id>/model)",
    )
    parser.add_argument(
        "--reports-root",
        default=DEFAULT_REPORTS_ROOT,
        help="Directory where evaluation outputs will be saved",
    )
    parser.add_argument(
        "--thresholds",
        nargs="*",
        type=float,
        default=DEFAULT_THRESHOLDS,
        help="Decision thresholds to evaluate",
    )
    parser.add_argument(
        "--primary-threshold",
        type=float,
        default=None,
        help="Threshold used for summary metrics and gates (overrides config/env)",
    )
    parser.add_argument(
        "--min-recall",
        type=float,
        default=None,
        help="Fail if recall at primary threshold is below this value",
    )
    parser.add_argument(
        "--min-precision",
        type=float,
        default=None,
        help="Fail if precision at primary threshold is below this value",
    )
    parser.add_argument(
        "--min-pr-auc",
        type=float,
        default=None,
        help="Fail if PR-AUC is below this value",
    )
    parser.add_argument(
        "--log-to-mlflow",
        action="store_true",
        help="Log evaluation metrics and artifacts to a new MLflow run",
    )
    parser.add_argument(
        "--selection-config",
        default=os.path.join("configs", "eval_selection.json"),
        help="Optional notebook-generated config (selected threshold, min recall target)",
    )
    parser.add_argument(
        "--top-k",
        type=int,
        default=None,
        help="Optional selected K for top-K policy",
    )
    parser.add_argument(
        "--top-k-values",
        nargs="*",
        type=int,
        default=DEFAULT_TOP_K_VALUES,
        help="K values used to build precision@K / recall@K curve",
    )
    parser.add_argument(
        "--evaluation-policy",
        default=None,
        help="Evaluation policy: threshold, top_k, or hybrid_top_k (default from config or threshold)",
    )
    parser.add_argument(
        "--min-score-floor",
        type=float,
        default=None,
        help="Optional score floor for top-K (ignore alerts below this score)",
    )
    parser.add_argument(
        "--cost-fn",
        type=float,
        default=None,
        help="Optional business cost for false negatives",
    )
    parser.add_argument(
        "--cost-fp",
        type=float,
        default=None,
        help="Optional business cost for false positives",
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


def split_data(df: pd.DataFrame):
    x = df.drop("Class", axis=1)
    y = df["Class"]

    # Keep test untouched for final reporting; use validation for threshold selection.
    x_train_val_raw, x_test_raw, y_train_val, y_test = train_test_split(
        x, y, test_size=0.2, random_state=42, stratify=y
    )
    x_train_raw, x_val_raw, y_train, y_val = train_test_split(
        x_train_val_raw,
        y_train_val,
        test_size=0.25,
        random_state=42,
        stratify=y_train_val,
    )

    scaler = StandardScaler()
    x_train_scaled = scaler.fit_transform(x_train_raw)
    x_val_scaled = scaler.transform(x_val_raw)
    x_test_scaled = scaler.transform(x_test_raw)
    return (
        x_train_raw,
        x_val_raw,
        x_test_raw,
        x_train_scaled,
        x_val_scaled,
        x_test_scaled,
        y_train,
        y_val,
        y_test,
        scaler,
    )


def get_latest_model_uri(experiment_name: str) -> str:
    client = mlflow.tracking.MlflowClient()
    exp = client.get_experiment_by_name(experiment_name)
    if exp is None:
        raise RuntimeError(f"MLflow experiment not found: {experiment_name}")

    runs = client.search_runs(
        experiment_ids=[exp.experiment_id],
        order_by=["attributes.start_time DESC"],
        max_results=1,
    )
    if not runs:
        raise RuntimeError(f"No MLflow runs found in experiment: {experiment_name}")
    return f"runs:/{runs[0].info.run_id}/model"


def resolve_run_id(model_uri: str) -> str | None:
    if model_uri.startswith("runs:/"):
        parts = model_uri.split("/")
        if len(parts) >= 2:
            return parts[1]
    return None


def infer_model_label_for_run_name(model_uri: str, source_run_id: str | None) -> str:
    if source_run_id:
        try:
            client = mlflow.tracking.MlflowClient()
            run = client.get_run(source_run_id)
            params = run.data.params
            tags = run.data.tags
            for key in ("candidate_name", "model_type", "model"):
                if params.get(key):
                    return str(params[key]).replace(" ", "-")
            if tags.get("mlflow.runName"):
                return str(tags["mlflow.runName"]).replace(" ", "-")
        except Exception:
            pass

    cleaned = model_uri.replace(":/", "_").replace("/", "_").replace("@", "_")
    return cleaned[:80]


def build_eval_run_name(model_uri: str, source_run_id: str | None) -> str:
    model_label = infer_model_label_for_run_name(model_uri, source_run_id)
    timestamp_iso = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    return f"eval_{model_label}_{timestamp_iso}"


def set_source_run_tags(
    source_run_id: str | None,
    summary_metrics: dict,
    primary_row: dict,
    gate_passed: bool,
    failed_checks: list[str],
    output_dir: str,
    model_uri: str,
    top_k_row: dict | None = None,
    threshold_selection_policy: str = "explicit_or_default",
):
    if not source_run_id:
        return
    client = mlflow.tracking.MlflowClient()
    roc_auc_val = float(summary_metrics.get("roc_auc_val", summary_metrics.get("roc_auc", 0.0)))
    pr_auc_val = float(summary_metrics.get("pr_auc_val", summary_metrics.get("pr_auc", 0.0)))
    roc_auc_test = float(summary_metrics.get("roc_auc_test", summary_metrics.get("roc_auc", 0.0)))
    pr_auc_test = float(summary_metrics.get("pr_auc_test", summary_metrics.get("pr_auc", 0.0)))
    tags: dict[str, str] = {
        "last_evaluation_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "last_eval_model_uri": model_uri,
        "last_eval_report_dir": output_dir,
        "last_eval_roc_auc_val": f"{roc_auc_val:.6f}",
        "last_eval_pr_auc_val": f"{pr_auc_val:.6f}",
        "last_eval_roc_auc_test": f"{roc_auc_test:.6f}",
        "last_eval_pr_auc_test": f"{pr_auc_test:.6f}",
        "last_eval_primary_threshold": f"{primary_row['threshold']:.6f}",
        "last_eval_primary_precision": f"{primary_row['precision']:.6f}",
        "last_eval_primary_recall": f"{primary_row['recall']:.6f}",
        "last_eval_primary_f1": f"{primary_row['f1']:.6f}",
        "last_eval_threshold_selection_policy": threshold_selection_policy,
        "last_eval_predicted_positives_at_0_5": str(
            int(summary_metrics.get("predicted_positives_val_at_0_5", 0))
        ),
        "last_eval_predicted_positives_at_primary_threshold": str(
            int(summary_metrics.get("predicted_positives_val_at_primary_threshold", 0))
        ),
        "last_eval_gate_passed": str(gate_passed).lower(),
        "deployment_candidate": str(gate_passed).lower(),
        "deployment_candidate_reason": (
            "evaluation_gates_passed"
            if gate_passed
            else "evaluation_gates_failed"
        ),
    }
    if failed_checks:
        tags["last_eval_failed_checks"] = " | ".join(failed_checks)
    if top_k_row is not None:
        tags["last_eval_top_k"] = str(top_k_row["k"])
        tags["last_eval_precision_at_k"] = f"{top_k_row['precision_at_k']:.6f}"
        tags["last_eval_capture_rate_at_k"] = f"{top_k_row['fraud_capture_rate']:.6f}"
    for key, value in tags.items():
        client.set_tag(source_run_id, key, value)


def load_model(model_uri: str):
    return mlflow.sklearn.load_model(model_uri)


def score_model(model, x_test_raw, x_test_scaled):
    x_for_inference = x_test_raw if isinstance(model, Pipeline) else x_test_scaled
    if not hasattr(model, "predict_proba"):
        raise RuntimeError("Loaded model does not implement predict_proba().")
    return model.predict_proba(x_for_inference)[:, 1]


def threshold_rows(
    y_true,
    y_proba,
    thresholds: Iterable[float],
    cost_fn: float | None = None,
    cost_fp: float | None = None,
):
    rows = []
    for t in thresholds:
        y_pred = (y_proba >= t).astype(int)
        tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
        row = {
            "threshold": float(t),
            "tn": int(tn),
            "fp": int(fp),
            "fn": int(fn),
            "tp": int(tp),
            "precision": float(precision_score(y_true, y_pred, zero_division=0)),
            "recall": float(recall_score(y_true, y_pred, zero_division=0)),
            "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        }
        if cost_fn is not None and cost_fp is not None:
            row["expected_loss"] = float(fn * cost_fn + fp * cost_fp)
        rows.append(row)
    return rows


def select_threshold_by_policy(
    rows: list[dict],
    min_recall: float | None,
    min_precision: float | None,
) -> tuple[float, str]:
    if not rows:
        raise ValueError("Cannot select threshold: no threshold rows computed.")

    if min_recall is not None:
        eligible = [
            row
            for row in rows
            if row["recall"] >= min_recall
            and (min_precision is None or row["precision"] >= min_precision)
        ]
        if not eligible:
            raise RuntimeError(
                "No threshold satisfies recall >= {r:.4f}{p_part}.".format(
                    r=min_recall,
                    p_part=(
                        f" and precision >= {min_precision:.4f}"
                        if min_precision is not None
                        else ""
                    ),
                )
            )
        chosen = max(eligible, key=lambda row: row["threshold"])
        if min_precision is not None:
            return (
                float(chosen["threshold"]),
                "highest_threshold_recall>=target_and_precision>=target",
            )
        return float(chosen["threshold"]), "highest_threshold_recall>=target"

    if min_precision is not None:
        eligible = [row for row in rows if row["precision"] >= min_precision]
        if not eligible:
            raise RuntimeError(
                f"No threshold satisfies precision >= {min_precision:.4f}."
            )
        chosen = max(eligible, key=lambda row: (row["recall"], row["threshold"]))
        return float(chosen["threshold"]), "highest_recall_precision>=target"

    raise ValueError("Threshold policy requested without recall or precision constraints.")


def top_k_metrics(
    y_true,
    y_proba,
    top_k: int,
    min_score_floor: float | None = None,
) -> dict:
    k = int(max(1, min(top_k, len(y_true))))
    ranked = pd.DataFrame({"y_true": y_true, "proba": y_proba}).sort_values(
        "proba", ascending=False
    )
    selected = ranked.head(k)
    if min_score_floor is not None:
        selected = selected[selected["proba"] >= float(min_score_floor)]

    alerts_count = int(len(selected))
    fraud_found = int(selected["y_true"].sum())
    precision_k = float(fraud_found / max(1, alerts_count))
    capture_rate = float(fraud_found / max(1, int(ranked["y_true"].sum())))
    return {
        "k": k,
        "alerts_count": alerts_count,
        "min_score_floor": min_score_floor,
        "frauds_captured": fraud_found,
        "precision_at_k": precision_k,
        "fraud_capture_rate": capture_rate,
    }


def top_k_curve_rows(
    y_true,
    y_proba,
    k_values: list[int],
    min_score_floor: float | None = None,
) -> list[dict]:
    rows: list[dict] = []
    for k in sorted({int(v) for v in k_values if int(v) > 0}):
        row = top_k_metrics(y_true, y_proba, k, min_score_floor=min_score_floor)
        rows.append(row)
    return rows


def write_json(path: str, payload: dict):
    directory = os.path.dirname(path)
    if directory:
        os.makedirs(directory, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, ensure_ascii=False)


def write_csv(path: str, rows: list[dict]):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    if not rows:
        return
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def build_eval_selection_payload(
    *,
    source_model_uri: str,
    source_run_id: str | None,
    evaluation_policy: str,
    threshold_selection_policy: str,
    primary_threshold: float,
    primary_row_val: dict,
    primary_row_test: dict,
    min_recall: float | None,
    min_precision: float | None,
    selected_k: int | None,
    min_score_floor: float | None,
    selected_top_k_val: dict | None,
    selected_top_k_test: dict | None,
    cost_fn: float | None,
    cost_fp: float | None,
) -> dict:
    payload = {
        "created_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "selection_policy": evaluation_policy,
        "source_model_uri": source_model_uri,
        "source_run_id": source_run_id,
        "selected_threshold": float(primary_threshold),
        "threshold_selection_policy": threshold_selection_policy,
        "threshold_constraints": {
            "min_recall": min_recall,
            "min_precision": min_precision,
        },
        "primary_threshold_metrics_val": primary_row_val,
        "primary_threshold_metrics_test": primary_row_test,
        "capacity_policy": {
            "k": selected_k,
            "min_score_floor": min_score_floor,
        },
        "cost_assumptions": {"cost_fn": cost_fn, "cost_fp": cost_fp},
    }
    if selected_top_k_val is not None:
        payload["selected_top_k_val"] = selected_top_k_val
    if selected_top_k_test is not None:
        payload["selected_top_k_test"] = selected_top_k_test
    return payload


def load_selection_config(path: str) -> dict:
    if not path or not os.path.exists(path):
        return {}
    try:
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
        if isinstance(data, dict):
            return data
        return {}
    except Exception as exc:
        print(f"[WARN] Could not read selection config '{path}': {exc}")
        return {}


def resolve_top_k(cli_top_k: int | None, selection_cfg: dict) -> int | None:
    if cli_top_k is not None:
        return int(cli_top_k)

    if "selected_k" in selection_cfg:
        return int(selection_cfg["selected_k"])

    cap_cfg = selection_cfg.get("capacity_policy", {})
    if isinstance(cap_cfg, dict) and "k" in cap_cfg:
        return int(cap_cfg["k"])

    # Backward compatibility with notebook export format:
    # "topk": [{"k": 100, ...}, ...]
    topk_cfg = selection_cfg.get("topk")
    if isinstance(topk_cfg, list):
        for row in topk_cfg:
            if isinstance(row, dict) and "k" in row:
                return int(row["k"])
    return None


def save_curves_csv(output_dir: str, y_true, y_proba):
    precisions, recalls, pr_thresholds = precision_recall_curve(y_true, y_proba)
    pr_rows = []
    for i, (p, r) in enumerate(zip(precisions, recalls)):
        threshold = None
        if i < len(pr_thresholds):
            threshold = float(pr_thresholds[i])
        pr_rows.append(
            {
                "index": i,
                "threshold": threshold,
                "precision": float(p),
                "recall": float(r),
            }
        )
    write_csv(os.path.join(output_dir, "pr_curve.csv"), pr_rows)

    fpr, tpr, roc_thresholds = roc_curve(y_true, y_proba)
    roc_rows = [
        {
            "index": i,
            "threshold": float(roc_thresholds[i]),
            "fpr": float(fpr[i]),
            "tpr": float(tpr[i]),
        }
        for i in range(len(fpr))
    ]
    write_csv(os.path.join(output_dir, "roc_curve.csv"), roc_rows)


def save_plots(output_dir: str, y_true, y_proba, threshold_metrics: list[dict]):
    try:
        import matplotlib.pyplot as plt
    except Exception as exc:
        print(f"[WARN] matplotlib not available; skipping plots ({exc})")
        return

    precisions, recalls, _ = precision_recall_curve(y_true, y_proba)
    fpr, tpr, _ = roc_curve(y_true, y_proba)

    plt.figure(figsize=(6, 5))
    plt.plot(recalls, precisions, linewidth=2)
    plt.xlabel("Recall")
    plt.ylabel("Precision")
    plt.title("Precision-Recall Curve")
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, "pr_curve.png"), dpi=150)
    plt.close()

    plt.figure(figsize=(6, 5))
    plt.plot(fpr, tpr, linewidth=2, label="ROC")
    plt.plot([0, 1], [0, 1], linestyle="--", linewidth=1, color="gray", label="Random")
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.title("ROC Curve")
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, "roc_curve.png"), dpi=150)
    plt.close()

    if threshold_metrics:
        plt.figure(figsize=(7, 5))
        xs = [row["threshold"] for row in threshold_metrics]
        plt.plot(xs, [row["precision"] for row in threshold_metrics], marker="o", label="precision")
        plt.plot(xs, [row["recall"] for row in threshold_metrics], marker="o", label="recall")
        plt.plot(xs, [row["f1"] for row in threshold_metrics], marker="o", label="f1")
        plt.xlabel("Threshold")
        plt.ylabel("Score")
        plt.title("Threshold Trade-offs")
        plt.legend()
        plt.grid(alpha=0.3)
        plt.tight_layout()
        plt.savefig(os.path.join(output_dir, "threshold_tradeoffs.png"), dpi=150)
        plt.close()


def maybe_log_to_mlflow(
    should_log: bool,
    experiment_name: str,
    metrics_summary: dict,
    threshold_metrics: list[dict],
    output_dir: str,
    source_model_uri: str,
    source_run_id: str | None,
    gate_passed: bool,
    failed_checks: list[str],
    threshold_selection_policy: str,
    min_recall: float | None,
    min_precision: float | None,
    evaluation_policy: str,
    selected_k: int | None,
    run_name: str,
):
    if not should_log:
        return None

    mlflow.set_experiment(experiment_name)
    with mlflow.start_run(run_name=run_name) as run:
        mlflow.set_tag("project", "fraud-detection")
        mlflow.set_tag("pipeline_stage", "evaluation")
        mlflow.set_tag("run_type", "evaluation_report")
        mlflow.set_tag("evaluation_source_model_uri", source_model_uri)
        mlflow.set_tag("evaluation_source_run_id", source_run_id or "n/a")
        mlflow.set_tag("evaluation_gate_passed", str(gate_passed).lower())
        mlflow.set_tag("evaluation_policy", evaluation_policy)
        mlflow.set_tag("evaluation_threshold_selection_policy", threshold_selection_policy)
        if failed_checks:
            mlflow.set_tag("evaluation_failed_checks", " | ".join(failed_checks))

        flat_metrics = metrics_summary["summary_metrics"]
        for key, value in flat_metrics.items():
            if isinstance(value, (int, float)):
                mlflow.log_metric(f"eval_{key}", float(value))

        primary = metrics_summary["primary_threshold_metrics"]
        for key, value in primary.items():
            if isinstance(value, (int, float)):
                mlflow.log_metric(f"eval_primary_{key}", float(value))
        primary_test = metrics_summary.get("primary_threshold_metrics_test")
        if isinstance(primary_test, dict):
            for key, value in primary_test.items():
                if isinstance(value, (int, float)):
                    mlflow.log_metric(f"eval_primary_test_{key}", float(value))

        mlflow.log_param("evaluation_source_model_uri", source_model_uri)
        mlflow.log_param("evaluation_primary_threshold", metrics_summary["primary_threshold"])
        mlflow.log_param("evaluation_n_thresholds", len(threshold_metrics))
        mlflow.log_param("evaluation_run_name", run_name)
        mlflow.log_param("evaluation_policy", evaluation_policy)
        mlflow.log_param("evaluation_threshold_selection_policy", threshold_selection_policy)
        if selected_k is not None:
            mlflow.log_param("evaluation_selected_k", int(selected_k))
        if min_recall is not None:
            mlflow.log_param("evaluation_min_recall", float(min_recall))
        if min_precision is not None:
            mlflow.log_param("evaluation_min_precision", float(min_precision))
        mlflow.log_metric("eval_primary_threshold", float(metrics_summary["primary_threshold"]))
        selected_top_k_val = metrics_summary.get("selected_top_k_val")
        if isinstance(selected_top_k_val, dict):
            for key, value in selected_top_k_val.items():
                if isinstance(value, (int, float)):
                    mlflow.log_metric(f"eval_topk_val_{key}", float(value))
        selected_top_k_test = metrics_summary.get("selected_top_k_test")
        if isinstance(selected_top_k_test, dict):
            for key, value in selected_top_k_test.items():
                if isinstance(value, (int, float)):
                    mlflow.log_metric(f"eval_topk_test_{key}", float(value))
        mlflow.log_artifacts(output_dir, artifact_path="evaluation")
        return run.info.run_id


def main():
    args = parse_args()
    tracking_uri = choose_tracking_uri(args.tracking_uri)
    mlflow.set_tracking_uri(tracking_uri)

    selection_cfg = load_selection_config(args.selection_config)
    explicit_primary_threshold = args.primary_threshold

    min_recall = args.min_recall
    if min_recall is None and "min_recall_target" in selection_cfg:
        min_recall = float(selection_cfg["min_recall_target"])

    min_precision = args.min_precision
    if min_precision is None and "min_precision_target" in selection_cfg:
        min_precision = float(selection_cfg["min_precision_target"])

    evaluation_policy = str(
        args.evaluation_policy
        or selection_cfg.get("selection_policy")
        or "threshold"
    ).strip().lower()
    if evaluation_policy not in {"threshold", "top_k", "hybrid_top_k"}:
        raise ValueError(f"Unsupported evaluation policy: {evaluation_policy}")

    if "selected_threshold" in selection_cfg:
        fallback_primary_threshold = float(selection_cfg["selected_threshold"])
        fallback_policy = "selection_config_selected_threshold"
    else:
        fallback_primary_threshold = float(os.getenv("THRESHOLD", "0.5"))
        fallback_policy = "env_threshold_default"

    top_k = resolve_top_k(args.top_k, selection_cfg)
    top_k_values = list(args.top_k_values or DEFAULT_TOP_K_VALUES)
    if top_k is not None:
        top_k_values.append(int(top_k))

    min_score_floor = args.min_score_floor
    if min_score_floor is None:
        cap_cfg = selection_cfg.get("capacity_policy", {})
        if isinstance(cap_cfg, dict) and "min_score_floor" in cap_cfg:
            min_score_floor = float(cap_cfg["min_score_floor"])
    if min_score_floor is None and "min_score_floor" in selection_cfg:
        min_score_floor = float(selection_cfg["min_score_floor"])

    cost_fn = args.cost_fn
    cost_fp = args.cost_fp
    if cost_fn is None or cost_fp is None:
        cost_cfg = selection_cfg.get("cost_analysis", {})
        if isinstance(cost_cfg, dict):
            if cost_fn is None and "cost_fn" in cost_cfg:
                cost_fn = float(cost_cfg["cost_fn"])
            if cost_fp is None and "cost_fp" in cost_cfg:
                cost_fp = float(cost_cfg["cost_fp"])

    df = load_data(args.data_path)
    (
        x_train_raw,
        x_val_raw,
        x_test_raw,
        x_train_scaled,
        x_val_scaled,
        x_test_scaled,
        y_train,
        y_val,
        y_test,
        _,
    ) = split_data(df)
    _ = (x_train_raw, x_train_scaled, y_train)  # kept for symmetry/debugging

    model_uri = args.model_uri or get_latest_model_uri(args.experiment_name)
    model = load_model(model_uri)
    y_proba_val = score_model(model, x_val_raw, x_val_scaled)
    y_proba_test = score_model(model, x_test_raw, x_test_scaled)

    summary_metrics = {
        "roc_auc_val": float(roc_auc_score(y_val, y_proba_val)),
        "pr_auc_val": float(average_precision_score(y_val, y_proba_val)),
        "roc_auc_test": float(roc_auc_score(y_test, y_proba_test)),
        "pr_auc_test": float(average_precision_score(y_test, y_proba_test)),
        "roc_auc": float(roc_auc_score(y_test, y_proba_test)),
        "pr_auc": float(average_precision_score(y_test, y_proba_test)),
        "n_val_samples": int(len(y_val)),
        "n_val_frauds": int(y_val.sum()),
        "positive_rate_val": float(y_val.mean()),
        "n_test_samples": int(len(y_test)),
        "n_test_frauds": int(y_test.sum()),
        "positive_rate_test": float(y_test.mean()),
        "proba_min_val": float(y_proba_val.min()),
        "proba_mean_val": float(y_proba_val.mean()),
        "proba_max_val": float(y_proba_val.max()),
        "proba_min_test": float(y_proba_test.min()),
        "proba_mean_test": float(y_proba_test.mean()),
        "proba_max_test": float(y_proba_test.max()),
    }

    candidate_thresholds = sorted({round(float(t), 6) for t in args.thresholds})
    if not candidate_thresholds:
        raise ValueError("At least one threshold must be provided via --thresholds.")

    if evaluation_policy == "top_k":
        primary_threshold = float(
            explicit_primary_threshold
            if explicit_primary_threshold is not None
            else fallback_primary_threshold
        )
        threshold_selection_policy = "not_used_top_k_policy"
        thresholds = sorted({*candidate_thresholds, round(primary_threshold, 6)})
        threshold_metrics = threshold_rows(
            y_val,
            y_proba_val,
            thresholds,
            cost_fn=cost_fn,
            cost_fp=cost_fp,
        )
    else:
        if explicit_primary_threshold is not None:
            primary_threshold = float(explicit_primary_threshold)
            threshold_selection_policy = "explicit_cli"
            thresholds = sorted({*candidate_thresholds, round(primary_threshold, 6)})
            threshold_metrics = threshold_rows(
                y_val,
                y_proba_val,
                thresholds,
                cost_fn=cost_fn,
                cost_fp=cost_fp,
            )
        elif min_recall is not None or min_precision is not None:
            threshold_metrics = threshold_rows(
                y_val,
                y_proba_val,
                candidate_thresholds,
                cost_fn=cost_fn,
                cost_fp=cost_fp,
            )
            primary_threshold, threshold_selection_policy = select_threshold_by_policy(
                threshold_metrics,
                min_recall=min_recall,
                min_precision=min_precision,
            )
        else:
            primary_threshold = float(fallback_primary_threshold)
            threshold_selection_policy = fallback_policy
            thresholds = sorted({*candidate_thresholds, round(primary_threshold, 6)})
            threshold_metrics = threshold_rows(
                y_val,
                y_proba_val,
                thresholds,
                cost_fn=cost_fn,
                cost_fp=cost_fp,
            )

    primary_key = round(primary_threshold, 6)
    primary_row = next(
        (row for row in threshold_metrics if round(float(row["threshold"]), 6) == primary_key),
        None,
    )
    if primary_row is None:
        raise RuntimeError(
            f"Primary threshold {primary_threshold:.6f} not found in evaluated threshold rows."
        )
    primary_row_test = threshold_rows(
        y_test,
        y_proba_test,
        [primary_threshold],
        cost_fn=cost_fn,
        cost_fp=cost_fp,
    )[0]
    predicted_positives_val_05 = int((y_proba_val >= 0.5).sum())
    predicted_positives_val_primary = int((y_proba_val >= primary_threshold).sum())
    predicted_positives_test_05 = int((y_proba_test >= 0.5).sum())
    predicted_positives_test_primary = int((y_proba_test >= primary_threshold).sum())
    summary_metrics["predicted_positives_val_at_0_5"] = predicted_positives_val_05
    summary_metrics["predicted_positive_rate_val_at_0_5"] = float(
        predicted_positives_val_05 / len(y_val)
    )
    summary_metrics["predicted_positives_val_at_primary_threshold"] = predicted_positives_val_primary
    summary_metrics["predicted_positive_rate_val_at_primary_threshold"] = float(
        predicted_positives_val_primary / len(y_val)
    )
    summary_metrics["predicted_positives_test_at_0_5"] = predicted_positives_test_05
    summary_metrics["predicted_positive_rate_test_at_0_5"] = float(
        predicted_positives_test_05 / len(y_test)
    )
    summary_metrics["predicted_positives_test_at_primary_threshold"] = predicted_positives_test_primary
    summary_metrics["predicted_positive_rate_test_at_primary_threshold"] = float(
        predicted_positives_test_primary / len(y_test)
    )

    top_k_curve_val = top_k_curve_rows(
        y_val,
        y_proba_val,
        top_k_values,
        min_score_floor=min_score_floor,
    )
    top_k_curve_test = top_k_curve_rows(
        y_test,
        y_proba_test,
        top_k_values,
        min_score_floor=min_score_floor,
    )
    selected_top_k_val = None
    selected_top_k_test = None
    if top_k is not None:
        selected_top_k_val = top_k_metrics(
            y_val,
            y_proba_val,
            top_k,
            min_score_floor=min_score_floor,
        )
        selected_top_k_test = top_k_metrics(
            y_test,
            y_proba_test,
            top_k,
            min_score_floor=min_score_floor,
        )

    run_id = resolve_run_id(model_uri) or "manual_model_uri"
    source_run_id = run_id if run_id != "manual_model_uri" else None
    eval_mlflow_run_name = build_eval_run_name(model_uri=model_uri, source_run_id=source_run_id)
    timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    output_dir = os.path.join(args.reports_root, f"{timestamp}_{run_id}")
    os.makedirs(output_dir, exist_ok=True)

    report = {
        "created_at_utc": timestamp,
        "tracking_uri": tracking_uri,
        "experiment_name": args.experiment_name,
        "model_uri": model_uri,
        "run_id": run_id,
        "data_path": args.data_path,
        "selection_config_path": args.selection_config,
        "selection_config_loaded": bool(selection_cfg),
        "evaluation_policy": evaluation_policy,
        "cost_assumptions": {"cost_fn": cost_fn, "cost_fp": cost_fp},
        "threshold_selection_policy": threshold_selection_policy,
        "threshold_constraints": {
            "min_recall": min_recall,
            "min_precision": min_precision,
        },
        "top_k_policy": {
            "selected_k": top_k,
            "k_values": sorted({int(v) for v in top_k_values if int(v) > 0}),
            "min_score_floor": min_score_floor,
        },
        "split": {"test_size": 0.2, "random_state": 42, "stratify": "Class"},
        "preprocessing": {
            "evaluation_scaler": "StandardScaler",
            "serving_input_mode": "raw_if_pipeline_else_scaled",
        },
        "summary_metrics": summary_metrics,
        "primary_threshold": float(primary_threshold),
        "primary_threshold_metrics": primary_row,
        "primary_threshold_metrics_test": primary_row_test,
        "decision_volume_check": {
            "validation": {
                "predicted_positives_at_0_5": predicted_positives_val_05,
                "predicted_positives_at_primary_threshold": predicted_positives_val_primary,
            },
            "test": {
                "predicted_positives_at_0_5": predicted_positives_test_05,
                "predicted_positives_at_primary_threshold": predicted_positives_test_primary,
            },
        },
        "thresholds_evaluated": threshold_metrics,
        "top_k_curve_val": top_k_curve_val,
        "top_k_curve_test": top_k_curve_test,
    }
    if selected_top_k_val is not None:
        report["selected_top_k_val"] = selected_top_k_val
    if selected_top_k_test is not None:
        report["selected_top_k_test"] = selected_top_k_test
    eval_selection_payload = build_eval_selection_payload(
        source_model_uri=model_uri,
        source_run_id=source_run_id,
        evaluation_policy=evaluation_policy,
        threshold_selection_policy=threshold_selection_policy,
        primary_threshold=float(primary_threshold),
        primary_row_val=primary_row,
        primary_row_test=primary_row_test,
        min_recall=min_recall,
        min_precision=min_precision,
        selected_k=top_k,
        min_score_floor=min_score_floor,
        selected_top_k_val=selected_top_k_val,
        selected_top_k_test=selected_top_k_test,
        cost_fn=cost_fn,
        cost_fp=cost_fp,
    )
    write_json(os.path.join(output_dir, "metrics.json"), report)
    write_json(os.path.join(output_dir, "eval_selection.json"), eval_selection_payload)
    if args.selection_config:
        write_json(args.selection_config, eval_selection_payload)
    write_csv(os.path.join(output_dir, "threshold_metrics.csv"), threshold_metrics)
    write_csv(os.path.join(output_dir, "top_k_metrics_val.csv"), top_k_curve_val)
    write_csv(os.path.join(output_dir, "top_k_metrics_test.csv"), top_k_curve_test)
    save_curves_csv(output_dir, y_val, y_proba_val)
    save_plots(output_dir, y_val, y_proba_val, threshold_metrics)

    failed_checks = []
    if evaluation_policy != "top_k" and min_recall is not None and primary_row["recall"] < min_recall:
        failed_checks.append(
            f"recall {primary_row['recall']:.4f} < min_recall {min_recall:.4f}"
        )
    if (
        evaluation_policy != "top_k"
        and min_precision is not None
        and primary_row["precision"] < min_precision
    ):
        failed_checks.append(
            f"precision {primary_row['precision']:.4f} < min_precision {min_precision:.4f}"
        )
    if args.min_pr_auc is not None and summary_metrics["pr_auc_val"] < args.min_pr_auc:
        failed_checks.append(
            f"pr_auc_val {summary_metrics['pr_auc_val']:.4f} < min_pr_auc {args.min_pr_auc:.4f}"
        )
    gate_passed = len(failed_checks) == 0

    eval_report_run_id = maybe_log_to_mlflow(
        should_log=args.log_to_mlflow,
        experiment_name=args.experiment_name,
        metrics_summary=report,
        threshold_metrics=threshold_metrics,
        output_dir=output_dir,
        source_model_uri=model_uri,
        source_run_id=source_run_id,
        gate_passed=gate_passed,
        failed_checks=failed_checks,
        threshold_selection_policy=threshold_selection_policy,
        min_recall=min_recall,
        min_precision=min_precision,
        evaluation_policy=evaluation_policy,
        selected_k=top_k,
        run_name=eval_mlflow_run_name,
    )
    set_source_run_tags(
        source_run_id=source_run_id,
        summary_metrics=summary_metrics,
        primary_row=primary_row,
        gate_passed=gate_passed,
        failed_checks=failed_checks,
        output_dir=output_dir,
        model_uri=model_uri,
        top_k_row=selected_top_k_test,
        threshold_selection_policy=threshold_selection_policy,
    )

    print("Evaluation complete")
    print(f"Tracking URI : {tracking_uri}")
    print(f"Model URI    : {model_uri}")
    if selection_cfg:
        print(f"Config used  : {args.selection_config}")
    print(f"Report dir   : {output_dir}")
    print(f"Policy file  : {os.path.join(output_dir, 'eval_selection.json')}")
    if args.selection_config:
        print(f"Config sync  : {args.selection_config}")
    print(f"Eval policy  : {evaluation_policy}")
    print(
        "ROC-AUC      : val={v:.4f}, test={t:.4f}".format(
            v=summary_metrics["roc_auc_val"],
            t=summary_metrics["roc_auc_test"],
        )
    )
    print(
        "PR-AUC       : val={v:.4f}, test={t:.4f}".format(
            v=summary_metrics["pr_auc_val"],
            t=summary_metrics["pr_auc_test"],
        )
    )
    print(f"Threshold policy: {threshold_selection_policy}")
    if args.log_to_mlflow:
        print(f"Eval run name: {eval_mlflow_run_name}")
        print(f"Eval run id  : {eval_report_run_id}")
    print(
        "Primary @ {t:.2f} (validation) -> precision={p:.4f} recall={r:.4f} f1={f1:.4f}".format(
            t=primary_row["threshold"],
            p=primary_row["precision"],
            r=primary_row["recall"],
            f1=primary_row["f1"],
        )
    )
    print(
        "Primary @ {t:.2f} (test frozen) -> precision={p:.4f} recall={r:.4f} f1={f1:.4f}".format(
            t=primary_row_test["threshold"],
            p=primary_row_test["precision"],
            r=primary_row_test["recall"],
            f1=primary_row_test["f1"],
        )
    )
    print(
        "Predicted positives (val) -> at 0.50: {p05}, at {tp:.2f}: {pp}".format(
            p05=predicted_positives_val_05,
            tp=primary_threshold,
            pp=predicted_positives_val_primary,
        )
    )
    print(
        "Predicted positives (test) -> at 0.50: {p05}, at {tp:.2f}: {pp}".format(
            p05=predicted_positives_test_05,
            tp=primary_threshold,
            pp=predicted_positives_test_primary,
        )
    )
    if selected_top_k_val is not None and selected_top_k_test is not None:
        print(
            "Top-K @ {k} (val) -> alerts={a}, precision@k={p:.4f}, recall@k={c:.4f}".format(
                k=selected_top_k_val["k"],
                a=selected_top_k_val["alerts_count"],
                p=selected_top_k_val["precision_at_k"],
                c=selected_top_k_val["fraud_capture_rate"],
            )
        )
        print(
            "Top-K @ {k} (test) -> alerts={a}, precision@k={p:.4f}, recall@k={c:.4f}".format(
                k=selected_top_k_test["k"],
                a=selected_top_k_test["alerts_count"],
                p=selected_top_k_test["precision_at_k"],
                c=selected_top_k_test["fraud_capture_rate"],
            )
        )

    if failed_checks:
        print("Evaluation gates failed:")
        for msg in failed_checks:
            print(f"- {msg}")
        raise SystemExit(1)


if __name__ == "__main__":
    main()
