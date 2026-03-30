import argparse
import json
import os
import tempfile
from collections import defaultdict
from datetime import datetime, timezone

import mlflow
import mlflow.sklearn
import pandas as pd

DATA_PATH = os.path.join("data", "raw", "creditcard.csv")
SELECTION_CONFIG_PATH = os.path.join("configs", "eval_selection.json")
DEFAULT_REPORTS_ROOT = os.path.join("reports", "review_queue")


def parse_args():
    parser = argparse.ArgumentParser(
        description="Build daily review queue from model scores using top-K policy."
    )
    parser.add_argument("--data-path", default=DATA_PATH, help="Input batch CSV path")
    parser.add_argument(
        "--selection-config",
        default=SELECTION_CONFIG_PATH,
        help="Path to eval_selection.json containing top-K policy",
    )
    parser.add_argument(
        "--selection-config-from-mlflow",
        action="store_true",
        help="Load eval_selection.json from MLflow using model-version tags (requires models:/ URI).",
    )
    parser.add_argument(
        "--tracking-uri",
        default=os.getenv("MLFLOW_TRACKING_URI"),
        help="MLflow tracking URI (defaults to env or local sqlite fallback)",
    )
    parser.add_argument(
        "--model-uri",
        default=os.getenv("MODEL_URI"),
        help="Model URI (runs:/.../model or models:/name@alias). If missing, fallback to MODEL_NAME+MODEL_ALIAS then latest run.",
    )
    parser.add_argument(
        "--experiment-name",
        default=os.getenv("MLFLOW_EXPERIMENT_NAME", "fraud-detection-mlops"),
        help="Experiment used when fallbacking to latest run model URI",
    )
    parser.add_argument(
        "--selection-policy",
        default=None,
        help="Override policy: top_k or hybrid_top_k",
    )
    parser.add_argument("--top-k", type=int, default=None, help="Override selected K")
    parser.add_argument(
        "--min-score-floor",
        type=float,
        default=None,
        help="Override score floor (ignore scores below this threshold for review selection)",
    )
    parser.add_argument(
        "--auto-block-threshold",
        type=float,
        default=None,
        help="Override auto-block threshold for hybrid_top_k policy",
    )
    parser.add_argument(
        "--grouping-key",
        default=None,
        help="Optional grouping column (example merchant_id, region_id)",
    )
    parser.add_argument(
        "--per-group-cap",
        type=int,
        default=None,
        help="Optional maximum number of review alerts per group",
    )
    parser.add_argument(
        "--reports-root",
        default=DEFAULT_REPORTS_ROOT,
        help="Output directory for queue CSV + summary JSON",
    )
    parser.add_argument(
        "--output-path",
        default=None,
        help="Optional explicit output CSV path (otherwise generated in reports-root)",
    )
    return parser.parse_args()


def choose_tracking_uri(cli_value: str | None) -> str:
    if cli_value:
        return cli_value
    local_db = os.path.join("mlruns", "mlflow.db")
    if os.path.exists(local_db):
        return f"sqlite:///{local_db.replace(os.sep, '/')}"
    return "http://127.0.0.1:5000"


def load_json(path: str) -> dict:
    if not path or not os.path.exists(path):
        return {}
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)
    return data if isinstance(data, dict) else {}


def parse_models_uri(model_uri: str) -> tuple[str, str, str]:
    if not model_uri.startswith("models:/"):
        raise ValueError(
            "MLflow selection config loading requires a registry URI starting with 'models:/'."
        )
    body = model_uri[len("models:/") :]
    if "@" in body:
        name, alias = body.split("@", 1)
        if not name or not alias:
            raise ValueError(f"Invalid model URI: {model_uri}")
        return name, "alias", alias

    parts = body.split("/")
    if len(parts) != 2 or not parts[0] or not parts[1]:
        raise ValueError(f"Invalid model URI: {model_uri}")
    name, selector = parts[0], parts[1]
    if selector.isdigit():
        return name, "version", selector
    return name, "stage", selector


def resolve_model_version_for_uri(
    client: mlflow.tracking.MlflowClient,
    model_uri: str,
):
    model_name, selector_type, selector_value = parse_models_uri(model_uri)

    if selector_type == "alias":
        if not hasattr(client, "get_model_version_by_alias"):
            raise RuntimeError(
                "This MLflow version does not support aliases. Use models:/name/Stage or models:/name/<version>."
            )
        model_version = client.get_model_version_by_alias(model_name, selector_value)
        return model_name, model_version

    if selector_type == "version":
        model_version = client.get_model_version(model_name, selector_value)
        return model_name, model_version

    # Stage selector.
    wanted_stage = selector_value.lower()
    versions = client.search_model_versions(f"name='{model_name}'")
    if not versions:
        raise RuntimeError(f"No versions found for registered model: {model_name}")
    candidates = [
        mv
        for mv in versions
        if str(getattr(mv, "current_stage", "")).lower() == wanted_stage
    ]
    if not candidates:
        raise RuntimeError(
            f"No model version in stage '{selector_value}' for registered model '{model_name}'."
        )
    model_version = max(candidates, key=lambda mv: int(mv.version))
    return model_name, model_version


def load_selection_from_mlflow(client: mlflow.tracking.MlflowClient, model_uri: str):
    model_name, model_version = resolve_model_version_for_uri(client, model_uri)
    tags = dict(getattr(model_version, "tags", {}) or {})
    eval_run_id = tags.get("eval_run_id")
    eval_policy_artifact = tags.get("eval_policy_artifact", "evaluation/eval_selection.json")
    if not eval_run_id:
        raise RuntimeError(
            "Model version is missing tag 'eval_run_id'. "
            "Promote with --eval-run-id to bind policy artifacts."
        )

    download_dir = tempfile.mkdtemp(prefix="mlflow_eval_policy_")
    local_path = client.download_artifacts(eval_run_id, eval_policy_artifact, download_dir)
    selection_cfg = load_json(local_path)
    if not selection_cfg:
        raise RuntimeError(
            f"Downloaded policy artifact is missing or invalid JSON: {eval_policy_artifact}"
        )
    meta = {
        "source": "mlflow_artifact",
        "model_name": model_name,
        "model_version": str(model_version.version),
        "eval_run_id": eval_run_id,
        "eval_policy_artifact": eval_policy_artifact,
        "downloaded_path": local_path,
    }
    return selection_cfg, meta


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


def resolve_model_uri(args) -> str:
    if args.model_uri:
        return args.model_uri
    model_name = os.getenv("MODEL_NAME")
    model_alias = os.getenv("MODEL_ALIAS")
    if model_name and model_alias:
        return f"models:/{model_name}@{model_alias}"
    return get_latest_model_uri(args.experiment_name)


def resolve_policy(args, selection_cfg: dict) -> dict:
    policy = str(
        args.selection_policy
        or selection_cfg.get("selection_policy")
        or "top_k"
    ).strip().lower()
    if policy not in {"top_k", "hybrid_top_k"}:
        raise ValueError(f"Unsupported selection policy for queue builder: {policy}")

    selected_k = args.top_k
    if selected_k is None:
        selected_k = selection_cfg.get("selected_k")
    if selected_k is None:
        cap_cfg = selection_cfg.get("capacity_policy", {})
        if isinstance(cap_cfg, dict):
            selected_k = cap_cfg.get("k")
    if selected_k is None:
        raise ValueError("No selected_k found. Set --top-k or add selected_k in eval_selection.json.")
    selected_k = int(selected_k)
    if selected_k <= 0:
        raise ValueError("selected_k must be > 0.")

    min_score_floor = args.min_score_floor
    if min_score_floor is None:
        min_score_floor = selection_cfg.get("min_score_floor")
    if min_score_floor is None:
        cap_cfg = selection_cfg.get("capacity_policy", {})
        if isinstance(cap_cfg, dict):
            min_score_floor = cap_cfg.get("min_score_floor")
    min_score_floor = float(min_score_floor) if min_score_floor is not None else None

    auto_block_threshold = args.auto_block_threshold
    if auto_block_threshold is None:
        auto_block_threshold = selection_cfg.get("auto_block_threshold")
    auto_block_threshold = (
        float(auto_block_threshold) if auto_block_threshold is not None else None
    )

    grouping_key = args.grouping_key or selection_cfg.get("grouping_key")
    per_group_cap = args.per_group_cap
    if per_group_cap is None:
        per_group_cap = selection_cfg.get("per_group_cap")
    per_group_cap = int(per_group_cap) if per_group_cap is not None else None

    return {
        "selection_policy": policy,
        "selected_k": selected_k,
        "min_score_floor": min_score_floor,
        "auto_block_threshold": auto_block_threshold,
        "grouping_key": grouping_key,
        "per_group_cap": per_group_cap,
    }


def infer_feature_columns(model, df: pd.DataFrame) -> list[str]:
    if hasattr(model, "feature_names_in_"):
        cols = list(model.feature_names_in_)
        missing = [c for c in cols if c not in df.columns]
        if missing:
            raise ValueError(f"Missing required feature columns for model: {missing}")
        return cols

    # Fallback for older artifacts.
    return [c for c in df.columns if c != "Class"]


def select_top_k_with_group_cap(
    ranked: pd.DataFrame,
    selected_k: int,
    grouping_key: str | None = None,
    per_group_cap: int | None = None,
) -> list[int]:
    if not grouping_key or per_group_cap is None:
        return ranked.head(selected_k).index.tolist()

    group_counts: dict[str, int] = defaultdict(int)
    selected_idx: list[int] = []
    for idx, row in ranked.iterrows():
        group_value = str(row[grouping_key]) if grouping_key in row else "__missing__"
        if group_counts[group_value] >= per_group_cap:
            continue
        selected_idx.append(idx)
        group_counts[group_value] += 1
        if len(selected_idx) >= selected_k:
            break
    return selected_idx


def ensure_output_paths(reports_root: str, output_path: str | None, policy: str, selected_k: int):
    timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    if output_path:
        csv_path = output_path
    else:
        os.makedirs(reports_root, exist_ok=True)
        csv_path = os.path.join(reports_root, f"{timestamp}_{policy}_k{selected_k}.csv")
    base, _ = os.path.splitext(csv_path)
    summary_path = f"{base}.summary.json"
    return csv_path, summary_path


def main():
    args = parse_args()

    tracking_uri = choose_tracking_uri(args.tracking_uri)
    mlflow.set_tracking_uri(tracking_uri)
    client = mlflow.tracking.MlflowClient()
    model_uri = resolve_model_uri(args)
    selection_meta = {"source": "local_file", "selection_config_path": args.selection_config}
    if args.selection_config_from_mlflow:
        selection_cfg, selection_meta = load_selection_from_mlflow(client, model_uri)
    else:
        selection_cfg = load_json(args.selection_config)
    policy_cfg = resolve_policy(args, selection_cfg)

    df = pd.read_csv(args.data_path).copy()
    if df.empty:
        raise RuntimeError(f"Input data is empty: {args.data_path}")

    model = mlflow.sklearn.load_model(model_uri)
    if not hasattr(model, "predict_proba"):
        raise RuntimeError("Loaded model does not implement predict_proba().")

    feature_cols = infer_feature_columns(model, df)
    x = df[feature_cols]
    proba = model.predict_proba(x)[:, 1]

    scored = df.copy()
    scored["score"] = proba
    scored["rank"] = scored["score"].rank(method="first", ascending=False).astype(int)
    scored["decision"] = "ignore"
    scored["queue_reason"] = "below_policy"

    selected_k = policy_cfg["selected_k"]
    min_score_floor = policy_cfg["min_score_floor"]
    grouping_key = policy_cfg["grouping_key"]
    per_group_cap = policy_cfg["per_group_cap"]
    selection_policy = policy_cfg["selection_policy"]
    auto_block_threshold = policy_cfg["auto_block_threshold"]

    auto_block_idx: set[int] = set()
    if selection_policy == "hybrid_top_k" and auto_block_threshold is not None:
        auto_block_idx = set(scored.index[scored["score"] >= auto_block_threshold].tolist())

    eligible_review = scored.copy()
    if auto_block_idx:
        eligible_review = eligible_review[~eligible_review.index.isin(auto_block_idx)]
    if min_score_floor is not None:
        eligible_review = eligible_review[eligible_review["score"] >= min_score_floor]
    eligible_review = eligible_review.sort_values("score", ascending=False)

    selected_review_idx = set(
        select_top_k_with_group_cap(
            ranked=eligible_review,
            selected_k=selected_k,
            grouping_key=grouping_key,
            per_group_cap=per_group_cap,
        )
    )

    if auto_block_idx:
        scored.loc[list(auto_block_idx), "decision"] = "auto_block"
        scored.loc[list(auto_block_idx), "queue_reason"] = "auto_block_threshold"
    if selected_review_idx:
        scored.loc[list(selected_review_idx), "decision"] = "review"
        scored.loc[list(selected_review_idx), "queue_reason"] = "top_k"

    queue = scored[scored["decision"].isin(["review", "auto_block"])].copy()
    queue = queue.sort_values(["decision", "score"], ascending=[True, False])

    csv_path, summary_path = ensure_output_paths(
        reports_root=args.reports_root,
        output_path=args.output_path,
        policy=selection_policy,
        selected_k=selected_k,
    )
    csv_dir = os.path.dirname(csv_path)
    if csv_dir:
        os.makedirs(csv_dir, exist_ok=True)
    queue.to_csv(csv_path, index=False)

    n_fraud_total = int(scored["Class"].sum()) if "Class" in scored.columns else None
    n_fraud_queue = int(queue["Class"].sum()) if "Class" in queue.columns else None
    summary = {
        "created_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "tracking_uri": tracking_uri,
        "model_uri": model_uri,
        "data_path": args.data_path,
        "selection_config_path": args.selection_config,
        "selection_config_source": selection_meta,
        "policy": policy_cfg,
        "counts": {
            "n_scored": int(len(scored)),
            "n_auto_block": int((scored["decision"] == "auto_block").sum()),
            "n_review": int((scored["decision"] == "review").sum()),
            "n_alerts_total": int(len(queue)),
            "n_ignored": int((scored["decision"] == "ignore").sum()),
            "n_fraud_total_if_available": n_fraud_total,
            "n_fraud_in_alerts_if_available": n_fraud_queue,
        },
        "output_csv": csv_path,
    }
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)

    print("Review queue build complete")
    print(f"Model URI      : {model_uri}")
    if args.selection_config_from_mlflow:
        print(
            "Policy source  : MLflow run {r} / {a}".format(
                r=selection_meta.get("eval_run_id"),
                a=selection_meta.get("eval_policy_artifact"),
            )
        )
    else:
        print(f"Policy source  : {args.selection_config}")
    print(f"Policy         : {selection_policy}")
    print(f"Selected K     : {selected_k}")
    print(f"Score floor    : {min_score_floor}")
    print(f"Auto-block thr : {auto_block_threshold}")
    print(f"Alerts total   : {len(queue)}")
    print(f"- auto_block   : {(scored['decision'] == 'auto_block').sum()}")
    print(f"- review       : {(scored['decision'] == 'review').sum()}")
    print(f"Output CSV     : {csv_path}")
    print(f"Summary JSON   : {summary_path}")


if __name__ == "__main__":
    main()
