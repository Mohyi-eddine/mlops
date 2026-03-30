import argparse
import json
import os
import re
import subprocess
import sys
import time

import mlflow

DEFAULT_TRAIN_SELECTION = os.path.join("configs", "train_selection.json")
DEFAULT_DEPLOY_SELECTION = os.path.join("configs", "deploy_selection.json")
DEFAULT_EVAL_SELECTION = os.path.join("configs", "eval_selection.json")
DEFAULT_DATA_PATH = os.path.join("data", "raw", "creditcard.csv")


def parse_args():
    parser = argparse.ArgumentParser(
        description=(
            "Run evaluation -> promote to registry -> build review queue, "
            "with automatic run id resolution."
        )
    )
    parser.add_argument(
        "--tracking-uri",
        default=os.getenv("MLFLOW_TRACKING_URI"),
        help="MLflow tracking URI (defaults to env or local sqlite fallback)",
    )
    parser.add_argument(
        "--source-run-id",
        default=None,
        help="Training run id to evaluate/promote (auto-resolved if not set)",
    )
    parser.add_argument(
        "--model-uri",
        default=None,
        help="Optional explicit model URI for evaluation (default runs:/<source-run-id>/model)",
    )
    parser.add_argument(
        "--train-selection",
        default=DEFAULT_TRAIN_SELECTION,
        help="Path to train_selection.json used for auto source run resolution",
    )
    parser.add_argument(
        "--training-experiment-name",
        default=os.getenv("MLFLOW_EXPERIMENT_NAME", "fraud-detection-mlops"),
        help="Training experiment used for fallback source run resolution",
    )
    parser.add_argument(
        "--evaluation-experiment-name",
        default=os.getenv(
            "MLFLOW_EVALUATION_EXPERIMENT_NAME", "fraud-evaluation-experiments"
        ),
        help="Evaluation experiment name",
    )
    parser.add_argument(
        "--selection-config",
        default=DEFAULT_EVAL_SELECTION,
        help="Path synced by evaluate.py for eval selection config",
    )
    parser.add_argument(
        "--evaluation-policy",
        default="top_k",
        help="Evaluation policy: threshold, top_k, hybrid_top_k",
    )
    parser.add_argument("--top-k", type=int, default=500, help="Top-K capacity target")
    parser.add_argument(
        "--top-k-values",
        nargs="*",
        type=int,
        default=[100, 200, 300, 400, 500, 600, 1000],
        help="K values evaluated for precision@k/recall@k curves",
    )
    parser.add_argument(
        "--min-score-floor",
        type=float,
        default=0.002,
        help="Optional score floor for top-K policy",
    )
    parser.add_argument(
        "--min-recall",
        type=float,
        default=None,
        help="Optional threshold policy constraint (ignored in top_k policy gates)",
    )
    parser.add_argument(
        "--min-precision",
        type=float,
        default=None,
        help="Optional threshold policy constraint (ignored in top_k policy gates)",
    )
    parser.add_argument(
        "--model-name",
        default=os.getenv("MLFLOW_REGISTERED_MODEL_NAME", "fraud_detector"),
        help="Registered model name in MLflow Registry",
    )
    parser.add_argument(
        "--alias",
        default=os.getenv("MLFLOW_MODEL_ALIAS", "production"),
        help="Registry alias to set and deploy from",
    )
    parser.add_argument(
        "--stage",
        default=os.getenv("MLFLOW_MODEL_STAGE"),
        help="Optional registry stage to set on promoted model version",
    )
    parser.add_argument(
        "--eval-policy-artifact",
        default="evaluation/eval_selection.json",
        help="Artifact path in eval run to link on model-version tags",
    )
    parser.add_argument(
        "--deploy-selection",
        default=DEFAULT_DEPLOY_SELECTION,
        help="Path to deploy_selection.json emitted by promote_model.py",
    )
    parser.add_argument(
        "--data-path",
        default=DEFAULT_DATA_PATH,
        help="Batch dataset path for queue build",
    )
    parser.add_argument(
        "--reports-root",
        default=os.path.join("reports", "review_queue"),
        help="Output folder for queue CSV/summary",
    )
    parser.add_argument(
        "--output-path",
        default=None,
        help="Optional explicit queue CSV path",
    )
    parser.add_argument(
        "--python-exe",
        default=sys.executable,
        help="Python executable used to launch child scripts",
    )
    return parser.parse_args()


def choose_tracking_uri(cli_value: str | None) -> str:
    if cli_value:
        return cli_value
    local_db = os.path.join("mlruns", "mlflow.db")
    if os.path.exists(local_db):
        return f"sqlite:///{local_db.replace(os.sep, '/')}"
    return "http://127.0.0.1:5000"


def read_json(path: str) -> dict:
    if not path or not os.path.exists(path):
        return {}
    with open(path, "r", encoding="utf-8") as f:
        payload = json.load(f)
    return payload if isinstance(payload, dict) else {}


def parse_run_id_from_model_uri(model_uri: str | None) -> str | None:
    if not model_uri or not model_uri.startswith("runs:/"):
        return None
    parts = model_uri.split("/")
    if len(parts) >= 2 and parts[1]:
        return parts[1]
    return None


def resolve_source_run_id(args, client: mlflow.tracking.MlflowClient) -> str:
    if args.source_run_id:
        return str(args.source_run_id)

    from_model_uri = parse_run_id_from_model_uri(args.model_uri)
    if from_model_uri:
        return from_model_uri

    train_selection = read_json(args.train_selection)
    selected_from_file = train_selection.get("selected_final_run_id")
    if selected_from_file:
        return str(selected_from_file)

    exp = client.get_experiment_by_name(args.training_experiment_name)
    if exp is None:
        raise RuntimeError(
            f"Training experiment not found: {args.training_experiment_name}. "
            "Pass --source-run-id or create configs/train_selection.json."
        )
    runs = client.search_runs(
        experiment_ids=[exp.experiment_id],
        filter_string="tags.run_type = 'selected_final'",
        order_by=["attributes.start_time DESC"],
        max_results=1,
    )
    if not runs:
        raise RuntimeError(
            "No selected_final run found. Pass --source-run-id or run training first."
        )
    return str(runs[0].info.run_id)


def run_command(cmd: list[str], env: dict[str, str]) -> subprocess.CompletedProcess:
    printable = " ".join(cmd)
    print(f"\n[RUN] {printable}")
    completed = subprocess.run(cmd, env=env, capture_output=True, text=True)
    if completed.stdout:
        print(completed.stdout.rstrip())
    if completed.stderr:
        print(completed.stderr.rstrip())
    if completed.returncode != 0:
        raise RuntimeError(f"Command failed (exit {completed.returncode}): {printable}")
    return completed


def find_eval_run_id(
    client: mlflow.tracking.MlflowClient,
    evaluation_experiment_name: str,
    source_run_id: str,
    min_start_ms: int,
) -> str:
    exp = client.get_experiment_by_name(evaluation_experiment_name)
    if exp is None:
        raise RuntimeError(
            f"Evaluation experiment not found: {evaluation_experiment_name}"
        )
    runs = client.search_runs(
        experiment_ids=[exp.experiment_id],
        filter_string=(
            "tags.run_type = 'evaluation_report' "
            f"and tags.evaluation_source_run_id = '{source_run_id}'"
        ),
        order_by=["attributes.start_time DESC"],
        max_results=20,
    )
    if not runs:
        raise RuntimeError(
            f"No evaluation run found for source run id {source_run_id}."
        )
    for run in runs:
        if int(run.info.start_time) >= int(min_start_ms):
            return run.info.run_id
    return runs[0].info.run_id


def maybe_parse_eval_run_id_from_stdout(stdout: str) -> str | None:
    if not stdout:
        return None
    match = re.search(r"Eval run id\s*:\s*([a-f0-9]+)", stdout, flags=re.IGNORECASE)
    if match:
        return match.group(1)
    return None


def main():
    args = parse_args()
    tracking_uri = choose_tracking_uri(args.tracking_uri)
    mlflow.set_tracking_uri(tracking_uri)
    client = mlflow.tracking.MlflowClient()

    source_run_id = resolve_source_run_id(args, client)
    model_uri = args.model_uri or f"runs:/{source_run_id}/model"

    env = os.environ.copy()
    env["MLFLOW_TRACKING_URI"] = tracking_uri

    eval_cmd = [
        args.python_exe,
        os.path.join("src", "evaluation", "evaluate.py"),
        "--tracking-uri",
        tracking_uri,
        "--experiment-name",
        args.evaluation_experiment_name,
        "--model-uri",
        model_uri,
        "--selection-config",
        args.selection_config,
        "--evaluation-policy",
        args.evaluation_policy,
        "--log-to-mlflow",
    ]
    if args.top_k is not None:
        eval_cmd.extend(["--top-k", str(args.top_k)])
    if args.top_k_values:
        eval_cmd.extend(["--top-k-values", *[str(v) for v in args.top_k_values]])
    if args.min_score_floor is not None:
        eval_cmd.extend(["--min-score-floor", str(args.min_score_floor)])
    if args.min_recall is not None:
        eval_cmd.extend(["--min-recall", str(args.min_recall)])
    if args.min_precision is not None:
        eval_cmd.extend(["--min-precision", str(args.min_precision)])

    eval_start_ms = int(time.time() * 1000)
    eval_completed = run_command(eval_cmd, env=env)
    eval_run_id = maybe_parse_eval_run_id_from_stdout(eval_completed.stdout)
    if not eval_run_id:
        eval_run_id = find_eval_run_id(
            client=client,
            evaluation_experiment_name=args.evaluation_experiment_name,
            source_run_id=source_run_id,
            min_start_ms=eval_start_ms,
        )

    promote_cmd = [
        args.python_exe,
        os.path.join("src", "deployment", "promote_model.py"),
        "--tracking-uri",
        tracking_uri,
        "--model-name",
        args.model_name,
        "--source-run-id",
        source_run_id,
        "--eval-run-id",
        eval_run_id,
        "--eval-policy-artifact",
        args.eval_policy_artifact,
        "--deploy-selection",
        args.deploy_selection,
    ]
    if args.alias:
        promote_cmd.extend(["--alias", args.alias])
    if args.stage:
        promote_cmd.extend(["--stage", str(args.stage)])
    run_command(promote_cmd, env=env)

    deploy_selection = read_json(args.deploy_selection)
    deployed_model_uri = deploy_selection.get("model_uri")
    if not deployed_model_uri:
        if args.alias:
            deployed_model_uri = f"models:/{args.model_name}@{args.alias}"
        elif args.stage:
            deployed_model_uri = f"models:/{args.model_name}/{args.stage}"
        else:
            raise RuntimeError(
                "Could not resolve deployed model URI. Check deploy selection output."
            )

    queue_cmd = [
        args.python_exe,
        os.path.join("src", "deployment", "build_review_queue.py"),
        "--tracking-uri",
        tracking_uri,
        "--model-uri",
        deployed_model_uri,
        "--selection-config-from-mlflow",
        "--data-path",
        args.data_path,
        "--reports-root",
        args.reports_root,
    ]
    if args.output_path:
        queue_cmd.extend(["--output-path", args.output_path])
    run_command(queue_cmd, env=env)

    print("\nPipeline complete")
    print(f"Tracking URI    : {tracking_uri}")
    print(f"Source run id   : {source_run_id}")
    print(f"Eval run id     : {eval_run_id}")
    print(f"Deployed model  : {deployed_model_uri}")
    print(f"Deploy metadata : {args.deploy_selection}")


if __name__ == "__main__":
    main()
