import argparse
import json
import os
import time
from datetime import datetime, timezone

import mlflow

DEFAULT_TRAIN_SELECTION = os.path.join("configs", "train_selection.json")
DEFAULT_DEPLOY_SELECTION = os.path.join("configs", "deploy_selection.json")
DEFAULT_ENV_FILE = os.path.join("configs", "model.env")


def parse_args():
    parser = argparse.ArgumentParser(
        description="Promote selected run model to MLflow Registry alias and export MODEL_URI."
    )
    parser.add_argument(
        "--train-selection",
        default=DEFAULT_TRAIN_SELECTION,
        help="Path to train_selection.json containing selected_final_run_id",
    )
    parser.add_argument(
        "--tracking-uri",
        default=os.getenv("MLFLOW_TRACKING_URI"),
        help="MLflow tracking URI (defaults to env or local sqlite fallback)",
    )
    parser.add_argument(
        "--model-name",
        default=os.getenv("MLFLOW_REGISTERED_MODEL_NAME", "fraud_detector"),
        help="Registered model name in MLflow Model Registry",
    )
    parser.add_argument(
        "--source-run-id",
        default=None,
        help="Explicit source training run id (overrides --train-selection)",
    )
    parser.add_argument(
        "--alias",
        default=os.getenv("MLFLOW_MODEL_ALIAS", "production"),
        help="Optional alias to assign (example: production, staging)",
    )
    parser.add_argument(
        "--stage",
        default=os.getenv("MLFLOW_MODEL_STAGE"),
        help="Optional stage to transition to (example: Production, Staging)",
    )
    parser.add_argument(
        "--eval-run-id",
        default=None,
        help="Optional evaluation run id linked to this promoted model version",
    )
    parser.add_argument(
        "--eval-policy-artifact",
        default="evaluation/eval_selection.json",
        help="Artifact path (inside eval run) for policy config",
    )
    parser.add_argument(
        "--deploy-selection",
        default=DEFAULT_DEPLOY_SELECTION,
        help="Path to write deployment metadata JSON",
    )
    parser.add_argument(
        "--env-file",
        default=DEFAULT_ENV_FILE,
        help="Path to write environment file with MODEL_URI",
    )
    parser.add_argument(
        "--wait-timeout-seconds",
        type=int,
        default=120,
        help="Max wait time for model version to become READY",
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
    if not os.path.exists(path):
        raise FileNotFoundError(f"File not found: {path}")
    with open(path, "r", encoding="utf-8") as f:
        payload = json.load(f)
    if not isinstance(payload, dict):
        raise ValueError(f"Expected JSON object in: {path}")
    return payload


def write_json(path: str, payload: dict):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, ensure_ascii=False)


def write_env(path: str, model_uri: str, model_name: str, alias: str):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        f.write(f"MODEL_URI={model_uri}\n")
        f.write(f"MODEL_NAME={model_name}\n")
        if alias:
            f.write(f"MODEL_ALIAS={alias}\n")


def resolve_source_run_id(args) -> str:
    if args.source_run_id:
        return str(args.source_run_id)
    train_selection = read_json(args.train_selection)
    run_id = train_selection.get("selected_final_run_id")
    if not run_id:
        raise ValueError(
            f"'selected_final_run_id' missing in {args.train_selection}. "
            "Run training first or pass --source-run-id."
        )
    return str(run_id)


def ensure_registered_model(client: mlflow.tracking.MlflowClient, model_name: str):
    try:
        client.get_registered_model(model_name)
    except Exception:
        client.create_registered_model(model_name)


def wait_until_ready(
    client: mlflow.tracking.MlflowClient,
    model_name: str,
    version: str,
    timeout_seconds: int,
):
    deadline = time.time() + timeout_seconds
    while time.time() < deadline:
        current = client.get_model_version(model_name, version)
        status = str(current.status)
        if status == "READY":
            return current
        if status == "FAILED_REGISTRATION":
            raise RuntimeError(
                f"Model version registration failed for {model_name} v{version}."
            )
        time.sleep(2)
    raise TimeoutError(
        f"Timeout waiting for {model_name} v{version} to become READY "
        f"(waited {timeout_seconds}s)."
    )


def main():
    args = parse_args()

    tracking_uri = choose_tracking_uri(args.tracking_uri)
    mlflow.set_tracking_uri(tracking_uri)
    client = mlflow.tracking.MlflowClient()

    run_id = resolve_source_run_id(args)

    ensure_registered_model(client, args.model_name)

    source_uri = f"runs:/{run_id}/model"
    created = client.create_model_version(
        name=args.model_name,
        source=source_uri,
        run_id=run_id,
    )
    ready = wait_until_ready(
        client=client,
        model_name=args.model_name,
        version=created.version,
        timeout_seconds=args.wait_timeout_seconds,
    )

    model_version = str(ready.version)
    now_utc = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    client.set_model_version_tag(args.model_name, model_version, "train_run_id", run_id)
    client.set_model_version_tag(args.model_name, model_version, "source_model_uri", source_uri)
    client.set_model_version_tag(args.model_name, model_version, "promoted_at_utc", now_utc)
    if args.eval_run_id:
        client.set_model_version_tag(
            args.model_name, model_version, "eval_run_id", str(args.eval_run_id)
        )
        client.set_model_version_tag(
            args.model_name,
            model_version,
            "eval_policy_artifact",
            str(args.eval_policy_artifact),
        )

    alias_set = False
    if args.alias:
        if hasattr(client, "set_registered_model_alias"):
            client.set_registered_model_alias(
                name=args.model_name,
                alias=args.alias,
                version=model_version,
            )
            alias_set = True
        else:
            print(
                "[WARN] MLflow client does not support aliases. "
                "Falling back to stage/version URI."
            )

    stage_set = False
    if args.stage:
        client.transition_model_version_stage(
            name=args.model_name,
            version=model_version,
            stage=str(args.stage),
            archive_existing_versions=False,
        )
        stage_set = True

    if alias_set and args.alias:
        model_uri = f"models:/{args.model_name}@{args.alias}"
    elif stage_set and args.stage:
        model_uri = f"models:/{args.model_name}/{args.stage}"
    else:
        model_uri = f"models:/{args.model_name}/{model_version}"
    payload = {
        "created_at_utc": now_utc,
        "tracking_uri": tracking_uri,
        "model_name": args.model_name,
        "alias": args.alias if alias_set else None,
        "stage": args.stage if stage_set else None,
        "model_uri": model_uri,
        "run_id": run_id,
        "model_version": model_version,
        "train_selection_path": args.train_selection,
        "source_model_uri": source_uri,
        "eval_run_id": args.eval_run_id,
        "eval_policy_artifact": args.eval_policy_artifact if args.eval_run_id else None,
    }
    write_json(args.deploy_selection, payload)
    write_env(args.env_file, model_uri, args.model_name, args.alias if alias_set else "")

    print("Promotion complete")
    print(f"Tracking URI     : {tracking_uri}")
    print(f"Run ID           : {run_id}")
    print(f"Registered model : {args.model_name}")
    print(f"Model version    : {model_version}")
    print(f"Alias set        : {args.alias if alias_set else 'none'}")
    print(f"Stage set        : {args.stage if stage_set else 'none'}")
    if args.eval_run_id:
        print(f"Eval run id tag  : {args.eval_run_id}")
        print(f"Eval policy artf : {args.eval_policy_artifact}")
    print(f"Model URI        : {model_uri}")
    print(f"Deploy metadata  : {args.deploy_selection}")
    print(f"Env file         : {args.env_file}")
    print("")
    print("PowerShell export command:")
    print(f'$env:MODEL_URI="{model_uri}"')


if __name__ == "__main__":
    main()
