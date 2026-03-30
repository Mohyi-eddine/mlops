# MLOps Fraud Detection Project

End-to-end fraud detection MLOps project with:
- data validation
- training and model selection
- evaluation with threshold and top-K policies
- MLflow tracking and Model Registry promotion
- review queue generation
- FastAPI serving

This README is written so a new teammate can run the project autonomously locally or with Docker.

## 1. Architecture and key decisions

### 1.1 Core pipeline logic
1. Train candidate model(s) from `configs/train_config.json`.
2. Select best candidate by validation metric (default: PR-AUC).
3. Retrain selected model on train+val and log final run.
4. Evaluate the final model on validation/test with policy-based selection.
5. Register/promote model to MLflow Registry (`fraud_detector@production`).
6. Build review queue from policy linked to promoted model version.
7. Serve predictions through API from registry URI.

### 1.2 Why these choices
- Registry-based deployment over raw run ids:
  - deploys use stable URIs like `models:/fraud_detector@production`
  - no hardcoded run ids in runtime systems
- Policy and model are linked:
  - promoted model version stores `eval_run_id` and `eval_policy_artifact`
  - queue builder downloads matching `eval_selection.json` from MLflow
- Validation-only tuning, frozen test reporting:
  - threshold/policy selection happens on validation split
  - test metrics are reported at frozen settings
- Top-K support for operations:
  - supports fixed investigation capacity (`K` alerts/day)
  - optional `min_score_floor` avoids low-score alerts

## 2. Repository structure

```text
mlops-fraud-project/
  configs/
  data/
    raw/
    processed/
  docker/
  mlruns/
  notebooks/
  reports/
  src/
    api/
    data/
    deployment/
    evaluation/
    models/
    preprocessing/
  tests/
  docker-compose.yml
  requirements.txt
  .gitlab-ci.yml
```

## 3. Prerequisites

### Local
- Python 3.10+ (tested with `py -3` on Windows)
- PowerShell
- Optional: Docker Desktop for container workflows

### Data
- Main dataset path: `data/raw/creditcard.csv`
- If missing, run the download script in step 4.2.

## 4. Local runbook (full, explicit)

Run from project root: `C:\Users\DELL\Desktop\projet_data\mlops-fraud-project`

### 4.1 Environment setup

```powershell
py -3 -m venv .venv
.\.venv\Scripts\Activate.ps1
py -3 -m pip install --upgrade pip
pip install -r requirements.txt
```

### 4.2 Data validation

```powershell
py -3 src\data\download_data.py
py -3 src\data\validate_data.py
```

Generated:
- `configs/data_fingerprint.txt`
- `configs/data_validation_report.json`

### 4.3 Start MLflow server (terminal A)

```powershell
mlflow server --host 127.0.0.1 --port 5000 --backend-store-uri sqlite:///mlruns/mlflow.db --default-artifact-root ./mlruns
```

MLflow UI: `http://127.0.0.1:5000`

### 4.4 Train (terminal B)

```powershell
.\.venv\Scripts\Activate.ps1
$env:MLFLOW_TRACKING_URI="http://127.0.0.1:5000"
$env:MLFLOW_EXPERIMENT_NAME="fraud-detection-mlops"
py -3 src\models\train.py --config-path configs\train_config.json
```

Generated:
- `configs/train_selection.json`

### 4.5 Evaluate

Recommended top-K evaluation:

```powershell
py -3 src\evaluation\evaluate.py --tracking-uri http://127.0.0.1:5000 --model-uri "runs:/<train_run_id>/model" --evaluation-policy top_k --top-k 500 --top-k-values 100 200 300 400 500 600 1000 --min-score-floor 0.002 --log-to-mlflow
```

Threshold-constrained alternative:

```powershell
py -3 src\evaluation\evaluate.py --tracking-uri http://127.0.0.1:5000 --model-uri "runs:/<train_run_id>/model" --min-recall 0.90 --min-precision 0.20 --log-to-mlflow
```

Generated:
- `reports/evaluation/<timestamp>_<run_id>/metrics.json`
- `reports/evaluation/<timestamp>_<run_id>/eval_selection.json`
- `configs/eval_selection.json` (synced)
- `top_k_metrics_val.csv`, `top_k_metrics_test.csv`, threshold/curve artifacts

### 4.6 Promote to registry alias

```powershell
py -3 src\deployment\promote_model.py --tracking-uri http://127.0.0.1:5000 --source-run-id <train_run_id> --model-name fraud_detector --alias production --eval-run-id <eval_run_id>
```

Generated:
- `configs/deploy_selection.json`
- `configs/model.env`

### 4.7 Build review queue from MLflow-linked policy

```powershell
py -3 src\deployment\build_review_queue.py --tracking-uri http://127.0.0.1:5000 --model-uri "models:/fraud_detector@production" --selection-config-from-mlflow
```

Generated:
- `reports/review_queue/<timestamp>_<policy>_k<k>.csv`
- `reports/review_queue/<timestamp>_<policy>_k<k>.summary.json`

### 4.8 Run API

```powershell
$env:MLFLOW_TRACKING_URI="http://127.0.0.1:5000"
$env:MODEL_URI="models:/fraud_detector@production"
py -3 -m uvicorn src.api.app:app --host 0.0.0.0 --port 8000
```

Health check:

```powershell
Invoke-RestMethod http://127.0.0.1:8000/health
```

Prediction example:

```powershell
$body = @{ features = @(0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0) } | ConvertTo-Json
Invoke-RestMethod -Method Post -Uri http://127.0.0.1:8000/predict -ContentType "application/json" -Body $body
```

## 5. One-command local deployment pipeline

Use this after training (or let it auto-resolve the latest selected run):

```powershell
py -3 src\deployment\run_registry_pipeline.py --tracking-uri http://127.0.0.1:5000 --evaluation-policy top_k --top-k 500 --min-score-floor 0.002 --model-name fraud_detector --alias production
```

It performs:
1. evaluation
2. promotion/tagging
3. queue build

Source run resolution order:
1. `--source-run-id`
2. run id extracted from `--model-uri` (if `runs:/...`)
3. `configs/train_selection.json` (`selected_final_run_id`)
4. latest training run tagged `run_type=selected_final`

## 6. Docker Compose profiles

All commands from project root.

### 6.1 Full profile (prod-like)

```powershell
docker compose --profile full up --build
```

Runs in order:
1. `mlflow`
2. `train`
3. `deploy_pipeline`
4. `api`

Served model URI: `models:/fraud_detector@production`

### 6.2 Dev profile (fast API dev)

```powershell
docker compose --profile dev up --build
```

Runs:
- `mlflow`
- `api_dev`

No automatic train/evaluate/promote in this profile.

Optional fixed model in dev:
- one-off run with explicit model:

```powershell
docker compose --profile dev run --rm --service-ports -e MODEL_URI=\"runs:/<run_id>/model\" api_dev
```

- or add `MODEL_URI=...` in `.env` and run `docker compose --profile dev up --build`.

### 6.3 DS profile (data science workflow)

Notebook + MLflow:

```powershell
docker compose --profile ds up --build mlflow notebook
```

Train + evaluate jobs:

```powershell
docker compose --profile ds up --build train_ds evaluate_ds
```

Notebook URL: `http://127.0.0.1:8888` (token: `ds`)

### 6.4 CI profile (local quality checks)

```powershell
docker compose --profile ci run --rm quality
```

Runs:
1. syntax compile check
2. unit tests
3. CLI smoke checks

## 7. MLflow conventions used in this project

### Experiments
- Training: `fraud-detection-mlops`
- Evaluation: `fraud-evaluation-experiments`

### Common tags
- `project=fraud-detection`
- `pipeline_stage=training|evaluation`
- `run_type=candidate|selected_final|evaluation_report`
- evaluation and deployment candidate tags are set on source runs

### Registry naming
- Registered model name: `fraud_detector`
- Deployment target alias: `production`

## 8. Notebook role vs script role

- Notebooks are for exploration/analysis.
- Canonical operational logic is in scripts under `src/`.
- `evaluate.py` is the source of truth for evaluation artifacts used by deployment.

## 9. Troubleshooting

- `ModuleNotFoundError: mlflow`:
  - activate virtual env and reinstall requirements.
- `No threshold satisfies recall/precision constraints`:
  - relax constraints or use top-K policy.
- API loads wrong model:
  - explicitly set `MODEL_URI=models:/fraud_detector@production`.
- Queue build cannot load policy from MLflow:
  - ensure promoted model version has `eval_run_id` tag (promote with `--eval-run-id`).
- `docker compose up` starts only MLflow:
  - expected when no profile selected; use `--profile full|dev|ds|ci`.

## 10. What to send with the project

For an autonomous reviewer, provide:
- repository source code
- `README.md`
- `requirements.txt`
- `docker-compose.yml` and `docker/` files
- `configs/train_config.json`
- dataset instructions or dataset file at `data/raw/creditcard.csv`

