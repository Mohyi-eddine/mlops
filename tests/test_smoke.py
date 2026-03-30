import subprocess
import sys
from pathlib import Path

from src.api.app import app


ROOT = Path(__file__).resolve().parents[1]


def run_help(script_path: str):
    completed = subprocess.run(
        [sys.executable, script_path, "--help"],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    assert completed.returncode == 0, completed.stderr
    assert "usage:" in completed.stdout.lower()


def test_train_cli_help():
    run_help("src/models/train.py")


def test_evaluate_cli_help():
    run_help("src/evaluation/evaluate.py")


def test_api_app_import():
    assert app.title == "Fraud Detection API"
