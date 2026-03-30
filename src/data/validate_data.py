import os
import json
import pandas as pd

DATA_PATH = os.path.join("data", "raw", "creditcard.csv")
REPORT_PATH = os.path.join("configs", "data_validation_report.json")

EXPECTED_COLUMNS = ["Time", "Amount", "Class"] + [f"V{i}" for i in range(1, 29)]


def validate_schema(df: pd.DataFrame, report: dict):
    cols = list(df.columns)
    missing = [c for c in EXPECTED_COLUMNS if c not in cols]
    extra = [c for c in cols if c not in EXPECTED_COLUMNS]

    report["schema"] = {
        "expected_n_columns": len(EXPECTED_COLUMNS),
        "actual_n_columns": len(cols),
        "missing_columns": missing,
        "extra_columns": extra,
    }

    if missing:
        report["status"] = "FAIL"
        report["errors"].append(f"Colonnes manquantes: {missing}")


def validate_missing_values(df: pd.DataFrame, report: dict):
    na_counts = df.isna().sum().to_dict()
    total_na = int(df.isna().sum().sum())

    report["missing_values"] = {
        "total_missing": total_na,
        "missing_by_column": {k: int(v) for k, v in na_counts.items() if int(v) > 0},
    }

    # On tolère 0 valeurs manquantes sur ce dataset
    if total_na != 0:
        report["status"] = "FAIL"
        report["errors"].append(f"Valeurs manquantes détectées: total={total_na}")


def validate_target(df: pd.DataFrame, report: dict):
    if "Class" not in df.columns:
        report["status"] = "FAIL"
        report["errors"].append("Colonne cible 'Class' absente.")
        return

    unique = sorted(df["Class"].unique().tolist())
    counts = df["Class"].value_counts().to_dict()

    report["target"] = {
        "unique_values": unique,
        "counts": {str(k): int(v) for k, v in counts.items()},
    }

    # Doit être binaire {0,1}
    if set(unique) != {0, 1}:
        report["status"] = "FAIL"
        report["errors"].append(f"Valeurs inattendues dans 'Class': {unique}")

    # Ratio fraude (indicatif)
    fraud_ratio = counts.get(1, 0) / max(1, (counts.get(0, 0) + counts.get(1, 0)))
    report["target"]["fraud_ratio"] = fraud_ratio


def validate_basic_stats(df: pd.DataFrame, report: dict):
    # checks simples
    report["basic_stats"] = {
        "n_rows": int(df.shape[0]),
        "n_cols": int(df.shape[1]),
    }

    # Montant >= 0 (attendu)
    if "Amount" in df.columns:
        min_amount = float(df["Amount"].min())
        report["basic_stats"]["amount_min"] = min_amount
        if min_amount < 0:
            report["status"] = "FAIL"
            report["errors"].append(f"Amount négatif détecté (min={min_amount}).")

    # Time >= 0 (attendu)
    if "Time" in df.columns:
        min_time = float(df["Time"].min())
        report["basic_stats"]["time_min"] = min_time
        if min_time < 0:
            report["status"] = "FAIL"
            report["errors"].append(f"Time négatif détecté (min={min_time}).")


def main():
    report = {
        "status": "PASS",
        "errors": [],
        "data_path": DATA_PATH,
    }

    if not os.path.exists(DATA_PATH):
        report["status"] = "FAIL"
        report["errors"].append(f"Dataset introuvable: {DATA_PATH}")
        os.makedirs("configs", exist_ok=True)
        with open(REPORT_PATH, "w", encoding="utf-8") as f:
            json.dump(report, f, indent=2, ensure_ascii=False)
        print("❌ FAIL - dataset introuvable")
        raise SystemExit(1)

    df = pd.read_csv(DATA_PATH)

    validate_schema(df, report)
    validate_missing_values(df, report)
    validate_target(df, report)
    validate_basic_stats(df, report)

    os.makedirs("configs", exist_ok=True)
    with open(REPORT_PATH, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)

    if report["status"] == "PASS":
        print("✅ DATA VALIDATION: PASS")
        print(f"Rapport: {REPORT_PATH}")
    else:
        print("❌ DATA VALIDATION: FAIL")
        print("Erreurs:")
        for e in report["errors"]:
            print("-", e)
        print(f"Rapport: {REPORT_PATH}")
        raise SystemExit(1)


if __name__ == "__main__":
    main()