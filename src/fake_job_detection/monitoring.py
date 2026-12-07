"""Evidently data drift report generator comparing production logs against reference data."""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path

import pandas as pd
from evidently import Report
from evidently.presets import DataDriftPreset

logger = logging.getLogger(__name__)

MONITORED_COLUMNS = [
    "telecommuting",
    "has_company_logo",
    "has_questions",
    "employment_type",
    "required_experience",
    "required_education",
    "industry",
]


def generate_drift_report(
    reference_path: str | Path = "data/processed/reference.csv",
    current_log_path: str | Path = "monitoring/predictions.jsonl",
    output_html: str | Path = "monitoring/drift_report.html",
    output_json: str | Path = "monitoring/drift_summary.json",
) -> dict:
    """Run Evidently DataDriftPreset and save HTML + JSON summary reports."""
    ref_df = pd.read_csv(reference_path)
    log_path = Path(current_log_path)
    if not log_path.exists():
        raise FileNotFoundError(f"Prediction log not found at {log_path}")

    records = [
        json.loads(line)
        for line in log_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    if not records:
        raise ValueError(
            "Prediction log is empty; send requests to /predict before running drift check."
        )

    cur_df = pd.DataFrame(records)
    cols = [c for c in MONITORED_COLUMNS if c in ref_df.columns and c in cur_df.columns]

    report = Report([DataDriftPreset()])
    snapshot = report.run(current_data=cur_df[cols], reference_data=ref_df[cols])

    html_path = Path(output_html)
    html_path.parent.mkdir(parents=True, exist_ok=True)
    snapshot.save_html(str(html_path))

    result_dict = snapshot.dict()
    summary = {
        "n_reference": len(ref_df),
        "n_current": len(cur_df),
        "monitored_columns": cols,
        "report_metrics_count": len(result_dict.get("metrics", [])),
    }
    json_path = Path(output_json)
    json_path.parent.mkdir(parents=True, exist_ok=True)
    json_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    logger.info("Drift report saved to %s", html_path)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate Evidently data drift report.")
    parser.add_argument("--reference", default="data/processed/reference.csv")
    parser.add_argument("--current", default="monitoring/predictions.jsonl")
    parser.add_argument("--output-html", default="monitoring/drift_report.html")
    parser.add_argument("--output-json", default="monitoring/drift_summary.json")
    args = parser.parse_args()
    generate_drift_report(args.reference, args.current, args.output_html, args.output_json)


if __name__ == "__main__":
    main()
