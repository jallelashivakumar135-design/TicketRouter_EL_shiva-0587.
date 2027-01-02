import os
import json
import requests
import pandas as pd

from datetime import datetime, timezone
from evidently import Report
from evidently.presets import DataDriftPreset


# Deployed Render Backend API
API_URL = os.getenv(
    "TICKETROUTER_API_URL",
    "https://ticketrouter-el-shiva-0587.onrender.com/api/tickets"
)

REFERENCE_PATH = "reference_monitoring.csv"
REPORT_DIR = "reports"


def build_monitoring_features(
    df,
    text_column=None,
    queue_column="queue"
):
    """Create privacy-safe monitoring features."""

    if text_column:
        text = df[text_column].fillna("").astype(str)
    else:
        text = (
            df["subject"].fillna("").astype(str)
            + " "
            + df["description"].fillna("").astype(str)
        )

    return pd.DataFrame({
        "text_length": text.str.len().astype("float64"),
        "word_count": text.str.split().str.len().astype("float64"),
        "queue": df[queue_column].astype(str)
    })


def fetch_production_tickets():

    print("Connecting to deployed TicketRouter API...")
    print("API URL:", API_URL)

    response = requests.get(API_URL, timeout=120)

    print("HTTP Status:", response.status_code)

    response.raise_for_status()

    data = response.json()

    tickets = data.get("tickets", [])

    if not tickets:
        raise RuntimeError(
            "No production tickets available. "
            "Please submit tickets through deployed frontend."
        )

    print("Production tickets fetched:", len(tickets))

    return pd.DataFrame([
        {
            "subject": t.get("subject") or "",
            "description": t.get("description") or "",
            "queue": t.get("predicted_queue") or "Unknown"
        }
        for t in tickets
    ])


def run_monitoring():

    os.makedirs(REPORT_DIR, exist_ok=True)

    # Load reference monitoring dataset
    print("Loading reference monitoring dataset...")

    reference = pd.read_csv(REFERENCE_PATH)

    required_columns = {
        "text_length",
        "word_count",
        "queue"
    }

    if not required_columns.issubset(reference.columns):
        raise ValueError(
            f"Reference dataset missing columns: "
            f"{required_columns - set(reference.columns)}"
        )

    reference["text_length"] = reference[
        "text_length"
    ].astype("float64")

    reference["word_count"] = reference[
        "word_count"
    ].astype("float64")

    reference["queue"] = reference["queue"].astype(str)

    print("Reference records:", len(reference))

    # Fetch production tickets
    production_raw = fetch_production_tickets()

    # Build current monitoring features
    current = build_monitoring_features(production_raw)

    print("Current records:", len(current))

    # Run Evidently Data Drift Report
    print("Running Evidently Data Drift Monitoring...")

    report = Report([
        DataDriftPreset()
    ])

    snapshot = report.run(
        current_data=current,
        reference_data=reference
    )

    report_data = snapshot.dict()

    # Extract dataset drift metrics
    dataset_metric = next(
        m for m in report_data["metrics"]
        if m["metric_name"].startswith("DriftedColumnsCount")
    )

    drifted_count = int(
        dataset_metric["value"]["count"]
    )

    drift_share = float(
        dataset_metric["value"]["share"]
    )

    # Extract individual feature metrics
    features = []

    for metric in report_data["metrics"]:

        if metric["metric_name"].startswith("ValueDrift"):

            score = float(metric["value"])
            threshold = float(metric["config"]["threshold"])

            features.append({
                "feature": metric["config"]["column"],
                "method": metric["config"]["method"],
                "threshold": threshold,
                "drift_score": score,
                "drift_detected": bool(score > threshold)
            })

    # Determine monitoring status
    status = (
        "DRIFT DETECTED"
        if drift_share >= 0.5
        else "NORMAL"
    )

    output = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "status": status,
        "reference_records": len(reference),
        "current_records": len(current),
        "total_columns": len(features),
        "drifted_columns": drifted_count,
        "drift_share": drift_share,
        "features": features
    }

    # Save monitoring reports
    timestamp = datetime.now(timezone.utc).strftime(
        "%Y%m%d_%H%M%S"
    )

    json_path = f"{REPORT_DIR}/monitoring_status_{timestamp}.json"
    html_path = f"{REPORT_DIR}/drift_report_{timestamp}.html"

    with open(json_path, "w") as f:
        json.dump(output, f, indent=2)

    snapshot.save_html(html_path)

    print("\nMONITORING RESULTS")
    print(json.dumps(output, indent=2))

    print("\nHTML report:", html_path)
    print("JSON report:", json_path)

    return output


if __name__ == "__main__":
    run_monitoring()
