"""Compare recent predicted-class proportions with the training-label baseline.

This is a prediction-mix shift proxy, not a substitute for comparing input-image
features or labels against a representative reference set.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from collections import Counter
from pathlib import Path
from typing import Any

CLASSES = ("plastic", "paper", "metal", "glass")


def load_entries(path: Path) -> list[Any]:
    """Read Cloud Logging JSON output or newline-delimited JSON records."""
    content = path.read_text(encoding="utf-8").lstrip("\ufeff")
    try:
        parsed = json.loads(content)
    except json.JSONDecodeError:
        parsed = [json.loads(line) for line in content.splitlines() if line.strip()]
    return parsed if isinstance(parsed, list) else [parsed]


def extract_predictions(entries: list[Any]) -> tuple[Counter[str], int]:
    """Extract known prediction labels and count records with unknown or missing labels."""
    counts: Counter[str] = Counter()
    ignored = 0
    for entry in entries:
        if not isinstance(entry, dict):
            ignored += 1
            continue
        payload = entry.get("jsonPayload", entry)
        if not isinstance(payload, dict) or payload.get("event") != "rwic_prediction":
            ignored += 1
            continue
        label = payload.get("predicted_class")
        if label not in CLASSES:
            ignored += 1
            continue
        counts[label] += 1
    return counts, ignored


def population_stability_index(
    baseline: dict[str, int], observed: Counter[str]
) -> tuple[float, dict[str, float], dict[str, float]]:
    """Calculate PSI with small count smoothing so absent classes remain finite."""
    smoothing = 0.5
    baseline_total = sum(baseline.values()) + smoothing * len(CLASSES)
    observed_total = sum(observed.values()) + smoothing * len(CLASSES)
    expected_rates = {label: (baseline[label] + smoothing) / baseline_total for label in CLASSES}
    observed_rates = {label: (observed[label] + smoothing) / observed_total for label in CLASSES}
    psi = sum(
        (observed_rates[label] - expected_rates[label])
        * math.log(observed_rates[label] / expected_rates[label])
        for label in CLASSES
    )
    return psi, expected_rates, observed_rates


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--predictions", type=Path, required=True, help="Cloud Logging JSON export")
    parser.add_argument(
        "--baseline",
        type=Path,
        default=Path("configs/drift_baseline.json"),
        help="Training class counts",
    )
    parser.add_argument("--psi-threshold", type=float, default=0.2)
    parser.add_argument("--min-samples", type=int, default=100)
    args = parser.parse_args()

    baseline_document = json.loads(args.baseline.read_text(encoding="utf-8"))
    baseline = baseline_document["class_counts"]["train"]
    missing = set(CLASSES) - set(baseline)
    if missing or any(baseline[label] <= 0 for label in CLASSES):
        parser.error(f"Baseline must have positive counts for all classes: {', '.join(CLASSES)}")

    counts, ignored_entries = extract_predictions(load_entries(args.predictions))
    sample_count = sum(counts.values())
    psi, expected_rates, observed_rates = population_stability_index(baseline, counts)
    enough_data = sample_count >= args.min_samples
    drift_detected = enough_data and psi >= args.psi_threshold
    result = {
        "status": "evaluated" if enough_data else "insufficient_data",
        "sample_count": sample_count,
        "ignored_entries": ignored_entries,
        "psi": round(psi, 6),
        "psi_threshold": args.psi_threshold,
        "drift_detected": drift_detected,
        "baseline_distribution": expected_rates,
        "observed_distribution": observed_rates,
        "interpretation": (
            "Prediction-class mix shift proxy; investigate input data and class mix before acting."
        ),
    }
    print(json.dumps(result, indent=2))
    if not enough_data:
        sys.exit(2)
    if drift_detected:
        sys.exit(1)


if __name__ == "__main__":
    main()
