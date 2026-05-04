"""Regenerate reports/synthetic_maintenance_reports.csv.

Mirrors the synthetic-report logic in `pump_predictive_maintenance.ipynb` (Step 11)
but is reproducible (`--seed`) and configurable. Use this when you want a fuller
report database than the 2-row sample shipped with the repo.

Usage:
    python scripts/generate_reports.py
    python scripts/generate_reports.py --reports-per-machine 12 --seed 7
"""
from __future__ import annotations

import argparse
import random
from datetime import datetime, timedelta
from pathlib import Path

import pandas as pd


# (pump, machine_id) pairs are the ones the trained models actually saw —
# see outputs/metrics/per_machine_metrics.csv.
MACHINES = [
    ("pump1", "id_00"),
    ("pump3", "id_02"),
    ("pump3", "id_04"),
]

ISSUE_TEMPLATES = [
    {
        "issue_type": "Bearing wear",
        "technician_notes": "grinding noise, vibration increase, high-frequency sound",
        "repair_action": "Inspect and replace worn bearings. Check lubrication level.",
    },
    {
        "issue_type": "Cavitation",
        "technician_notes": "rattling sound, unstable flow, pressure fluctuation",
        "repair_action": "Check suction pressure, remove air pockets, inspect inlet blockage.",
    },
    {
        "issue_type": "Impeller damage",
        "technician_notes": "irregular rotation sound, reduced pumping efficiency, vibration",
        "repair_action": "Inspect impeller blades and replace damaged impeller if needed.",
    },
    {
        "issue_type": "Misalignment",
        "technician_notes": "continuous vibration, uneven mechanical noise, coupling wear",
        "repair_action": "Realign motor and pump shaft. Inspect coupling condition.",
    },
    {
        "issue_type": "Loose mounting",
        "technician_notes": "knocking sound, unstable vibration, machine movement",
        "repair_action": "Tighten mounting bolts and inspect base foundation.",
    },
    {
        "issue_type": "Seal leakage",
        "technician_notes": "abnormal friction sound, reduced pressure, visible leakage near seal",
        "repair_action": "Inspect seal area, replace damaged seal, verify installation pressure.",
    },
]


def generate(reports_per_machine: int, seed: int) -> pd.DataFrame:
    rng = random.Random(seed)
    today = datetime.now()
    rows = []
    for pump, machine_id in MACHINES:
        for i in range(1, reports_per_machine + 1):
            issue = rng.choice(ISSUE_TEMPLATES)
            date = (today - timedelta(days=rng.randint(5, 540))).strftime("%Y-%m-%d")
            rows.append({
                "report_id": f"{pump}_{machine_id}_report_{i:02d}",
                "pump": pump,
                "machine_id": machine_id,
                "date": date,
                "issue_type": issue["issue_type"],
                "technician_notes": issue["technician_notes"],
                "repair_action": issue["repair_action"],
                "downtime_hours": rng.choice([1, 2, 3, 4, 6, 8]),
                "severity": rng.choice(["Low", "Medium", "High"]),
            })
    df = pd.DataFrame(rows).sort_values(["pump", "machine_id", "date"]).reset_index(drop=True)
    return df


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reports-per-machine", type=int, default=10)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--out",
        type=Path,
        default=Path(__file__).resolve().parent.parent / "reports" / "synthetic_maintenance_reports.csv",
    )
    args = parser.parse_args()

    df = generate(args.reports_per_machine, args.seed)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(args.out, index=False)
    print(f"Wrote {len(df)} reports to {args.out}")


if __name__ == "__main__":
    main()
