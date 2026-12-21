"""Seed three clearly fictional demo patients via the MediWatch AI REST API."""

from __future__ import annotations

import argparse
import sys

import httpx

DEMO_PATIENTS = [
    {
        "patient_code": "DEMO-0001",
        "full_name": "Alex Morgan (Fictional)",
        "age": 64,
        "sex": "F",
        "ward": "Demo-ICU-A",
        "bed": "Bed-01",
        "baseline_notes": "Synthetic demo patient — stable scenario",
        "is_synthetic": True,
    },
    {
        "patient_code": "DEMO-0002",
        "full_name": "Jordan Patel (Fictional)",
        "age": 72,
        "sex": "M",
        "ward": "Demo-ICU-A",
        "bed": "Bed-02",
        "baseline_notes": "Synthetic demo patient — gradual deterioration scenario",
        "is_synthetic": True,
    },
    {
        "patient_code": "DEMO-0003",
        "full_name": "Sam Rivera (Fictional)",
        "age": 48,
        "sex": "O",
        "ward": "Demo-ICU-B",
        "bed": "Bed-03",
        "baseline_notes": "Synthetic demo patient — sudden event scenario",
        "is_synthetic": True,
    },
]


def main() -> None:
    parser = argparse.ArgumentParser(description="Seed fictional demo patients via REST API.")
    parser.add_argument("--api-url", default="http://localhost:8000/api/v1")
    args = parser.parse_args()

    url = f"{args.api_url.rstrip('/')}/patients"
    with httpx.Client(timeout=10.0) as client:
        for patient in DEMO_PATIENTS:
            resp = client.post(url, json=patient)
            if resp.status_code == 201:
                print(f"Created {patient['patient_code']} -> id={resp.json()['id']}")
            elif resp.status_code == 409:
                print(f"Skipped {patient['patient_code']} (already exists)")
            else:
                print(
                    f"Failed {patient['patient_code']}: HTTP {resp.status_code} {resp.text}",
                    file=sys.stderr,
                )
                raise SystemExit(1)


if __name__ == "__main__":
    main()
