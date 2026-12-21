"""Async CLI runner streaming labelled simulated vitals to the FastAPI backend."""

from __future__ import annotations

import argparse
import asyncio
import logging

import httpx

from app.schemas.vitals import ScenarioEnum
from app.simulator.generator import VitalsSimulator

logger = logging.getLogger("mediwatch.simulator")


async def stream_vitals(
    *,
    api_base_url: str,
    patient_id: str,
    scenario: ScenarioEnum,
    interval_seconds: float,
    steps: int,
    seed: int | None = None,
) -> None:
    """Post simulated vital ticks to `POST /api/v1/vitals` at a fixed cadence."""
    endpoint = f"{api_base_url.rstrip('/')}/vitals"
    sim = VitalsSimulator(
        patient_id=patient_id,
        scenario=scenario,
        total_steps=steps,
        seed=seed,
        step_seconds=interval_seconds,
    )

    async with httpx.AsyncClient(timeout=10.0) as client:
        for idx in range(steps):
            reading = sim.next_reading()
            response = await client.post(endpoint, json=reading)
            response.raise_for_status()
            logger.info(
                "simulated_vital_sent",
                extra={
                    "step": idx + 1,
                    "total_steps": steps,
                    "patient_id": patient_id,
                    "scenario": scenario.value,
                    "data_source": "simulated",
                    "status_code": response.status_code,
                },
            )
            if idx < steps - 1 and interval_seconds > 0:
                await asyncio.sleep(interval_seconds)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="MediWatch AI SIMULATED vitals streamer (not real patient data)."
    )
    parser.add_argument("--patient-id", required=True, help="Target MongoDB patient_id.")
    parser.add_argument(
        "--scenario",
        choices=[s.value for s in ScenarioEnum],
        default=ScenarioEnum.STABLE.value,
        help="Simulation scenario trajectory.",
    )
    parser.add_argument(
        "--api-url",
        default="http://localhost:8000/api/v1",
        help="Backend API v1 base URL.",
    )
    parser.add_argument("--interval", type=float, default=2.0, help="Seconds between readings.")
    parser.add_argument("--steps", type=int, default=60, help="Number of readings to send.")
    parser.add_argument("--seed", type=int, default=None, help="Optional RNG seed.")
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    asyncio.run(
        stream_vitals(
            api_base_url=args.api_url,
            patient_id=args.patient_id,
            scenario=ScenarioEnum(args.scenario),
            interval_seconds=args.interval,
            steps=args.steps,
            seed=args.seed,
        )
    )


if __name__ == "__main__":
    main()
