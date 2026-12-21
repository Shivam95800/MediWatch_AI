"""REST endpoints controlling the optional in-app SIMULATED vitals streamer."""

from __future__ import annotations

from fastapi import APIRouter, Depends, status

from app.api.v1.dependencies import get_vitals_service, require_auth_if_enabled
from app.core.config import Settings, get_settings
from app.core.exceptions import AppError, NotFoundError
from app.schemas.common import ErrorEnvelope
from app.schemas.simulator import SimulatorControlRequest, SimulatorStatusResponse
from app.services.vitals_service import VitalsService
from app.simulator.manager import simulator_manager

router = APIRouter(prefix="/simulator", tags=["simulator"])


@router.get("/status", response_model=SimulatorStatusResponse)
async def get_simulator_status(
    settings: Settings = Depends(get_settings),
) -> SimulatorStatusResponse:
    """Report whether simulator control API is enabled and list running streams."""
    return SimulatorStatusResponse(
        enabled=settings.enable_simulator_api,
        sessions=simulator_manager.list_statuses(),
    )


@router.post(
    "/control",
    response_model=SimulatorStatusResponse,
    responses={
        403: {"model": ErrorEnvelope, "description": "ENABLE_SIMULATOR_API is false"},
        404: {"model": ErrorEnvelope, "description": "Patient not found"},
    },
)
async def control_simulator(
    payload: SimulatorControlRequest,
    settings: Settings = Depends(get_settings),
    vitals_service: VitalsService = Depends(get_vitals_service),
    _user: dict | None = Depends(require_auth_if_enabled),
) -> SimulatorStatusResponse:
    """Start, switch scenario, or stop a simulated vitals stream for a demo patient."""
    if not settings.enable_simulator_api:
        raise AppError(
            "Simulator control API is disabled. Set ENABLE_SIMULATOR_API=true to enable.",
            code="forbidden",
            status_code=status.HTTP_403_FORBIDDEN,
        )

    if payload.action == "stop":
        await simulator_manager.stop(payload.patient_id)
    else:
        # Validate patient exists before launching a background stream.
        await vitals_service.get_patient_vitals(payload.patient_id, limit=1)
        try:
            await simulator_manager.start(
                patient_id=payload.patient_id,
                scenario=payload.scenario,
                interval_seconds=payload.interval_seconds,
                total_steps=payload.total_steps,
                vitals_service=vitals_service,
                seed=payload.seed,
            )
        except NotFoundError:
            raise

    return SimulatorStatusResponse(
        enabled=True,
        sessions=simulator_manager.list_statuses(),
    )
