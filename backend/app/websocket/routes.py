"""Native FastAPI WebSocket endpoints for real-time vitals monitoring."""

from __future__ import annotations

import json
import logging

from fastapi import APIRouter, Depends, WebSocket, WebSocketDisconnect

from app.api.v1.dependencies import get_vitals_service
from app.core.config import DISCLAIMER
from app.core.exceptions import AppError
from app.schemas.vitals import DataSourceEnum, WebSocketEnvelope
from app.services.vitals_service import VitalsService
from app.websocket.manager import ws_manager

logger = logging.getLogger("mediwatch.ws.routes")
router = APIRouter(tags=["websocket"])


def _envelope(event: str, payload: dict, data_source: DataSourceEnum) -> dict:
    return WebSocketEnvelope(
        event=event,
        data_source=data_source,
        disclaimer=DISCLAIMER,
        payload=payload,
    ).model_dump(mode="json")


@router.websocket("/ws/patients/{patient_id}")
async def stream_patient_vitals(
    websocket: WebSocket,
    patient_id: str,
    vitals_service: VitalsService = Depends(get_vitals_service),
) -> None:
    """Stream live vitals for a single patient with an initial snapshot on connect."""
    await ws_manager.connect_patient(patient_id, websocket)
    try:
        try:
            recent = await vitals_service.get_patient_vitals(patient_id, limit=30)
            source = recent[-1].data_source if recent else DataSourceEnum.SIMULATED
            snapshot_payload = {
                "patient_id": patient_id,
                "vitals": [r.model_dump(mode="json") for r in recent],
                "model_status": "unavailable",
            }
            await websocket.send_json(_envelope("snapshot", snapshot_payload, source))
        except AppError as exc:
            await websocket.send_json(
                _envelope(
                    "error", {"code": exc.code, "message": exc.message}, DataSourceEnum.SIMULATED
                )
            )
            await websocket.close(code=1008)
            return

        while True:
            raw = await websocket.receive_text()
            try:
                msg = json.loads(raw)
            except json.JSONDecodeError:
                continue
            if msg.get("event") == "ping":
                await websocket.send_json(_envelope("pong", {}, DataSourceEnum.SIMULATED))
    except WebSocketDisconnect:
        pass
    finally:
        ws_manager.disconnect_patient(patient_id, websocket)


@router.websocket("/ws/dashboard")
async def stream_dashboard(websocket: WebSocket) -> None:
    """Broadcast lightweight fleet-wide heartbeats to monitoring dashboard clients."""
    await ws_manager.connect_dashboard(websocket)
    try:
        await websocket.send_json(
            _envelope("connected", {"channel": "dashboard"}, DataSourceEnum.SIMULATED)
        )
        while True:
            raw = await websocket.receive_text()
            try:
                msg = json.loads(raw)
            except json.JSONDecodeError:
                continue
            if msg.get("event") == "ping":
                await websocket.send_json(_envelope("pong", {}, DataSourceEnum.SIMULATED))
    except WebSocketDisconnect:
        pass
    finally:
        ws_manager.disconnect_dashboard(websocket)


@router.websocket("/ws/alerts")
async def stream_alerts(websocket: WebSocket) -> None:
    """Broadcast fleet-wide alert created/updated notifications in real time."""
    await ws_manager.connect_alerts(websocket)
    try:
        await websocket.send_json(
            _envelope("connected", {"channel": "alerts"}, DataSourceEnum.SIMULATED)
        )
        while True:
            raw = await websocket.receive_text()
            try:
                msg = json.loads(raw)
            except json.JSONDecodeError:
                continue
            if msg.get("event") == "ping":
                await websocket.send_json(_envelope("pong", {}, DataSourceEnum.SIMULATED))
    except WebSocketDisconnect:
        pass
    finally:
        ws_manager.disconnect_alerts(websocket)
