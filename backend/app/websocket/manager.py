"""In-memory WebSocket connection manager for live vitals and dashboard streams."""

from __future__ import annotations

import logging
from collections import defaultdict
from typing import Any

from fastapi import WebSocket

logger = logging.getLogger("mediwatch.ws")


class ConnectionManager:
    """Tracks active WebSocket clients per patient channel and dashboard channel."""

    def __init__(self) -> None:
        self._patient_channels: dict[str, set[WebSocket]] = defaultdict(set)
        self._dashboard_clients: set[WebSocket] = set()
        self._alert_clients: set[WebSocket] = set()

    async def connect_patient(self, patient_id: str, websocket: WebSocket) -> None:
        await websocket.accept()
        self._patient_channels[patient_id].add(websocket)
        logger.info(
            "ws_patient_connected",
            extra={
                "patient_id": patient_id,
                "connections": len(self._patient_channels[patient_id]),
            },
        )

    def disconnect_patient(self, patient_id: str, websocket: WebSocket) -> None:
        clients = self._patient_channels.get(patient_id)
        if not clients:
            return
        clients.discard(websocket)
        if not clients:
            self._patient_channels.pop(patient_id, None)
        logger.info("ws_patient_disconnected", extra={"patient_id": patient_id})

    async def connect_dashboard(self, websocket: WebSocket) -> None:
        await websocket.accept()
        self._dashboard_clients.add(websocket)
        logger.info("ws_dashboard_connected", extra={"connections": len(self._dashboard_clients)})

    def disconnect_dashboard(self, websocket: WebSocket) -> None:
        self._dashboard_clients.discard(websocket)
        logger.info("ws_dashboard_disconnected")

    async def _send_batch(
        self, clients: set[WebSocket], message: dict[str, Any]
    ) -> list[WebSocket]:
        dead: list[WebSocket] = []
        for ws in list(clients):
            try:
                await ws.send_json(message)
            except Exception:
                dead.append(ws)
        return dead

    async def broadcast_to_patient(self, patient_id: str, message: dict[str, Any]) -> None:
        """Broadcast a JSON envelope to all clients watching a given patient."""
        clients = self._patient_channels.get(patient_id)
        if not clients:
            return
        for ws in await self._send_batch(clients, message):
            self.disconnect_patient(patient_id, ws)

    async def broadcast_dashboard(self, message: dict[str, Any]) -> None:
        """Broadcast a lightweight JSON envelope to dashboard subscribers."""
        if not self._dashboard_clients:
            return
        for ws in await self._send_batch(self._dashboard_clients, message):
            self.disconnect_dashboard(ws)

    async def connect_alerts(self, websocket: WebSocket) -> None:
        await websocket.accept()
        self._alert_clients.add(websocket)
        logger.info("ws_alerts_connected", extra={"connections": len(self._alert_clients)})

    def disconnect_alerts(self, websocket: WebSocket) -> None:
        self._alert_clients.discard(websocket)
        logger.info("ws_alerts_disconnected")

    async def broadcast_alerts(self, message: dict[str, Any]) -> None:
        """Broadcast alert lifecycle events to fleet-wide `/ws/alerts` listeners."""
        if not self._alert_clients:
            return
        for ws in await self._send_batch(self._alert_clients, message):
            self.disconnect_alerts(ws)


ws_manager = ConnectionManager()
