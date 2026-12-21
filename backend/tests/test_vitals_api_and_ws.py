"""API & WebSocket tests for vitals ingestion, history, and real-time streaming."""

from __future__ import annotations

from fastapi.testclient import TestClient

from app.core.config import DISCLAIMER


def _create_patient(client: TestClient, code: str = "DEMO-WS-1") -> str:
    resp = client.post(
        "/api/v1/patients",
        json={"patient_code": code, "full_name": "Demo Stream", "age": 55, "sex": "M"},
    )
    assert resp.status_code == 201
    return resp.json()["id"]


def test_ingest_and_query_vitals_history(client: TestClient) -> None:
    patient_id = _create_patient(client, "DEMO-VIT-1")
    payload = {
        "patient_id": patient_id,
        "data_source": "simulated",
        "scenario": "stable",
        "hr": 78.0,
        "spo2": 98.0,
        "temp_c": 36.7,
        "rr": 14.0,
        "sys_bp": 118.0,
        "dias_bp": 76.0,
    }
    resp = client.post("/api/v1/vitals", json=payload)
    assert resp.status_code == 201
    saved = resp.json()
    assert saved["data_source"] == "simulated"
    assert saved["map_mmhg"] == 90.0
    assert saved["disclaimer"] == DISCLAIMER

    history = client.get(f"/api/v1/patients/{patient_id}/vitals?limit=10")
    assert history.status_code == 200
    assert len(history.json()) == 1
    assert history.json()[0]["hr"] == 78.0


def test_ingest_rejects_unknown_patient_and_bad_physiology(client: TestClient) -> None:
    missing = client.post(
        "/api/v1/vitals",
        json={"patient_id": "507f1f77bcf86cd799439011", "hr": 80.0},
    )
    assert missing.status_code == 404
    assert missing.json()["error"]["code"] == "not_found"

    invalid = client.post(
        "/api/v1/vitals",
        json={"patient_id": "507f1f77bcf86cd799439011", "spo2": 15.0},
    )
    assert invalid.status_code == 422
    assert invalid.json()["error"]["code"] == "validation_error"


def test_batch_ingestion_tracks_rejected_unknown_patients(client: TestClient) -> None:
    patient_id = _create_patient(client, "DEMO-BAT-1")
    resp = client.post(
        "/api/v1/vitals/batch",
        json={
            "readings": [
                {"patient_id": patient_id, "hr": 74.0, "spo2": 98.0},
                {"patient_id": "507f1f77bcf86cd799439011", "hr": 80.0},
            ]
        },
    )
    assert resp.status_code == 201
    assert resp.json()["accepted"] == 1
    assert resp.json()["rejected"] == 1


def test_websocket_snapshot_ping_and_live_broadcast(client: TestClient) -> None:
    patient_id = _create_patient(client, "DEMO-WS-2")
    with client.websocket_connect(f"/ws/patients/{patient_id}") as ws:
        snapshot = ws.receive_json()
        assert snapshot["event"] == "snapshot"
        assert snapshot["data_source"] == "simulated"
        assert snapshot["disclaimer"] == DISCLAIMER
        assert snapshot["payload"]["model_status"] == "unavailable"

        ws.send_json({"event": "ping"})
        pong = ws.receive_json()
        assert pong["event"] == "pong"

        ingest = client.post(
            "/api/v1/vitals",
            json={
                "patient_id": patient_id,
                "data_source": "simulated",
                "scenario": "sudden_event",
                "hr": 136.0,
                "spo2": 87.5,
            },
        )
        assert ingest.status_code == 201

        live_frame = ws.receive_json()
        assert live_frame["event"] == "vital_reading"
        assert live_frame["data_source"] == "simulated"
        assert live_frame["payload"]["hr"] == 136.0
        assert live_frame["payload"]["spo2"] == 87.5
