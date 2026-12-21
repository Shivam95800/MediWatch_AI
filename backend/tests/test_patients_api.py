"""API tests for Patient CRUD lifecycle and uniform error responses."""

from __future__ import annotations

from fastapi.testclient import TestClient


def _sample_patient(
    code: str = "DEMO-0001", name: str = "Alex Morgan", ward: str = "ICU-A"
) -> dict:
    return {
        "patient_code": code,
        "full_name": name,
        "age": 64,
        "sex": "F",
        "ward": ward,
        "bed": "Bed-04",
        "contact": {"name": "Demo Contact", "phone": "555-010-2000", "relationship": "Sibling"},
        "baseline_notes": "Synthetic demo record",
    }


def test_patient_crud_lifecycle(client: TestClient) -> None:
    # Create
    create_resp = client.post("/api/v1/patients", json=_sample_patient("demo-0001"))
    assert create_resp.status_code == 201
    created = create_resp.json()
    assert created["patient_code"] == "DEMO-0001"
    assert created["status"] == "active"
    assert created["is_synthetic"] is True
    patient_id = created["id"]

    # Read
    get_resp = client.get(f"/api/v1/patients/{patient_id}")
    assert get_resp.status_code == 200
    assert get_resp.json()["full_name"] == "Alex Morgan"

    # Update
    patch_resp = client.patch(
        f"/api/v1/patients/{patient_id}",
        json={"ward": "ICU-B", "age": 65},
    )
    assert patch_resp.status_code == 200
    assert patch_resp.json()["ward"] == "ICU-B"
    assert patch_resp.json()["age"] == 65

    # Soft archive (DELETE)
    del_resp = client.delete(f"/api/v1/patients/{patient_id}")
    assert del_resp.status_code == 200
    assert del_resp.json()["status"] == "archived"

    # Still retrievable for historical audit
    after = client.get(f"/api/v1/patients/{patient_id}")
    assert after.status_code == 200
    assert after.json()["status"] == "archived"


def test_duplicate_patient_code_returns_409_envelope(client: TestClient) -> None:
    first = client.post("/api/v1/patients", json=_sample_patient("DEMO-100"))
    assert first.status_code == 201

    dup = client.post("/api/v1/patients", json=_sample_patient("demo-100"))
    assert dup.status_code == 409
    body = dup.json()
    assert body["error"]["code"] == "conflict"
    assert body["error"]["request_id"]


def test_invalid_and_missing_patient_ids(client: TestClient) -> None:
    bad = client.get("/api/v1/patients/not-an-object-id")
    assert bad.status_code == 400
    assert bad.json()["error"]["code"] == "bad_request"

    missing = client.get("/api/v1/patients/507f1f77bcf86cd799439011")
    assert missing.status_code == 404
    assert missing.json()["error"]["code"] == "not_found"


def test_list_patients_filtering_search_and_pagination(client: TestClient) -> None:
    client.post("/api/v1/patients", json=_sample_patient("DEMO-1", "Alice One", ward="ICU-A"))
    client.post("/api/v1/patients", json=_sample_patient("DEMO-2", "Bob Two", ward="ICU-B"))
    third = client.post(
        "/api/v1/patients", json=_sample_patient("DEMO-3", "Alice Three", ward="ICU-A")
    ).json()
    client.delete(f"/api/v1/patients/{third['id']}")

    page1 = client.get("/api/v1/patients?page=1&limit=2")
    assert page1.status_code == 200
    assert page1.json()["total"] == 3
    assert len(page1.json()["items"]) == 2
    assert page1.json()["pages"] == 2

    active_icu_a = client.get("/api/v1/patients?status=active&ward=ICU-A")
    assert active_icu_a.status_code == 200
    assert active_icu_a.json()["total"] == 1
    assert active_icu_a.json()["items"][0]["patient_code"] == "DEMO-1"

    search = client.get("/api/v1/patients?q=bob")
    assert search.status_code == 200
    assert search.json()["total"] == 1
    assert search.json()["items"][0]["patient_code"] == "DEMO-2"


def test_validation_error_uses_consistent_envelope(client: TestClient) -> None:
    resp = client.post("/api/v1/patients", json={"patient_code": "X", "age": -5, "sex": "Z"})
    assert resp.status_code == 422
    body = resp.json()
    assert body["error"]["code"] == "validation_error"
    assert body["error"]["details"]["fields"]
    assert body["error"]["request_id"]
