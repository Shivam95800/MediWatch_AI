"""REST endpoints for patient history reports and downloadable CSV/JSON exports."""

from __future__ import annotations

from datetime import datetime
from typing import Literal

from fastapi import APIRouter, Depends, Query
from fastapi.responses import Response

from app.api.v1.dependencies import get_report_service
from app.core.config import DISCLAIMER
from app.schemas.common import ErrorEnvelope
from app.schemas.report import PatientReportSummary
from app.services.report_service import ReportService, render_vitals_csv

router = APIRouter(prefix="/reports", tags=["reports"])


@router.get(
    "/patients/{patient_id}/summary",
    response_model=PatientReportSummary,
    responses={
        400: {"model": ErrorEnvelope, "description": "Invalid patient_id"},
        404: {"model": ErrorEnvelope, "description": "Patient not found"},
    },
)
async def get_patient_report_summary(
    patient_id: str,
    start: datetime | None = Query(default=None, alias="from"),
    end: datetime | None = Query(default=None, alias="to"),
    limit: int = Query(default=1000, ge=1, le=2000),
    service: ReportService = Depends(get_report_service),
) -> PatientReportSummary:
    """Return aggregated patient history summary with statistics and disclaimer."""
    return await service.build_summary(patient_id, start=start, end=end, limit=limit)


@router.get(
    "/patients/{patient_id}/export",
    responses={
        400: {"model": ErrorEnvelope, "description": "Invalid patient_id"},
        404: {"model": ErrorEnvelope, "description": "Patient not found"},
    },
)
async def export_patient_report(
    patient_id: str,
    export_format: Literal["csv", "json"] = Query(default="csv", alias="format"),
    start: datetime | None = Query(default=None, alias="from"),
    end: datetime | None = Query(default=None, alias="to"),
    limit: int = Query(default=1000, ge=1, le=2000),
    service: ReportService = Depends(get_report_service),
) -> Response:
    """Download patient history report as CSV or JSON with embedded disclaimer."""
    summary = await service.build_summary(patient_id, start=start, end=end, limit=limit)
    safe_code = summary.patient_code.replace(" ", "_")

    if export_format == "json":
        content = summary.model_dump_json(indent=2)
        return Response(
            content=content,
            media_type="application/json",
            headers={
                "Content-Disposition": f'attachment; filename="mediwatch_{safe_code}_report.json"',
                "X-MediWatch-Disclaimer": DISCLAIMER,
            },
        )

    csv_text = render_vitals_csv(summary)
    return Response(
        content=csv_text,
        media_type="text/csv; charset=utf-8",
        headers={
            "Content-Disposition": f'attachment; filename="mediwatch_{safe_code}_report.csv"',
            "X-MediWatch-Disclaimer": DISCLAIMER,
        },
    )
