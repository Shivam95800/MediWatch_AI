"""Shared API schemas: error envelopes, health probe, pagination."""

from __future__ import annotations

from datetime import datetime
from typing import Any, Generic, Literal, TypeVar

from pydantic import BaseModel, Field

T = TypeVar("T")


class ErrorDetail(BaseModel):
    """Structured error body returned by all global exception handlers."""

    code: str
    message: str
    details: dict[str, Any] | list[Any] = Field(default_factory=dict)
    request_id: str | None = None


class ErrorEnvelope(BaseModel):
    """Top-level uniform JSON error envelope."""

    error: ErrorDetail


class PaginatedResponse(BaseModel, Generic[T]):
    """Generic paginated list response."""

    items: list[T]
    total: int = Field(ge=0)
    page: int = Field(ge=1)
    limit: int = Field(ge=1)
    pages: int = Field(ge=0)


class HealthResponse(BaseModel):
    """Health/readiness response schema."""

    status: Literal["ok", "degraded"]
    service: str
    version: str
    phase: str
    database: Literal["connected", "disconnected"]
    timestamp: datetime
    disclaimer: str
