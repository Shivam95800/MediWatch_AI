"""Custom domain exceptions and uniform global FastAPI error handlers."""

from __future__ import annotations

import logging
from typing import Any

from fastapi import FastAPI, Request, status
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from starlette.exceptions import HTTPException as StarletteHTTPException

from app.core.logging import get_request_id

logger = logging.getLogger("mediwatch.errors")


class AppError(Exception):
    """Base structured exception mapped to the consistent API error envelope."""

    def __init__(
        self,
        message: str,
        *,
        code: str = "internal_error",
        status_code: int = status.HTTP_500_INTERNAL_SERVER_ERROR,
        details: dict[str, Any] | list[Any] | None = None,
    ) -> None:
        super().__init__(message)
        self.message = message
        self.code = code
        self.status_code = status_code
        self.details = details


class BadRequestError(AppError):
    """Raised when a client supplies a semantically invalid parameter or ID."""

    def __init__(self, message: str, details: dict[str, Any] | None = None) -> None:
        super().__init__(
            message,
            code="bad_request",
            status_code=status.HTTP_400_BAD_REQUEST,
            details=details,
        )


class NotFoundError(AppError):
    """Raised when a requested resource does not exist."""

    def __init__(self, message: str, details: dict[str, Any] | None = None) -> None:
        super().__init__(
            message,
            code="not_found",
            status_code=status.HTTP_404_NOT_FOUND,
            details=details,
        )


class ConflictError(AppError):
    """Raised on uniqueness conflicts (e.g., duplicate patient_code)."""

    def __init__(self, message: str, details: dict[str, Any] | None = None) -> None:
        super().__init__(
            message,
            code="conflict",
            status_code=status.HTTP_409_CONFLICT,
            details=details,
        )


class DatabaseUnavailableError(AppError):
    """Raised when MongoDB cannot be reached for a required operation."""

    def __init__(self, message: str = "Database is currently unavailable.") -> None:
        super().__init__(
            message,
            code="database_unavailable",
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
        )


class ModelNotAvailableError(AppError):
    """Fail loudly when no real trained artifact is loaded."""

    def __init__(self, model_name: str, reason: str = "No trained artifact loaded.") -> None:
        super().__init__(
            f"Model '{model_name}' is not available: {reason}",
            code="model_not_available",
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            details={"model_name": model_name, "reason": reason},
        )


_HTTP_422 = getattr(status, "HTTP_422_UNPROCESSABLE_CONTENT", 422)


class InsufficientWindowError(AppError):
    """Raised when a sequence model lacks enough readings for warm-up."""

    def __init__(self, model_name: str, have: int, required: int) -> None:
        super().__init__(
            f"Model '{model_name}' requires at least {required} readings (got {have}).",
            code="insufficient_window",
            status_code=_HTTP_422,
            details={"model_name": model_name, "have": have, "required": required},
        )


def build_error_response(
    *,
    code: str,
    message: str,
    status_code: int,
    details: dict[str, Any] | list[Any] | None = None,
    request: Request | None = None,
) -> JSONResponse:
    """Create a JSONResponse conforming to the uniform error envelope."""
    req_id = get_request_id()
    if req_id is None and request is not None:
        req_id = getattr(request.state, "request_id", None) or request.headers.get("X-Request-ID")
    body: dict[str, Any] = {
        "error": {
            "code": code,
            "message": message,
            "details": details if details is not None else {},
            "request_id": req_id,
        }
    }
    response = JSONResponse(status_code=status_code, content=body)
    if req_id is not None:
        response.headers.setdefault("X-Request-ID", req_id)
    return response


def register_exception_handlers(app: FastAPI) -> None:
    """Attach global exception handlers so all failures share one JSON format."""

    @app.exception_handler(AppError)
    async def handle_app_error(request: Request, exc: AppError) -> JSONResponse:
        return build_error_response(
            code=exc.code,
            message=exc.message,
            status_code=exc.status_code,
            details=exc.details,
            request=request,
        )

    @app.exception_handler(RequestValidationError)
    async def handle_validation_error(
        request: Request, exc: RequestValidationError
    ) -> JSONResponse:
        sanitized_errors = [
            {
                "loc": list(err.get("loc", ())),
                "msg": err.get("msg", "Invalid value"),
                "type": err.get("type", "value_error"),
            }
            for err in exc.errors()
        ]
        return build_error_response(
            code="validation_error",
            message="Request validation failed.",
            status_code=_HTTP_422,
            details={"fields": sanitized_errors},
            request=request,
        )

    @app.exception_handler(StarletteHTTPException)
    async def handle_http_exception(request: Request, exc: StarletteHTTPException) -> JSONResponse:
        code_map = {
            400: "bad_request",
            401: "unauthorized",
            403: "forbidden",
            404: "not_found",
            405: "method_not_allowed",
            409: "conflict",
            429: "rate_limited",
        }
        return build_error_response(
            code=code_map.get(exc.status_code, f"http_{exc.status_code}"),
            message=str(exc.detail),
            status_code=exc.status_code,
            request=request,
        )

    @app.exception_handler(Exception)
    async def handle_unexpected_error(request: Request, exc: Exception) -> JSONResponse:
        logger.exception("unhandled_exception", extra={"error_type": type(exc).__name__})
        # Never expose internal tracebacks to API clients.
        return build_error_response(
            code="internal_error",
            message="An unexpected internal error occurred.",
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            request=request,
        )
