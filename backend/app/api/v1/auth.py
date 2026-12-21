"""Optional JWT authentication REST endpoints (gated by ENABLE_AUTH=true)."""

from __future__ import annotations

from typing import Any

from fastapi import APIRouter, Depends, Header, status

from app.api.v1.dependencies import get_auth_service
from app.core.auth import decode_access_token
from app.core.config import Settings, get_settings
from app.core.exceptions import AppError
from app.schemas.auth import LoginRequest, TokenResponse, UserRegisterRequest, UserResponse
from app.schemas.common import ErrorEnvelope
from app.services.auth_service import AuthService

router = APIRouter(prefix="/auth", tags=["auth"])


def _ensure_auth_enabled(settings: Settings) -> None:
    if not settings.enable_auth:
        raise AppError(
            "Authentication is disabled. Set ENABLE_AUTH=true and a strong JWT_SECRET_KEY.",
            code="forbidden",
            status_code=status.HTTP_403_FORBIDDEN,
        )


@router.post(
    "/register",
    response_model=UserResponse,
    status_code=status.HTTP_201_CREATED,
    responses={
        403: {"model": ErrorEnvelope, "description": "Auth disabled"},
        409: {"model": ErrorEnvelope, "description": "Email already exists"},
    },
)
async def register_user(
    payload: UserRegisterRequest,
    settings: Settings = Depends(get_settings),
    service: AuthService = Depends(get_auth_service),
) -> UserResponse:
    """Create a demo user account with a bcrypt-hashed password."""
    _ensure_auth_enabled(settings)
    return await service.register(payload)


@router.post(
    "/login",
    response_model=TokenResponse,
    responses={
        401: {"model": ErrorEnvelope, "description": "Invalid credentials"},
        403: {"model": ErrorEnvelope, "description": "Auth disabled"},
    },
)
async def login_user(
    payload: LoginRequest,
    settings: Settings = Depends(get_settings),
    service: AuthService = Depends(get_auth_service),
) -> TokenResponse:
    """Verify credentials and issue a signed HS256 JWT bearer token."""
    _ensure_auth_enabled(settings)
    return await service.login(payload)


@router.get(
    "/me",
    responses={
        401: {"model": ErrorEnvelope, "description": "Missing or invalid bearer token"},
        403: {"model": ErrorEnvelope, "description": "Auth disabled"},
    },
)
async def get_me(
    authorization: str | None = Header(default=None),
    settings: Settings = Depends(get_settings),
) -> dict[str, Any]:
    """Return decoded claims from the active bearer token."""
    _ensure_auth_enabled(settings)
    if not authorization or not authorization.lower().startswith("bearer "):
        raise AppError(
            "Missing Bearer access token.",
            code="unauthorized",
            status_code=status.HTTP_401_UNAUTHORIZED,
        )
    token = authorization.split(" ", 1)[1].strip()
    claims = decode_access_token(
        token,
        secret_key=settings.jwt_secret_key,
        algorithm=settings.jwt_algorithm,
    )
    return {"id": claims.get("sub"), "email": claims.get("email"), "role": claims.get("role")}
