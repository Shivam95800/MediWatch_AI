"""Optional authentication service (register, bcrypt login, JWT issuance)."""

from __future__ import annotations

from typing import TYPE_CHECKING

from fastapi import status

from app.core.auth import create_access_token, hash_password, verify_password
from app.core.config import Settings
from app.core.exceptions import AppError, ConflictError
from app.schemas.auth import LoginRequest, TokenResponse, UserRegisterRequest, UserResponse

if TYPE_CHECKING:
    from app.db.repositories.user_repository import UserRepository


class AuthService:
    """Coordinates user registration, bcrypt verification, and JWT issuance."""

    def __init__(self, repository: UserRepository, settings: Settings) -> None:
        self._repo = repository
        self._settings = settings

    async def register(self, payload: UserRegisterRequest) -> UserResponse:
        existing = await self._repo.get_by_email(payload.email)
        if existing is not None:
            raise ConflictError(
                f"User '{payload.email}' already exists.",
                details={"email": payload.email},
            )
        created = await self._repo.create(
            {
                "email": payload.email,
                "password_hash": hash_password(payload.password),
                "role": payload.role.value,
            }
        )
        return UserResponse.model_validate(created)

    async def login(self, payload: LoginRequest) -> TokenResponse:
        user = await self._repo.get_by_email(payload.email)
        if user is None or not verify_password(payload.password, user.get("password_hash", "")):
            raise AppError(
                "Invalid email or password.",
                code="unauthorized",
                status_code=status.HTTP_401_UNAUTHORIZED,
            )
        if not user.get("is_active", True):
            raise AppError(
                "User account is inactive.",
                code="forbidden",
                status_code=status.HTTP_403_FORBIDDEN,
            )
        token = create_access_token(
            subject=user["id"],
            email=user["email"],
            role=user["role"],
            secret_key=self._settings.jwt_secret_key,
            algorithm=self._settings.jwt_algorithm,
            expire_minutes=self._settings.jwt_expire_minutes,
        )
        return TokenResponse(
            access_token=token,
            expires_in_minutes=self._settings.jwt_expire_minutes,
            user=UserResponse.model_validate(user),
        )
