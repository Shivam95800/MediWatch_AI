"""Unit tests for optional JWT + bcrypt authentication helpers and AuthService."""

from __future__ import annotations

import asyncio
import sys
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pytest

BACKEND_DIR = Path(__file__).resolve().parents[1]
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from app.core.auth import (  # noqa: E402
    create_access_token,
    decode_access_token,
    hash_password,
    verify_password,
)
from app.core.config import Settings  # noqa: E402
from app.core.exceptions import AppError, ConflictError  # noqa: E402
from app.schemas.auth import LoginRequest, UserRegisterRequest, UserRoleEnum  # noqa: E402
from app.services.auth_service import AuthService  # noqa: E402

STRONG_SECRET = "unit-test-super-strong-jwt-secret-key-123456"


class _FakeUserRepo:
    def __init__(self) -> None:
        self._users: dict[str, dict[str, Any]] = {}
        self._seq = 1

    async def create(self, data: dict[str, Any]) -> dict[str, Any]:
        email = data["email"]
        if email in self._users:
            raise ConflictError("Duplicate email")
        doc = {
            **data,
            "id": f"user-{self._seq}",
            "is_active": True,
            "created_at": datetime.now(UTC),
        }
        self._seq += 1
        self._users[email] = doc
        return dict(doc)

    async def get_by_email(self, email: str) -> dict[str, Any] | None:
        doc = self._users.get(email.strip().lower())
        return dict(doc) if doc else None


def test_bcrypt_hash_and_verify() -> None:
    hashed = hash_password("SecurePass!2026")
    assert hashed != "SecurePass!2026"
    assert verify_password("SecurePass!2026", hashed) is True
    assert verify_password("WrongPassword", hashed) is False


def test_jwt_create_decode_and_reject_placeholder_secret() -> None:
    with pytest.raises(AppError) as exc_info:
        create_access_token(
            subject="u1",
            email="demo@example.com",
            role="operator",
            secret_key="CHANGE_ME_BEFORE_ENABLING_AUTH",
        )
    assert exc_info.value.code == "misconfigured_auth"

    token = create_access_token(
        subject="u1",
        email="demo@example.com",
        role="operator",
        secret_key=STRONG_SECRET,
        expire_minutes=5,
    )
    claims = decode_access_token(token, secret_key=STRONG_SECRET)
    assert claims["sub"] == "u1"
    assert claims["email"] == "demo@example.com"
    assert claims["role"] == "operator"

    with pytest.raises(AppError) as bad:
        decode_access_token(token + "tampered", secret_key=STRONG_SECRET)
    assert bad.value.status_code == 401


def test_auth_service_register_duplicate_login_and_bad_password() -> None:
    async def _run() -> None:
        settings = Settings(enable_auth=True, jwt_secret_key=STRONG_SECRET)
        svc = AuthService(_FakeUserRepo(), settings)  # type: ignore[arg-type]

        user = await svc.register(
            UserRegisterRequest(
                email="  Nurse@Example.LOCAL ",
                password="StrongPassword99",
                role=UserRoleEnum.OPERATOR,
            )
        )
        assert user.email == "nurse@example.local"
        assert "password_hash" not in user.model_dump()

        with pytest.raises(ConflictError):
            await svc.register(
                UserRegisterRequest(email="nurse@example.local", password="StrongPassword99")
            )

        tok = await svc.login(
            LoginRequest(email="nurse@example.local", password="StrongPassword99")
        )
        assert tok.token_type == "bearer"
        assert tok.user.id == user.id

        with pytest.raises(AppError) as bad_login:
            await svc.login(LoginRequest(email="nurse@example.local", password="nope"))
        assert bad_login.value.status_code == 401

    asyncio.run(_run())
