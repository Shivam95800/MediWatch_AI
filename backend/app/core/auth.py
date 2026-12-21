"""Optional JWT (HS256) and bcrypt password-hashing helpers.

Disabled by default (`ENABLE_AUTH=false`) for local portfolio demos.
When enabled, rejects the placeholder secret key loudly.
"""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from typing import Any

import bcrypt
import jwt
from fastapi import status

from app.core.exceptions import AppError

_PLACEHOLDER_SECRET = "CHANGE_ME_BEFORE_ENABLING_AUTH"


def assert_safe_jwt_secret(secret_key: str) -> None:
    """Refuse to sign/verify tokens with the insecure template secret."""
    if not secret_key or secret_key == _PLACEHOLDER_SECRET or len(secret_key) < 16:
        raise AppError(
            "JWT_SECRET_KEY must be set to a strong value (>=16 chars) when ENABLE_AUTH=true.",
            code="misconfigured_auth",
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
        )


def hash_password(plain_password: str) -> str:
    """Hash a plaintext password using bcrypt with random per-password salt."""
    salt = bcrypt.gensalt()
    return bcrypt.hashpw(plain_password.encode("utf-8"), salt).decode("utf-8")


def verify_password(plain_password: str, password_hash: str) -> bool:
    """Verify a plaintext password against a stored bcrypt hash."""
    try:
        return bcrypt.checkpw(
            plain_password.encode("utf-8"),
            password_hash.encode("utf-8"),
        )
    except ValueError:
        return False


def create_access_token(
    *,
    subject: str,
    email: str,
    role: str,
    secret_key: str,
    algorithm: str = "HS256",
    expire_minutes: int = 60,
) -> str:
    """Issue a signed JWT access token."""
    assert_safe_jwt_secret(secret_key)
    now = datetime.now(UTC)
    claims: dict[str, Any] = {
        "sub": subject,
        "email": email,
        "role": role,
        "iat": int(now.timestamp()),
        "exp": int((now + timedelta(minutes=expire_minutes)).timestamp()),
    }
    return jwt.encode(claims, secret_key, algorithm=algorithm)


def decode_access_token(
    token: str,
    *,
    secret_key: str,
    algorithm: str = "HS256",
) -> dict[str, Any]:
    """Validate and decode a signed JWT, raising 401 on expiry or tampering."""
    assert_safe_jwt_secret(secret_key)
    try:
        return jwt.decode(token, secret_key, algorithms=[algorithm])
    except jwt.ExpiredSignatureError as exc:
        raise AppError(
            "Access token has expired.",
            code="unauthorized",
            status_code=status.HTTP_401_UNAUTHORIZED,
        ) from exc
    except jwt.InvalidTokenError as exc:
        raise AppError(
            "Invalid access token.",
            code="unauthorized",
            status_code=status.HTTP_401_UNAUTHORIZED,
        ) from exc
