"""Pydantic v2 schemas for optional JWT authentication."""

from __future__ import annotations

import re
from datetime import datetime
from enum import StrEnum

from pydantic import BaseModel, ConfigDict, Field, field_validator

_EMAIL_RE = re.compile(r"^[^@\s]+@[^@\s]+\.[^@\s]+$")


class UserRoleEnum(StrEnum):
    """Basic demo roles."""

    VIEWER = "viewer"
    OPERATOR = "operator"
    ADMIN = "admin"


class UserRegisterRequest(BaseModel):
    """Payload to create a local demo user account."""

    model_config = ConfigDict(str_strip_whitespace=True, extra="forbid")

    email: str = Field(min_length=5, max_length=120)
    password: str = Field(min_length=8, max_length=128)
    role: UserRoleEnum = UserRoleEnum.OPERATOR

    @field_validator("email", mode="before")
    @classmethod
    def normalize_email(cls, value: object) -> object:
        return value.strip().lower() if isinstance(value, str) else value

    @field_validator("email")
    @classmethod
    def validate_email(cls, value: str) -> str:
        if not _EMAIL_RE.match(value):
            raise ValueError("Invalid email address format.")
        return value


class LoginRequest(BaseModel):
    """Credentials submitted to `/api/v1/auth/login`."""

    model_config = ConfigDict(str_strip_whitespace=True, extra="forbid")

    email: str = Field(min_length=5, max_length=120)
    password: str = Field(min_length=1, max_length=128)

    @field_validator("email", mode="before")
    @classmethod
    def normalize_email(cls, value: object) -> object:
        return value.strip().lower() if isinstance(value, str) else value


class UserResponse(BaseModel):
    """Safe user profile (never exposes password hash)."""

    id: str
    email: str
    role: UserRoleEnum
    is_active: bool = True
    created_at: datetime


class TokenResponse(BaseModel):
    """Signed JWT bearer token response."""

    access_token: str
    token_type: str = "bearer"
    expires_in_minutes: int
    user: UserResponse
