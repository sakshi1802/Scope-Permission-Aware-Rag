import os
import secrets
from datetime import datetime, timedelta, timezone

import jwt
from fastapi import Header, HTTPException
from pydantic import BaseModel

from app.rbac import ROLES, validate_role


class DemoUser(BaseModel):
    name: str
    email: str
    role: str

    @property
    def role_label(self) -> str:
        return ROLES[self.role]


# Demo-only identity store. Replace with a real identity provider before production.
DEMO_USERS = {
    user.email: user
    for user in (
        DemoUser(name="Ava Patel", email="ava@scope.dev", role="intern"),
        DemoUser(name="Noah Kim", email="noah@scope.dev", role="engineer"),
        DemoUser(name="Riley Morgan", email="riley@scope.dev", role="eng_manager"),
        DemoUser(name="Maya Chen", email="maya@scope.dev", role="finance"),
        DemoUser(name="Eli Rivera", email="eli@scope.dev", role="hr"),
    )
}

_jwt_secret: str | None = None
_token_ttl_minutes = 60


def initialize_auth() -> None:
    global _jwt_secret
    global _token_ttl_minutes

    secret = os.getenv("JWT_SECRET", "").strip()
    if not secret:
        if os.getenv("ENV", "").lower() != "dev":
            raise RuntimeError("JWT_SECRET must be set before starting the application")
        secret = secrets.token_urlsafe(32)
        print("Generated a temporary JWT secret for this development process.")
    _jwt_secret = secret

    try:
        _token_ttl_minutes = int(os.getenv("TOKEN_TTL_MINUTES", "60"))
    except ValueError as exc:
        raise RuntimeError("TOKEN_TTL_MINUTES must be a positive integer") from exc
    if _token_ttl_minutes < 1:
        raise RuntimeError("TOKEN_TTL_MINUTES must be a positive integer")


def _secret() -> str:
    if _jwt_secret is None:
        initialize_auth()
    assert _jwt_secret is not None
    return _jwt_secret


def public_user(user: DemoUser) -> dict[str, str]:
    return {
        "name": user.name,
        "email": user.email,
        "role": user.role,
        "role_label": user.role_label,
    }


def create_access_token(user: DemoUser) -> str:
    if _jwt_secret is None:
        initialize_auth()
    expires_at = datetime.now(timezone.utc) + timedelta(minutes=_token_ttl_minutes)
    return jwt.encode(
        {"sub": user.email, "role": user.role, "exp": expires_at},
        _secret(),
        algorithm="HS256",
    )


def current_user(authorization: str | None = Header(default=None)) -> DemoUser:
    unauthorized = HTTPException(
        status_code=401,
        detail="Missing, invalid, or expired bearer token",
        headers={"WWW-Authenticate": "Bearer"},
    )
    if not authorization:
        raise unauthorized

    scheme, separator, token = authorization.partition(" ")
    if not separator or scheme.lower() != "bearer" or not token.strip():
        raise unauthorized

    try:
        claims = jwt.decode(
            token.strip(),
            _secret(),
            algorithms=["HS256"],
            options={"require": ["sub", "role", "exp"]},
        )
        email = claims["sub"]
        role = validate_role(claims["role"])
        user = DEMO_USERS.get(email)
        if user is None or user.role != role:
            raise unauthorized
        return user
    except (jwt.InvalidTokenError, KeyError, TypeError, ValueError):
        raise unauthorized
