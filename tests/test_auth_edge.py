import base64
import json
import time

import jwt
import pytest

from app.auth import initialize_auth


PROTECTED_REQUESTS = (
    ("get", "/api/me", None),
    ("get", "/api/docs", None),
    ("post", "/api/ask", {"question": "What is the policy?"}),
)


def _request(client, method, path, body, headers):
    return getattr(client, method)(
        path,
        headers=headers,
        **({"json": body} if body is not None else {}),
    )


def _signed(secret, claims):
    return jwt.encode(claims, secret, algorithm="HS256")


def _alg_none_token(claims):
    header = base64.urlsafe_b64encode(
        json.dumps({"alg": "none", "typ": "JWT"}).encode()
    ).rstrip(b"=").decode()
    payload = base64.urlsafe_b64encode(
        json.dumps(claims).encode()
    ).rstrip(b"=").decode()
    return f"{header}.{payload}."


@pytest.mark.parametrize("method,path,body", PROTECTED_REQUESTS)
@pytest.mark.parametrize(
    "authorization",
    [
        "Bearer",
        "Basic abc",
        "Bearer ",
        "bearer",
        "Digest abc",
    ],
)
def test_malformed_bearer_headers_are_401(api_client, method, path, body, authorization):
    response = _request(
        api_client,
        method,
        path,
        body,
        {"Authorization": authorization},
    )
    assert response.status_code == 401
    assert response.headers["www-authenticate"] == "Bearer"


@pytest.mark.parametrize("method,path,body", PROTECTED_REQUESTS)
@pytest.mark.parametrize("kind", ["alg_none", "wrong_secret"])
def test_unsigned_or_wrongly_signed_tokens_are_401(
    api_client, kind, method, path, body
):
    claims = {
        "sub": "ava@scope.dev",
        "role": "intern",
        "exp": int(time.time()) + 300,
    }
    token = (
        _alg_none_token(claims)
        if kind == "alg_none"
        else _signed("different-secret", claims)
    )
    response = _request(
        api_client,
        method,
        path,
        body,
        {"Authorization": f"Bearer {token}"},
    )
    assert response.status_code == 401


@pytest.mark.parametrize("method,path,body", PROTECTED_REQUESTS)
@pytest.mark.parametrize("missing_claim", ["sub", "role", "exp"])
def test_missing_required_claim_is_401(
    api_client, missing_claim, method, path, body
):
    claims = {
        "sub": "ava@scope.dev",
        "role": "intern",
        "exp": int(time.time()) + 300,
    }
    claims.pop(missing_claim)
    token = _signed("test-only-signing-secret-1234567890", claims)
    response = _request(
        api_client,
        method,
        path,
        body,
        {"Authorization": f"Bearer {token}"},
    )
    assert response.status_code == 401


@pytest.mark.parametrize("method,path,body", PROTECTED_REQUESTS)
def test_unknown_role_claim_is_401(api_client, method, path, body):
    token = _signed(
        "test-only-signing-secret-1234567890",
        {
            "sub": "ava@scope.dev",
            "role": "auditor",
            "exp": int(time.time()) + 300,
        },
    )
    response = _request(
        api_client,
        method,
        path,
        body,
        {"Authorization": f"Bearer {token}"},
    )
    assert response.status_code == 401


def test_missing_jwt_secret_fails_startup_outside_dev(monkeypatch):
    monkeypatch.delenv("JWT_SECRET", raising=False)
    monkeypatch.setenv("ENV", "production")
    with pytest.raises(
        RuntimeError,
        match="JWT_SECRET must be set before starting the application",
    ):
        initialize_auth()


def test_missing_jwt_secret_generates_temp_secret_in_dev(monkeypatch):
    monkeypatch.delenv("JWT_SECRET", raising=False)
    monkeypatch.setenv("ENV", "dev")
    initialize_auth()


def test_token_ttl_is_respected(monkeypatch):
    monkeypatch.setenv("JWT_SECRET", "test-only-signing-secret-1234567890")
    monkeypatch.setenv("TOKEN_TTL_MINUTES", "5")
    initialize_auth()

    from app.auth import DEMO_USERS, create_access_token

    token = create_access_token(DEMO_USERS["ava@scope.dev"])
    claims = jwt.decode(
        token,
        "test-only-signing-secret-1234567890",
        algorithms=["HS256"],
    )
    remaining = claims["exp"] - int(time.time())
    assert 290 <= remaining <= 300
