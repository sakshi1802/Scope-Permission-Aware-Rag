def test_login_issues_token_for_current_user(api_client, login):
    session = login(api_client, "maya@scope.dev")

    response = api_client.get(
        "/api/me", headers={"Authorization": f"Bearer {session['token']}"}
    )

    assert response.status_code == 200
    assert response.json() == session["user"]
    assert session["user"]["role"] == "finance"


def test_docs_and_retrieval_are_scoped_to_authenticated_role(api_client, login, role_facts):
    session = login(api_client, "ava@scope.dev")
    headers = {"Authorization": f"Bearer {session['token']}"}

    documents = api_client.get("/api/docs", headers=headers)
    answer = api_client.post(
        "/api/ask",
        headers=headers,
        json={"question": f"The intern reference marker is {role_facts['intern']}."},
    )
    restricted = api_client.post(
        "/api/ask",
        headers=headers,
        json={"question": f"The finance reference marker is {role_facts['finance']}."},
    )

    assert documents.status_code == 200
    assert documents.json() == [
        {"id": "intern", "title": "Synthetic intern memo"}
    ]
    role_query = api_client.get("/api/docs?role=finance", headers=headers)
    assert role_query.json() == documents.json()
    assert answer.status_code == 200
    assert [citation["id"] for citation in answer.json()["citations"]] == [
        "intern#p1"
    ]
    prompt_context = api_client.generator.calls[0][1].split("<question>")[0]
    assert 'id="intern#p1"' in prompt_context
    assert 'id="finance#p1"' not in prompt_context
    assert role_facts["finance"] not in prompt_context
    assert restricted.status_code == 200
    assert restricted.json()["abstained"] is True
    assert restricted.json()["reason"] == "no_relevant_context"
    assert len(api_client.generator.calls) == 1


def test_ask_rejects_client_supplied_role(api_client, login):
    session = login(api_client)
    response = api_client.post(
        "/api/ask",
        headers={"Authorization": f"Bearer {session['token']}"},
        json={"question": "What is the policy?", "role": "finance"},
    )

    assert response.status_code == 422


def test_protected_endpoints_reject_missing_bearer_token(api_client):
    response = api_client.get("/api/me")

    assert response.status_code == 401
    assert response.headers["www-authenticate"] == "Bearer"


def test_login_rejects_unknown_demo_user(api_client):
    response = api_client.post("/api/login", json={"email": "unknown@scope.dev"})

    assert response.status_code == 401


def test_protected_endpoint_rejects_tampered_token(api_client, login):
    token = login(api_client)["token"]
    replacement = "A" if token[-1] != "A" else "B"
    tampered_token = token[:-1] + replacement

    response = api_client.get(
        "/api/me", headers={"Authorization": f"Bearer {tampered_token}"}
    )

    assert response.status_code == 401


def test_protected_endpoint_rejects_expired_token(api_client):
    import time

    import jwt

    token = jwt.encode(
        {"sub": "ava@scope.dev", "role": "intern", "exp": int(time.time()) - 1},
        "test-only-signing-secret-1234567890",
        algorithm="HS256",
    )

    response = api_client.get(
        "/api/me", headers={"Authorization": f"Bearer {token}"}
    )

    assert response.status_code == 401


def test_protected_endpoint_rejects_role_mismatch_in_signed_token(api_client):
    import time

    import jwt

    token = jwt.encode(
        {"sub": "ava@scope.dev", "role": "finance", "exp": int(time.time()) + 60},
        "test-only-signing-secret-1234567890",
        algorithm="HS256",
    )

    response = api_client.get(
        "/api/me", headers={"Authorization": f"Bearer {token}"}
    )

    assert response.status_code == 401
