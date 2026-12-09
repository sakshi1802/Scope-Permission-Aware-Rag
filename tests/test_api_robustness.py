import app.main


def test_question_validation_rejects_whitespace_and_oversized_input(api_client, login):
    session = login(api_client)
    headers = {"Authorization": f"Bearer {session['token']}"}

    whitespace = api_client.post(
        "/api/ask", headers=headers, json={"question": " \t\n "}
    )
    oversized = api_client.post(
        "/api/ask", headers=headers, json={"question": "x" * 501}
    )

    assert whitespace.status_code == 422
    assert oversized.status_code == 422


def test_model_failure_returns_generic_response_without_internal_details(
    api_client, login, monkeypatch
):
    session = login(api_client)

    def fail(*args, **kwargs):
        raise RuntimeError("private-provider-detail")

    monkeypatch.setattr(app.main, "answer_question", fail)
    response = api_client.post(
        "/api/ask",
        headers={"Authorization": f"Bearer {session['token']}"},
        json={"question": "The intern reference marker is copper comet."},
    )

    assert response.status_code == 503
    assert response.json() == {
        "detail": "The model is unavailable right now. Please try again."
    }
    assert "private-provider-detail" not in response.text


def test_rate_limit_is_per_user_and_returns_retry_after(rate_limited_client, login):
    intern = login(rate_limited_client, "ava@scope.dev")
    engineer = login(rate_limited_client, "noah@scope.dev")
    question = {"question": "The intern reference marker is copper comet."}

    first = rate_limited_client.post(
        "/api/ask",
        headers={"Authorization": f"Bearer {intern['token']}"},
        json=question,
    )
    limited = rate_limited_client.post(
        "/api/ask",
        headers={"Authorization": f"Bearer {intern['token']}"},
        json=question,
    )
    other_user = rate_limited_client.post(
        "/api/ask",
        headers={"Authorization": f"Bearer {engineer['token']}"},
        json=question,
    )

    assert first.status_code == 200
    assert limited.status_code == 429
    assert int(limited.headers["retry-after"]) >= 1
    assert other_user.status_code == 200
