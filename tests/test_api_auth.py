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
