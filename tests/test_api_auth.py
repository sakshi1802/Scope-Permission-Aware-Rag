def test_login_issues_token_for_current_user(api_client, login):
    session = login(api_client, "maya@scope.dev")

    response = api_client.get(
        "/api/me", headers={"Authorization": f"Bearer {session['token']}"}
    )

    assert response.status_code == 200
    assert response.json() == session["user"]
    assert session["user"]["role"] == "finance"
