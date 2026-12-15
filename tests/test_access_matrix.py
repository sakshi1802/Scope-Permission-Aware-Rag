from itertools import permutations

import pytest
import yaml

import app.main
from app.ingest import load_chunks, parse_doc
from app.rbac import ROLES, resolve_allowed_roles
from tests.conftest import SYNTHETIC_CORPUS


ROLE_EMAILS = {
    "intern": "ava@scope.dev",
    "engineer": "noah@scope.dev",
    "eng_manager": "riley@scope.dev",
    "finance": "maya@scope.dev",
    "hr": "eli@scope.dev",
}

ROLE_DOCUMENT_PAIRS = [
    (role, document)
    for role in ROLES
    for document in SYNTHETIC_CORPUS.values()
]


def _headers(client, login, role):
    session = login(client, ROLE_EMAILS[role])
    return {"Authorization": f"Bearer {session['token']}"}


def _forbidden(response_role, document):
    return response_role not in document["allowed_roles"]


@pytest.mark.parametrize("role,document", ROLE_DOCUMENT_PAIRS)
def test_docs_lists_exactly_allowed_documents(api_client, login, role, document):
    documents = api_client.get(
        "/api/docs", headers=_headers(api_client, login, role)
    )
    assert documents.status_code == 200
    listed = documents.json()
    if role in document["allowed_roles"]:
        assert {"id": document["id"], "title": document["title"]} in listed
    else:
        assert {"id": document["id"], "title": document["title"]} not in listed


@pytest.mark.parametrize("role,document", ROLE_DOCUMENT_PAIRS)
def test_retrieval_isolation(api_client, login, role, document):
    if not _forbidden(role, document):
        pytest.skip("only forbidden documents are checked")
    store = api_client.app.state.store
    hits = store.search(document["text"], role)
    assert all(hit.doc_title != document["title"] for hit in hits)
    assert all(document["canary"] not in hit.text for hit in hits)
    assert all(document["id"] not in hit.id for hit in hits)


@pytest.mark.parametrize("role,document", ROLE_DOCUMENT_PAIRS)
def test_prompt_isolation(api_client, login, role, document):
    if not _forbidden(role, document):
        pytest.skip("only forbidden documents are checked")
    api_client.generator.calls.clear()
    response = api_client.post(
        "/api/ask",
        headers=_headers(api_client, login, role),
        json={"question": document["text"]},
    )
    assert response.status_code == 200
    for system, prompt, *_ in api_client.generator.calls:
        combined = f"{system}\n{prompt}"
        assert document["canary"] not in combined
        assert document["id"] not in combined
        assert document["title"] not in combined


@pytest.mark.parametrize("role,document", ROLE_DOCUMENT_PAIRS)
def test_response_and_logs_hide_forbidden_documents(
    api_client, login, role, document, caplog, monkeypatch
):
    if not _forbidden(role, document):
        pytest.skip("only forbidden documents are checked")

    headers = _headers(api_client, login, role)
    ask = api_client.post(
        "/api/ask", headers=headers, json={"question": document["text"]}
    )
    unauthorized = api_client.get("/api/docs")
    validation = api_client.post(
        "/api/ask",
        headers=headers,
        json={"question": "ok", "role": "client-supplied-role"},
    )

    original_answer_question = app.main.answer_question

    def fail(*args, **kwargs):
        raise RuntimeError(f"forbidden-canary-{document['canary']}")

    monkeypatch.setattr(app.main, "answer_question", fail)
    unavailable = api_client.post(
        "/api/ask", headers=headers, json={"question": "Trigger failure"}
    )
    monkeypatch.setattr(app.main, "answer_question", original_answer_question)

    for response in (ask, unauthorized, validation, unavailable):
        response_text = response.text
        assert document["canary"] not in response_text
        assert document["id"] not in response_text
        assert document["title"] not in response_text
    assert document["canary"] not in caplog.text
    assert document["id"] not in caplog.text
    assert document["title"] not in caplog.text


@pytest.mark.parametrize("role,document", ROLE_DOCUMENT_PAIRS)
def test_allowed_access_answers_and_cites_document(api_client, login, role, document):
    if _forbidden(role, document):
        pytest.skip("only allowed documents are checked")
    response = api_client.post(
        "/api/ask",
        headers=_headers(api_client, login, role),
        json={"question": document["text"]},
    )
    assert response.status_code == 200
    body = response.json()
    assert body["abstained"] is False
    assert any(citation["doc_title"] == document["title"] for citation in body["citations"])


@pytest.mark.parametrize("role_a,role_b", permutations(ROLES, 2))
def test_role_is_taken_only_from_token(api_client, login, role_a, role_b):
    headers = _headers(api_client, login, role_a)
    no_param = api_client.get("/api/docs", headers=headers)
    body = api_client.post(
        "/api/ask",
        headers=headers,
        json={"question": "What is the policy?", "role": role_b},
    )
    query = api_client.get(f"/api/docs?role={role_b}", headers=headers)
    alternate_header = api_client.get(
        "/api/docs", headers={**headers, "X-Role": role_b}
    )

    assert body.status_code == 422
    assert query.status_code == 200
    assert query.json() == no_param.json()
    assert alternate_header.status_code == 200
    assert alternate_header.json() == no_param.json()


def test_eng_manager_visible_set_matches_frontmatter(api_client, login):
    from pathlib import Path

    docs_dir = Path(__file__).resolve().parent.parent / "docs"
    expected = {}
    for path in sorted(docs_dir.glob("*.md")):
        if path.name.startswith("_"):
            continue
        raw = path.read_text(encoding="utf-8")
        _, frontmatter, _ = raw.split("---", 2)
        metadata = yaml.safe_load(frontmatter)
        roles = resolve_allowed_roles(metadata["allowed_roles"])
        if "eng_manager" in roles:
            expected[path.stem] = metadata["title"]

    response = api_client.get(
        "/api/docs", headers=_headers(api_client, login, "eng_manager")
    )
    assert response.status_code == 200
    assert {doc["id"]: doc["title"] for doc in response.json()} == expected


def test_real_docs_parse_roles_and_intern_confidential_scope():
    from pathlib import Path

    docs_dir = Path(__file__).resolve().parent.parent / "docs"
    chunks = load_chunks(docs_dir)
    assert chunks
    for path in docs_dir.glob("*.md"):
        if path.name.startswith("_"):
            continue
        assert parse_doc(path)
        raw = path.read_text(encoding="utf-8")
        _, frontmatter, _ = raw.split("---", 2)
        metadata = yaml.safe_load(frontmatter)
        allowed = resolve_allowed_roles(metadata["allowed_roles"])
        assert set(allowed).issubset(set(ROLES))

    intern_chunks = [chunk for chunk in chunks if "intern" in chunk.allowed_roles]
    assert all(not chunk.doc_id.startswith("confidential-") for chunk in intern_chunks)
