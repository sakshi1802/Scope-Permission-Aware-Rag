from pathlib import Path

from app.ingest import (
    CHUNK_OVERLAP_CHARS,
    MAX_CHUNK_CHARS,
    load_chunks,
    parse_doc,
)
from app.rbac import ROLES


def test_parse_doc_splits_paragraphs(tmp_path):
    path = tmp_path / "policy.md"
    path.write_text(
        "---\n"
        "title: Test Policy\n"
        "allowed_roles: [engineer, intern]\n"
        "---\n"
        "First paragraph.\n\n"
        "Second paragraph.",
        encoding="utf-8",
    )

    chunks = parse_doc(path)

    assert [chunk.id for chunk in chunks] == ["policy#p1", "policy#p2"]
    assert chunks[0].doc_title == "Test Policy"
    assert chunks[0].allowed_roles == ("engineer", "intern")


def test_handbook_adaptations_are_available_to_all_roles():
    docs_dir = Path(__file__).resolve().parent.parent / "docs"
    chunks = load_chunks(docs_dir)
    adaptations = [
        chunk for chunk in chunks
        if chunk.doc_id in {"remote-work-policy", "communication-guide"}
    ]

    assert {chunk.doc_id for chunk in adaptations} == {
        "remote-work-policy",
        "communication-guide",
    }
    assert all(chunk.allowed_roles == tuple(ROLES) for chunk in adaptations)


def test_confidential_documents_have_role_scoped_access():
    docs_dir = Path(__file__).resolve().parent.parent / "docs"
    chunks = load_chunks(docs_dir)
    access_by_doc = {}
    for chunk in chunks:
        access_by_doc.setdefault(chunk.doc_id, set(chunk.allowed_roles))

    assert access_by_doc["confidential-finance-plan"] == {"finance", "eng_manager"}
    assert access_by_doc["confidential-people-plan"] == {"hr", "eng_manager"}
    assert access_by_doc["confidential-product-roadmap"] == {"engineer", "eng_manager"}


def test_heading_is_added_to_embedding_text_not_display_text(tmp_path):
    path = tmp_path / "heading-policy.md"
    path.write_text(
        "---\ntitle: Heading Policy\nallowed_roles: [intern]\n---\n"
        "# Work arrangements\n\nEmployees may work remotely.\n",
        encoding="utf-8",
    )

    chunk = parse_doc(path)[0]

    assert chunk.text == "Employees may work remotely."
    assert chunk.embedding_text == (
        "Heading Policy\nWork arrangements\nEmployees may work remotely."
    )


def test_oversized_paragraph_splits_with_stable_ids_and_overlap(tmp_path):
    paragraph = " ".join(
        f"Sentence {index:03d} carries enough context." for index in range(80)
    )
    path = tmp_path / "long-policy.md"
    path.write_text(
        "---\ntitle: Long Policy\nallowed_roles: [intern]\n---\n"
        f"# Details\n\n{paragraph}\n",
        encoding="utf-8",
    )

    chunks = parse_doc(path)
    repeated_chunks = parse_doc(path)

    embedding_parts = [chunk.embedding_text.splitlines()[-1] for chunk in chunks]

    assert len(chunks) > 1
    assert all(len(part) <= MAX_CHUNK_CHARS for part in embedding_parts)
    assert all(chunk.text == paragraph for chunk in chunks)
    assert [chunk.id for chunk in chunks] == [
        f"long-policy#p1.{index}" for index in range(1, len(chunks) + 1)
    ]
    assert [chunk.id for chunk in chunks] == [
        chunk.id for chunk in repeated_chunks
    ]
    assert (
        embedding_parts[0][-CHUNK_OVERLAP_CHARS:].strip() in embedding_parts[1]
    )
