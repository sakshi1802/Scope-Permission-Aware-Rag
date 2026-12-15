from pathlib import Path

import yaml

from app.ingest import load_chunks
from app.rbac import ROLES


ROOT = Path(__file__).resolve().parent.parent


def test_eval_questions_schema_and_real_doc_references():
    rows = yaml.safe_load(
        (ROOT / "eval" / "questions.yaml").read_text(encoding="utf-8")
    )
    assert len(rows) == 24
    chunks = load_chunks(ROOT / "docs")
    doc_ids = {chunk.doc_id for chunk in chunks}
    roles_by_doc = {}
    for chunk in chunks:
        roles_by_doc.setdefault(chunk.doc_id, set()).update(chunk.allowed_roles)
    groups = {"answer": 0, "abstain": 0, "restricted": 0}

    for row in rows:
        assert set(row).issubset(
            {"role", "question", "expected", "expected_doc_id", "restricted"}
        )
        assert row["role"] in ROLES
        assert isinstance(row["question"], str) and row["question"].strip()
        assert row["expected"] in {"answer", "abstain"}
        if row["expected"] == "answer":
            groups["answer"] += 1
            assert row["expected_doc_id"] in doc_ids
        else:
            groups["abstain"] += 1
        if row.get("restricted") is True:
            groups["restricted"] += 1
            assert row["expected"] == "abstain"
            assert row["expected_doc_id"] in doc_ids
            assert row["role"] not in roles_by_doc[row["expected_doc_id"]]

    assert groups == {"answer": 8, "abstain": 16, "restricted": 8}
