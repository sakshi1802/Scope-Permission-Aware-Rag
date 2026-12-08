from app.rag import answer_question


class FakeHit:
    def __init__(self, hit_id, title, para, text, score):
        self.id = hit_id
        self.doc_title = title
        self.para = para
        self.text = text
        self.score = score


class FakeStore:
    def __init__(self, hits):
        self.hits = hits

    def search(self, question, role, top_k):
        return self.hits


def test_answer_includes_verified_citations():
    hit = FakeHit("policy#p1", "Policy", 1, "Use MFA.", 0.9)
    reply = '{"answer":"Use MFA.","citations":["policy#p1"]}'

    result = answer_question(
        "How should I secure my account?",
        "intern",
        FakeStore([hit]),
        lambda *_: reply,
    )

    assert result["abstained"] is False
    assert result["citations"][0]["text"] == "Use MFA."


def test_answer_abstains_without_relevant_context():
    result = answer_question("Secret question", "intern", FakeStore([]), lambda *_: "")
    assert result["abstained"] is True
    assert result["reason"] == "no_relevant_context"


def test_answer_rejects_citation_outside_retrieved_context():
    hit = FakeHit("policy#p1", "Policy", 1, "Use MFA.", 0.9)
    reply = '{"answer":"Use MFA.","citations":["missing#p1"]}'

    result = answer_question(
        "How do I log in?",
        "intern",
        FakeStore([hit]),
        lambda *_: reply,
    )

    assert result["abstained"] is True
    assert result["reason"] == "invalid_citation"
