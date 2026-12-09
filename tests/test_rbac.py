import pytest

from app.rbac import resolve_allowed_roles, validate_role


def test_all_resolves_to_every_role():
    assert resolve_allowed_roles(["all"]) == [
        "intern",
        "engineer",
        "eng_manager",
        "finance",
        "hr",
    ]


def test_resolve_allowed_roles_deduplicates_and_sorts():
    assert resolve_allowed_roles(["engineer", "intern", "engineer"]) == [
        "engineer",
        "intern",
    ]


def test_resolve_allowed_roles_rejects_empty_and_unknown_roles():
    with pytest.raises(ValueError, match="must not be empty"):
        resolve_allowed_roles([])
    with pytest.raises(ValueError, match="unknown roles"):
        resolve_allowed_roles(["auditor"])


def test_resolve_allowed_roles_rejects_unknown_role_even_with_all():
    with pytest.raises(ValueError, match="unknown roles"):
        resolve_allowed_roles(["all", "auditor"])


def test_validate_role_rejects_unknown_role():
    validate_role("engineer")
    with pytest.raises(ValueError):
        validate_role("auditor")
