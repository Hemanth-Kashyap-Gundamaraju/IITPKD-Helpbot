"""
Description: Unit tests for backend.utils.auth_utils. Plain dicts are used
    instead of a real Google login, so no network is needed.
"""
import pytest
import config
from backend.utils.auth_utils import build_user_id, is_allowed_email, is_allowed_login

STUDENT_DOMAIN = "smail.iitpkd.ac.in"
STUDENT_EMAIL = f"student@{STUDENT_DOMAIN}"


def _use_student_domain_only(monkeypatch):
    monkeypatch.setattr(config, "AUTH_ALLOWED_EMAIL_DOMAINS", (STUDENT_DOMAIN,))
    monkeypatch.setattr(config, "AUTH_REQUIRE_HOSTED_DOMAIN", True)


def _good_claims(**changes):
    claims = {"email": STUDENT_EMAIL, "email_verified": True, "hd": STUDENT_DOMAIN, "sub": "12345"}
    claims.update(changes)
    return claims


def test_student_email_is_allowed(monkeypatch):
    _use_student_domain_only(monkeypatch)
    assert is_allowed_email(STUDENT_EMAIL) is True


def test_email_check_ignores_capital_letters_and_spaces(monkeypatch):
    _use_student_domain_only(monkeypatch)
    assert is_allowed_email("  Student@SMAIL.IITPKD.AC.IN ") is True


def test_other_domains_are_refused(monkeypatch):
    _use_student_domain_only(monkeypatch)
    assert is_allowed_email("student@gmail.com") is False


def test_look_alike_and_sub_domains_are_refused(monkeypatch):
    _use_student_domain_only(monkeypatch)
    assert is_allowed_email(f"student@evil-{STUDENT_DOMAIN}") is False
    assert is_allowed_email(f"student@{STUDENT_DOMAIN}.evil.com") is False
    assert is_allowed_email(f"student@x.{STUDENT_DOMAIN}") is False


def test_broken_emails_are_refused(monkeypatch):
    _use_student_domain_only(monkeypatch)
    for bad_email in [None, "", "no-at-sign", f"@{STUDENT_DOMAIN}", "student@", f"a@b@{STUDENT_DOMAIN}"]:
        assert is_allowed_email(bad_email) is False


def test_staff_domain_can_be_added_by_setting(monkeypatch):
    _use_student_domain_only(monkeypatch)
    assert is_allowed_email("prof@iitpkd.ac.in") is False
    assert is_allowed_email("prof@iitpkd.ac.in", allowed_domains=(STUDENT_DOMAIN, "iitpkd.ac.in")) is True


def test_good_login_is_allowed(monkeypatch):
    _use_student_domain_only(monkeypatch)
    assert is_allowed_login(_good_claims()) is True


def test_unverified_email_is_refused(monkeypatch):
    _use_student_domain_only(monkeypatch)
    assert is_allowed_login(_good_claims(email_verified=False)) is False
    assert is_allowed_login(_good_claims(email_verified="true")) is False


def test_wrong_hosted_domain_is_refused(monkeypatch):
    _use_student_domain_only(monkeypatch)
    assert is_allowed_login(_good_claims(hd="gmail.com")) is False
    assert is_allowed_login(_good_claims(hd=None)) is False


def test_hosted_domain_check_can_be_switched_off(monkeypatch):
    _use_student_domain_only(monkeypatch)
    monkeypatch.setattr(config, "AUTH_REQUIRE_HOSTED_DOMAIN", False)
    assert is_allowed_login(_good_claims(hd=None)) is True


def test_user_id_comes_from_google_id_not_email():
    assert build_user_id(_good_claims()) == "g_12345"


def test_missing_google_id_raises_an_error():
    with pytest.raises(ValueError):
        build_user_id({"email": STUDENT_EMAIL})