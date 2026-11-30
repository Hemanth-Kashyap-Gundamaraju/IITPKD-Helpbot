import config

# ---------------------------------------------------------------------------
# GLOBAL SETTINGS
# ---------------------------------------------------------------------------
EMAIL_SEPARATOR = "@"
EMAIL_PART_COUNT = 2

# Names of the fields inside Google's login proof
CLAIM_EMAIL = "email"
CLAIM_EMAIL_VERIFIED = "email_verified"
CLAIM_HOSTED_DOMAIN = "hd"
CLAIM_USER_ID = "sub"

# Our own user ids start with this, so we can add other login types later.
USER_ID_PREFIX = "g_"
MISSING_USER_ID_MESSAGE = "The login proof has no user id."


def _normalize_email(email):
    """
    Description: Makes an email lower case and removes spaces around it.
    Inputs: email (string or None).
    Outputs: returns a string ("" if there was nothing).
    Dependencies: none.
    Utilities: called by _split_email().
    """
    return (email or "").strip().lower()


def _split_email(email):
    """
    Description: Cuts an email into (name, domain). An email with no "@",
        two "@", an empty name or an empty domain is not valid.
    Inputs: email (string or None). Reads globals EMAIL_SEPARATOR,
        EMAIL_PART_COUNT.
    Outputs: returns a tuple (name, domain), or None if not valid.
    Dependencies: calls _normalize_email().
    Utilities: called by _get_email_domain().
    """
    parts = _normalize_email(email).split(EMAIL_SEPARATOR)
    if len(parts) != EMAIL_PART_COUNT or not parts[0] or not parts[1]:
        return None
    return parts[0], parts[1]


def _get_email_domain(email):
    """
    Description: Reads the domain part of an email.
    Inputs: email (string or None).
    Outputs: returns a string ("" if the email is not valid).
    Dependencies: calls _split_email().
    Utilities: called by is_allowed_email() and _has_matching_hosted_domain().
    """
    parts = _split_email(email)
    return parts[1] if parts else ""


def is_allowed_email(email, allowed_domains=None):
    """
    Description: Checks that the email domain is EXACTLY one of the allowed
        domains. Look-alikes like evil-smail.iitpkd.ac.in and sub-domains
        are refused.
    Inputs: email (string or None), allowed_domains (tuple or None, which
        means use the setting). Reads global config.AUTH_ALLOWED_EMAIL_DOMAINS.
    Outputs: returns True/False.
    Dependencies: calls _get_email_domain().
    Utilities: called by is_allowed_login().
    """
    domains = config.AUTH_ALLOWED_EMAIL_DOMAINS if allowed_domains is None else allowed_domains
    domain = _get_email_domain(email)
    return bool(domain) and domain in domains


def _is_email_verified(claims):
    """
    Description: Checks that Google says the email is verified. Only the
        real boolean True counts (the text "true" is not accepted).
    Inputs: claims (dict). Reads global CLAIM_EMAIL_VERIFIED.
    Outputs: returns True/False.
    Dependencies: none.
    Utilities: called by is_allowed_login().
    """
    return claims.get(CLAIM_EMAIL_VERIFIED) is True


def _has_matching_hosted_domain(claims):
    """
    Description: Checks that Google says the account belongs to the same
        domain as the email. This check can be switched off in config.
    Inputs: claims (dict). Reads globals CLAIM_HOSTED_DOMAIN, CLAIM_EMAIL,
        config.AUTH_REQUIRE_HOSTED_DOMAIN.
    Outputs: returns True/False.
    Dependencies: calls _get_email_domain().
    Utilities: called by is_allowed_login().
    """
    if not config.AUTH_REQUIRE_HOSTED_DOMAIN:
        return True
    hosted_domain = (claims.get(CLAIM_HOSTED_DOMAIN) or "").strip().lower()
    return hosted_domain == _get_email_domain(claims.get(CLAIM_EMAIL))


def is_allowed_login(claims):
    """
    Description: The one yes/no question: may this Google login proof enter?
        All three checks must pass.
    Inputs: claims (dict from the verified Google proof).
    Outputs: returns True/False.
    Dependencies: calls _is_email_verified(), is_allowed_email(),
        _has_matching_hosted_domain().
    Utilities: will be called by the /auth/google route.
    """
    return (
        _is_email_verified(claims)
        and is_allowed_email(claims.get(CLAIM_EMAIL))
        and _has_matching_hosted_domain(claims)
    )


def build_user_id(claims):
    """
    Description: Makes our own user id from Google's fixed id (the "sub"
        field). We never use the email as the id, because an email can
        change or be given to someone else later.
    Inputs: claims (dict). Reads globals CLAIM_USER_ID, USER_ID_PREFIX,
        MISSING_USER_ID_MESSAGE.
    Outputs: returns a string like "g_1234567890".
    Dependencies: none. Raises ValueError if the id is missing.
    Utilities: will be called by the /auth/google route.
    """
    google_id = str(claims.get(CLAIM_USER_ID) or "").strip()
    if not google_id:
        raise ValueError(MISSING_USER_ID_MESSAGE)
    return f"{USER_ID_PREFIX}{google_id}"