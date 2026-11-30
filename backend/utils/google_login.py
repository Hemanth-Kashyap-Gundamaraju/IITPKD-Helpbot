from google.auth.transport import requests as google_requests
from google.oauth2 import id_token

import config

# ---------------------------------------------------------------------------
# GLOBAL SETTINGS
# ---------------------------------------------------------------------------
# Allows a small clock difference (WSL clocks often drift a little).
CLOCK_SKEW_SECONDS = 10


def verify_google_credential(credential):
    """
    Description: Asks Google's library to check the login proof: the
        signature is real, it was made for OUR client id, and it is not
        expired. This is the step that makes the login safe.
    Inputs: credential (string from the Google button). Reads globals
        config.GOOGLE_CLIENT_ID, CLOCK_SKEW_SECONDS.
    Outputs: returns the claims (dict). Raises ValueError if the proof is
        not valid.
    Dependencies: uses google.oauth2.id_token.
    Utilities: called by asgi._verify_google_proof().
    """
    return id_token.verify_oauth2_token(
        credential,
        google_requests.Request(),
        config.GOOGLE_CLIENT_ID,
        clock_skew_in_seconds=CLOCK_SKEW_SECONDS,
    )