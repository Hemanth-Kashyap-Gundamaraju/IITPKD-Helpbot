from datetime import datetime, timezone, timedelta
import config

# ---------------------------------------------------------------------------
# GLOBAL SETTINGS
# ---------------------------------------------------------------------------
INSTITUTE_TIMEZONE = timezone(timedelta(minutes=config.TIMEZONE_OFFSET_MINUTES))
TIME_FORMAT = "%A, %Y-%m-%d %I:%M %p"


def format_institute_time(moment):
    """
    Description: Turns any time (with a time zone) into the institute's
        local time as a readable string. Pure logic, easy to test with a
        fixed time.
    Inputs: moment (datetime with tzinfo). Reads globals INSTITUTE_TIMEZONE,
        TIME_FORMAT.
    Outputs: returns a string like "Monday, 2026-11-30 01:30 AM".
    Dependencies: none.
    Utilities: called by get_current_time().
    """
    return moment.astimezone(INSTITUTE_TIMEZONE).strftime(TIME_FORMAT)


def get_institute_now() -> datetime:
    """Returns the current datetime converted to the institute's local timezone (IST)."""
    return datetime.now(timezone.utc).astimezone(INSTITUTE_TIMEZONE)


def get_current_time():
    """
    Description: Returns the institute's current local time as a string,
        no matter which time zone the server runs in.
    Inputs: none.
    Outputs: returns a string.
    Dependencies: calls format_institute_time().
    Utilities: called by backend.chain_builder and bus schedule resolver.
    """
    return format_institute_time(datetime.now(timezone.utc))
