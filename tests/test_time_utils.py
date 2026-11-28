"""
Description: Unit tests for backend.utils.time_utils. We pass in a fixed
    time so the result never changes.
"""
from datetime import datetime, timezone
from backend.utils.time_utils import format_institute_time


def test_format_institute_time_converts_utc_to_ist():
    """20:00 UTC on Sunday is 01:30 AM on Monday in India (UTC + 5:30)."""
    utc_moment = datetime(2026, 11, 29, 20, 0, tzinfo=timezone.utc)
    assert format_institute_time(utc_moment) == "Monday, 2026-11-30 01:30 AM"