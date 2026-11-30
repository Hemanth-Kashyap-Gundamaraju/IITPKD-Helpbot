import re
from datetime import datetime
from typing import Dict, List, Optional, Tuple
from backend.utils.time_utils import get_institute_now

BUS_SCHEDULE_PDF_URL = (
    "https://iitpkd.ac.in/sites/default/files/2026-08/1591d7d7-ad08-41d7-88ca-25658c145acc.pdf"
)

# Departures in 24-hour (hour, minute) tuples parsed from the official 07/Aug/2026 timetable
INTERCAMPUS_SCHEDULES: Dict[str, Dict[str, List[Tuple[int, int]]]] = {
    "weekday": {
        "nila_to_sahyadri": [
            (7, 45), (8, 30), (8, 55), (9, 25), (9, 45), (10, 20), (10, 45),
            (11, 15), (11, 50), (12, 15), (12, 30), (13, 0), (13, 30), (13, 45),
            (14, 15), (14, 45), (15, 20), (15, 45), (16, 30), (17, 0), (17, 15),
            (17, 45), (18, 0), (18, 30), (19, 0), (19, 30), (20, 0), (20, 30),
            (21, 0), (22, 0), (23, 0), (24, 0),
        ],
        "sahyadri_to_nila": [
            (7, 45), (8, 15), (8, 30), (8, 55), (9, 25), (9, 45), (10, 20),
            (10, 45), (11, 15), (11, 50), (12, 15), (12, 30), (13, 0), (13, 30),
            (13, 45), (13, 55), (14, 15), (14, 45), (15, 20), (15, 45), (16, 30),
            (17, 0), (17, 15), (17, 45), (18, 0), (18, 30), (19, 0), (19, 30),
            (20, 0), (21, 15), (22, 15), (23, 15),
        ],
    },
    "saturday": {
        "nila_to_sahyadri": [
            (8, 30), (9, 0), (9, 30), (10, 0), (10, 30), (11, 0), (11, 30),
            (12, 0), (12, 30), (13, 0), (13, 30), (14, 0), (14, 30), (15, 0),
            (15, 30), (16, 0), (16, 30), (17, 0), (17, 15), (17, 30), (18, 0),
            (18, 30), (19, 0), (19, 30), (20, 0), (20, 30), (21, 0), (22, 0),
            (23, 0), (24, 0),
        ],
        "sahyadri_to_nila": [
            (7, 30), (8, 0), (8, 30), (9, 0), (9, 30), (10, 0), (10, 30),
            (11, 0), (11, 30), (12, 0), (12, 30), (13, 0), (13, 30), (14, 0),
            (14, 30), (15, 0), (15, 30), (16, 0), (16, 30), (17, 0), (17, 30),
            (18, 0), (18, 30), (19, 0), (19, 30), (20, 15), (21, 15), (22, 15),
            (23, 15),
        ],
    },
    "sunday": {
        "nila_to_sahyadri": [
            (8, 45), (9, 15), (10, 0), (11, 0), (12, 0), (12, 30), (13, 15),
            (14, 0), (15, 0), (16, 0), (17, 0), (18, 0), (18, 30), (19, 0),
            (19, 30), (20, 0), (20, 30), (21, 0), (22, 0), (23, 0), (24, 0),
        ],
        "sahyadri_to_nila": [
            (8, 0), (8, 30), (9, 0), (9, 30), (10, 15), (11, 15), (12, 15),
            (12, 45), (13, 30), (14, 15), (15, 15), (16, 15), (17, 15), (18, 0),
            (18, 30), (19, 0), (19, 30), (20, 15), (21, 15), (22, 15), (23, 15),
        ],
    },
}

# Palakkad Town routes: (hour, minute, label, weekday_mask)
# weekday_mask: 0=Mon..6=Sun
TOWN_OUTBOUND_FROM_IIT: List[Tuple[int, int, str, Tuple[int, ...]]] = [
    (13, 0, "1:00 PM (Route 9: Sahyadri -> Nila Gate -> Stadium Bus Stand -> Palakkad)", (5,)),
    (17, 35, "5:35 PM (Route 5: Sahyadri -> Nila Gate -> Stadium Bus Stand -> Town/Kinnar)", (0, 1, 2, 3, 4, 5)),
    (17, 35, "5:35 PM (Route 6: Sahyadri -> Nila Manogata -> Kalleppulley 5:55 PM)", (0, 1, 2, 3, 4)),
    (18, 15, "6:15 PM (Route 7: Sahyadri -> Nila Gate -> Stadium Bus Stand)", (4, 5)),
]

TOWN_INBOUND_TO_IIT: List[Tuple[int, int, str, Tuple[int, ...]]] = [
    (7, 0, "7:00 AM (Route 1: Kalleppulley -> Nila Gate -> Sahyadri 7:50 AM)", (0, 1, 2, 3, 4)),
    (8, 0, "8:00 AM (Route 2: Palakkad / Stadium Bus Stand -> Nila Gate -> Sahyadri 8:30 AM)", (0, 1, 2, 3, 4)),
    (8, 25, "8:25 AM (Route 3: Palakkad / Stadium Bus Stand -> Nila Gate -> Sahyadri 8:55 AM)", (0, 1, 2, 3, 4, 5)),
    (8, 25, "8:25 AM (Route 4: Kalleppulley -> Malampuzha -> Nila Gate -> Sahyadri 8:55 AM)", (0, 1, 2, 3, 4, 5)),
    (13, 30, "1:30 PM (Route 9: Stadium Bus Stand -> Nila -> Saraswati 2:00 PM)", (5,)),
    (21, 30, "9:30 PM (Route 8: Stadium Bus Stand -> Chandranagar -> Pudussery -> IIT)", (0, 1, 2, 3, 4, 5, 6)),
]


def _fmt_time(hour: int, minute: int) -> str:
    if hour == 24 and minute == 0:
        return "12:00 AM (midnight)"
    suffix = "AM" if hour < 12 else "PM"
    disp_h = hour % 12 or 12
    return f"{disp_h}:{minute:02d} {suffix}"


def _day_bucket(weekday: int) -> Tuple[str, str]:
    if weekday == 6:
        return "sunday", "Sunday"
    if weekday == 5:
        return "saturday", "Saturday"
    return "weekday", "Working Day"


def _normalize_bus_query(q: str) -> str:
    q = re.sub(r"\b(sahayadri|sahyadiri|sahyadry)\b", "sahyadri", q)
    q = re.sub(r"\bwisepark\b", "wise park", q)
    return q


def _extract_requested_minutes(q: str) -> Optional[int]:
    """Parses explicit clock times like 'after 10:07 am', 'at 5 pm', or '14:30'."""
    m = re.search(r"\b(?:after|from|at|around|by|post)?\s*(\d{1,2})(?::([0-5]\d))?\s*(am|pm)\b", q)
    if m:
        hour = int(m.group(1))
        minute = int(m.group(2) or 0)
        ampm = m.group(3)
        if 1 <= hour <= 12:
            if ampm == "am":
                hour = 0 if hour == 12 else hour
            else:
                hour = 12 if hour == 12 else hour + 12
            return hour * 60 + minute

    m24 = re.search(r"\b(?:after|from|at|around|by|post)\s+([01]?\d|2[0-3]):([0-5]\d)\b", q)
    if m24:
        return int(m24.group(1)) * 60 + int(m24.group(2))
    return None


def _detect_target_day(q: str, now: datetime) -> Tuple[int, str, bool]:
    """Returns (weekday_int, day_label, is_explicit_future_day)."""
    day_map = {
        "monday": 0, "tuesday": 1, "wednesday": 2, "thursday": 3,
        "friday": 4, "saturday": 5, "sunday": 6,
    }
    day_names = ("Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday")
    for name, idx in day_map.items():
        if re.search(rf"\b{name}\b", q):
            return idx, name.capitalize(), idx != now.weekday()
    if re.search(r"\b(tomorrow|tommorrow|tmrw|tmr)\b", q):
        tmr = (now.weekday() + 1) % 7
        return tmr, f"tomorrow ({day_names[tmr]})", True
    return now.weekday(), f"today ({now.strftime('%A')})", False


def _detect_route(q: str) -> Optional[str]:
    has_nila = "nila" in q
    has_sahyadri = "sahyadri" in q
    has_town = bool(re.search(r"\b(town|city|pakkad|palakkad|stadium|kalleppulley)\b", q))

    if "wise park" in q:
        return "wise_park"

    # Explicit "X to Y" or "to Y from X" syntax takes top priority
    place_pat = r"(sahyadri|nila|iit|iitpkd|campus|town|city|pakkad|palakkad|stadium)"
    m_to_from = re.search(rf"\bto\s+{place_pat}\s+from\s+{place_pat}\b", q)
    if m_to_from:
        dest, orig = m_to_from.group(1), m_to_from.group(2)
    else:
        m = re.search(rf"\b{place_pat}\s+to\s+{place_pat}\b", q)
        orig, dest = (m.group(1), m.group(2)) if m else (None, None)

    if orig and dest:
        if orig == "sahyadri" and dest == "nila":
            return "sahyadri_to_nila"
        if orig == "nila" and dest == "sahyadri":
            return "nila_to_sahyadri"
        if dest in {"town", "city", "pakkad", "palakkad", "stadium"}:
            return "iit_to_town"
        if orig in {"town", "city", "pakkad", "palakkad", "stadium"}:
            return "town_to_iit"

    # Single-destination phrasing like "next bus to nila" or "next bus to pakkad city"
    if re.search(r"\bto\s+(?:the\s+)?(town|city|pakkad|palakkad|stadium)\b", q):
        return "iit_to_town"
    if re.search(r"\bfrom\s+(?:the\s+)?(town|city|pakkad|palakkad|stadium)\b", q):
        return "town_to_iit"
    if re.search(r"\bto\s+nila\b", q) and not has_sahyadri:
        return "sahyadri_to_nila"
    if re.search(r"\bto\s+sahyadri\b", q) and not has_nila:
        return "nila_to_sahyadri"
    if has_nila and has_sahyadri:
        return "sahyadri_to_nila" if q.find("sahyadri") < q.find("nila") else "nila_to_sahyadri"
    if has_town:
        return "iit_to_town"

    return None


def resolve_bus_query(question: str, now: Optional[datetime] = None) -> Optional[str]:
    """
    Deterministically resolves campus & Palakkad Town bus timing queries against
    the official 07/Aug/2026 schedule, preventing AM/PM and route-direction errors.
    Returns None if the query is not a covered bus schedule request.
    """
    q = _normalize_bus_query(question.lower().strip())
    if not re.search(r"\b(bus|buses|shuttle)\b", q):
        return None

    route = _detect_route(q)
    if route is None:
        return None

    now = now or get_institute_now()
    weekday, day_label, is_future_day = _detect_target_day(q, now)
    bucket, _ = _day_bucket(weekday)
    requested_mins = _extract_requested_minutes(q)
    ref_mins = requested_mins if requested_mins is not None else (now.hour * 60 + now.minute)
    skip_time_filter = is_future_day and requested_mins is None
    now_mins = ref_mins
    ref_time_label = _fmt_time(ref_mins // 60, ref_mins % 60)

    if route in ("sahyadri_to_nila", "nila_to_sahyadri"):
        slots = INTERCAMPUS_SCHEDULES[bucket][route]
        route_label = "Sahyadri to Nila" if route == "sahyadri_to_nila" else "Nila to Sahyadri"

        if skip_time_filter:
            first_few = ", ".join(_fmt_time(h, m) for h, m in slots[:5])
            return (
                f"{route_label} on {day_label}: first buses start at {first_few} "
                f"(last bus at {_fmt_time(*slots[-1])})."
            )

        upcoming = [(h, m) for h, m in slots if (h * 60 + m) >= now_mins]
        if not upcoming:
            return (
                f"No more buses from {route_label} {day_label} after {ref_time_label} "
                f"(last bus is at {_fmt_time(*slots[-1])})."
            )

        next_bus = _fmt_time(*upcoming[0])
        following = [_fmt_time(h, m) for h, m in upcoming[1:4]]
        if following:
            return f"Next bus from {route_label} {day_label} is at **{next_bus}**. Following: {', '.join(following)}."
        return f"The last bus from {route_label} {day_label} is at **{next_bus}**."

    if route == "iit_to_town":
        day_routes = [r for r in TOWN_OUTBOUND_FROM_IIT if weekday in r[3]]
        if not day_routes:
            return (
                f"No buses run from IIT Palakkad (Sahyadri/Nila) to Palakkad Town on {day_label}. "
                "(Route 8 at 9:30 PM only runs in the opposite direction: Stadium Bus Stand -> IIT.)"
            )
        if skip_time_filter:
            return f"Buses from IIT Palakkad to Palakkad Town on {day_label}: " + "; ".join(r[2] for r in day_routes) + "."

        upcoming = [r for r in day_routes if (r[0] * 60 + r[1]) >= now_mins]
        if not upcoming:
            last_str = day_routes[-1][2]
            return (
                f"No more buses from IIT Palakkad to Palakkad Town {day_label} after "
                f"{now.strftime('%I:%M %p').lstrip('0')} (last outbound was {last_str})."
            )
        return f"Next bus to Palakkad Town {day_label}: **{upcoming[0][2]}**."

    if route == "town_to_iit":
        day_routes = [r for r in TOWN_INBOUND_TO_IIT if weekday in r[3]]
        if skip_time_filter:
            return f"Buses from Palakkad Town to IIT on {day_label}: " + "; ".join(r[2] for r in day_routes) + "."

        upcoming = [r for r in day_routes if (r[0] * 60 + r[1]) >= now_mins]
        if not upcoming:
            return f"No more buses from Palakkad Town to IIT {day_label} after {now.strftime('%I:%M %p').lstrip('0')}."
        return f"Next bus from Palakkad Town to IIT {day_label}: **{upcoming[0][2]}**."

    if route == "wise_park":
        if re.search(r"\bsunday\b", q):
            return "No Wise Park Junction buses run on Sundays (Wise Park buses operate on Working Days and Saturdays/Holidays only)."
        wd_msg = (
            "Working Days: Nila (8:15 AM) -> Wise Park Junction (8:30 AM) -> Nila Manogata (8:45 AM) -> Sahyadri (9:00 AM); "
            "Sahyadri (6:15 PM) -> Nila Gate -> Wise Park Junction (6:45 PM) -> Nila Manogata (7:00 PM)"
        )
        sat_msg = (
            "Saturdays/Holidays: Nila (8:45 AM) -> Wise Park Junction (9:00 AM) -> Nila Manogata (9:15 AM) -> Sahyadri (9:30 AM); "
            "Sahyadri (6:15 PM) -> Nila Gate -> Wise Park Junction (6:45 PM) -> Nila Manogata (7:00 PM)"
        )
        has_time_intent = bool(re.search(r"\b(next|now|today|tonight|evening|morning)\b", q)) or skip_time_filter
        if not has_time_intent:
            return f"Wise Park Junction bus timings (service roads only; detours possible during construction):\n- {wd_msg}\n- {sat_msg}\n- Sundays: No Wise Park service."
        if bucket == "sunday":
            return f"No Wise Park Junction buses operate {day_label}. Regular schedule — {wd_msg}; {sat_msg}."
        slots = [
            (8, 15, f"{wd_msg.split('; ')[0]}"),
            (18, 15, f"{wd_msg.split('; ')[1]}"),
        ] if bucket == "weekday" else [
            (8, 45, f"{sat_msg.split('; ')[0]}"),
            (18, 15, f"{sat_msg.split('; ')[1]}"),
        ]
        if skip_time_filter:
            return f"Wise Park Junction buses on {day_label}: " + "; ".join(s[2] for s in slots) + "."
        upcoming = [s for s in slots if (s[0] * 60 + s[1]) >= now_mins]
        if upcoming:
            return f"Next Wise Park Junction bus {day_label}: **{upcoming[0][2]}**."
        return f"No more Wise Park Junction buses {day_label} after {now.strftime('%I:%M %p').lstrip('0')} (last bus departed at 6:15 PM from Sahyadri)."

    return None
