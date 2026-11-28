"""
Description: Unit tests for backend.DatabaseBuilder.text_cleaning.
    These are pure string-processing functions (no network, no files),
    so we can test them directly with plain string inputs.
"""
from backend.DatabaseBuilder.text_cleaning import (
    MIN_NAV_CLUSTER_SIZE,
    _collapse_blank_lines,
    _remove_duplicate_lines,
    _is_probably_nav_line,
    _remove_navigation_clusters,
    _strip_line_ends,
    clean_page_text,
)

# ---------------------------------------------------------------------------
# GLOBAL SETTINGS
# ---------------------------------------------------------------------------
# Letters A..Z, used to make menu lines that are easy to tell apart.
ALPHABET = [chr(65 + i) for i in range(26)]

# Every fake menu line looks like "Menu Item A" (short, no digits = nav-looking).
MENU_PREFIX = "Menu Item"

# A menu bigger than MIN_NAV_CLUSTER_SIZE (26 > 20), so it gets trimmed.
BIG_MENU_LETTERS = ALPHABET
# A menu smaller than MIN_NAV_CLUSTER_SIZE (10 < 20), so it is left alone.
SMALL_MENU_LETTERS = ALPHABET[:10]

# Real content lines that contain digits, so they are never mistaken for nav.
REAL_LINE_BEFORE = "Convocation 2026 notice"
REAL_LINE_AFTER = "Contact PIN 678557"

# A short real line with NO digits - it looks like a menu item.
SHORT_HEADING = "Short Heading"


# ---------------------------------------------------------------------------
# Helper functions for the tests
# ---------------------------------------------------------------------------

def _menu_lines(letters):
    """
    Description: Makes a list of fake menu lines, one per letter.
    Inputs: letters (list of strings). Reads global MENU_PREFIX.
    Outputs: returns a list like ["Menu Item A", "Menu Item B"].
    Dependencies: none.
    Utilities: called by _menu_block() and many tests below.
    """
    return [f"{MENU_PREFIX} {letter}" for letter in letters]


def _menu_block(letters):
    """
    Description: Makes one text block of fake menu lines.
    Inputs: letters (list of strings).
    Outputs: returns a string with one menu line per row.
    Dependencies: calls _menu_lines().
    Utilities: called by the navigation-cluster tests below.
    """
    return "\n".join(_menu_lines(letters))


def _result_lines(result):
    """
    Description: Splits a result text into its lines, so tests can check
        whole lines instead of pieces of lines.
    Inputs: result (string).
    Outputs: returns a list of strings.
    Dependencies: none.
    Utilities: called by many tests below.
    """
    return result.splitlines()


def _count_lines_present(result, expected_lines):
    """
    Description: Counts how many of the given lines are still in the result.
        Zero means they were all removed.
    Inputs: result (string), expected_lines (list of strings).
    Outputs: returns an int.
    Dependencies: calls _result_lines().
    Utilities: called by the navigation-cluster tests below.
    """
    return len(set(_result_lines(result)) & set(expected_lines))


# ---------------------------------------------------------------------------
# _remove_duplicate_lines
# ---------------------------------------------------------------------------

def test_remove_duplicate_lines_removes_exact_repeats():
    """A line repeated later in the same page (e.g. mobile+desktop nav) should only appear once."""
    text = "Home\nAbout\nHome\nContact"
    result = _remove_duplicate_lines(text)
    assert result == "Home\nAbout\nContact"


def test_remove_duplicate_lines_keeps_blank_lines():
    """Blank lines are kept every time - they're not 'duplicate content', just spacing."""
    text = "Home\n\n\nContact"
    result = _remove_duplicate_lines(text)
    assert result == "Home\n\n\nContact"


# ---------------------------------------------------------------------------
# _is_probably_nav_line
# ---------------------------------------------------------------------------

def test_is_probably_nav_line_true_for_short_line_no_digits():
    """A short line with no digits looks like a menu item, e.g. 'Faculty'."""
    assert _is_probably_nav_line("Faculty") is True


def test_is_probably_nav_line_false_when_line_has_digits():
    """A line with digits (PIN code, phone number, year) is real content, not nav."""
    assert _is_probably_nav_line("PIN: 678557") is False


def test_is_probably_nav_line_false_when_line_too_long():
    """A long line is treated as a real sentence/title, not a menu item."""
    long_line = "This is a notification about the upcoming convocation ceremony details"
    assert _is_probably_nav_line(long_line) is False


def test_is_probably_nav_line_false_for_empty_line():
    """An empty/whitespace-only line is not a nav item."""
    assert _is_probably_nav_line("   ") is False


# ---------------------------------------------------------------------------
# _remove_navigation_clusters
# ---------------------------------------------------------------------------

def test_remove_navigation_clusters_deletes_big_nav_block():
    """A block of 26 short nav-looking lines in a row (>= 20) is trimmed: only its first
    and last line stay. The real lines around it contain digits (like real notification
    titles do), so they are never mistaken for nav lines."""
    text = f"{REAL_LINE_BEFORE}\n{_menu_block(BIG_MENU_LETTERS)}\n{REAL_LINE_AFTER}"
    result = _remove_navigation_clusters(text)
    assert _result_lines(result) == [
        REAL_LINE_BEFORE,
        "Menu Item A",   # first line of the cluster is saved
        "Menu Item Z",   # last line of the cluster is saved
        REAL_LINE_AFTER,
    ]
    middle_lines = _menu_lines(BIG_MENU_LETTERS[1:-1])
    assert _count_lines_present(result, middle_lines) == 0   # every middle line is gone


def test_remove_navigation_clusters_heading_before_menu_takes_the_first_slot():
    """KNOWN EDGE CASE: a short heading with no digits right before a big menu joins the
    menu's cluster. The first line of a cluster is always saved, so the HEADING survives -
    but the real first menu item ('Menu Item A') is the one that gets deleted instead.
    This test documents the current behavior; it is not necessarily ideal."""
    text = f"{SHORT_HEADING}\n{_menu_block(BIG_MENU_LETTERS)}"
    result = _remove_navigation_clusters(text)
    assert _result_lines(result) == [SHORT_HEADING, "Menu Item Z"]


def test_remove_navigation_clusters_can_eat_short_heading_inside_menu():
    """KNOWN EDGE CASE: a short real line with no digits sitting in the MIDDLE of menu
    lines looks exactly like a menu item, so it is deleted with the rest of the cluster.
    This test documents the current behavior; it is not necessarily ideal."""
    first_half = _menu_block(BIG_MENU_LETTERS[:13])
    second_half = _menu_block(BIG_MENU_LETTERS[13:])
    text = f"{first_half}\n{SHORT_HEADING}\n{second_half}"
    result = _remove_navigation_clusters(text)
    assert SHORT_HEADING not in _result_lines(result)
    assert _result_lines(result) == ["Menu Item A", "Menu Item Z"]


def test_remove_navigation_clusters_keeps_small_nav_looking_block():
    """A block of only 10 short nav-looking lines (< 20) should SURVIVE - this protects
    small real content lists, like 10 notification titles, from being wrongly deleted."""
    result = _remove_navigation_clusters(_menu_block(SMALL_MENU_LETTERS))
    assert _result_lines(result) == _menu_lines(SMALL_MENU_LETTERS)


def test_remove_navigation_clusters_keeps_block_just_below_the_limit():
    """One line below MIN_NAV_CLUSTER_SIZE is still too small to be called a menu."""
    letters = ALPHABET[: MIN_NAV_CLUSTER_SIZE - 1]
    result = _remove_navigation_clusters(_menu_block(letters))
    assert _result_lines(result) == _menu_lines(letters)


def test_remove_navigation_clusters_trims_block_exactly_at_the_limit():
    """Exactly MIN_NAV_CLUSTER_SIZE lines is already a menu - only first and last stay."""
    letters = ALPHABET[:MIN_NAV_CLUSTER_SIZE]
    result = _remove_navigation_clusters(_menu_block(letters))
    assert _result_lines(result) == [_menu_lines(letters)[0], _menu_lines(letters)[-1]]


# ---------------------------------------------------------------------------
# _strip_line_ends and _collapse_blank_lines
# ---------------------------------------------------------------------------

def test_strip_line_ends_makes_space_only_lines_empty():
    """Spaces at the end of a line go away, and a line with only spaces becomes truly empty."""
    assert _strip_line_ends("Hello  \n   \nWorld ") == "Hello\n\nWorld"


def test_collapse_blank_lines_keeps_one_empty_line():
    """A long run of empty lines becomes just one empty line."""
    assert _collapse_blank_lines("A\n\n\n\n\nB") == "A\n\nB"


def test_collapse_blank_lines_keeps_normal_paragraph_break():
    """One empty line between paragraphs is normal and must stay."""
    assert _collapse_blank_lines("A\n\nB") == "A\n\nB"


def test_collapse_blank_lines_trims_start_and_end():
    """Empty space at the very start and end of a page is removed."""
    assert _collapse_blank_lines("\n\nA\n\n") == "A"


# ---------------------------------------------------------------------------
# clean_page_text (all three steps combined)
# ---------------------------------------------------------------------------

def test_clean_page_text_removes_duplicates_and_big_menus():
    """End-to-end: a duplicate line is removed AND a big menu is trimmed, while the real
    lines (they contain digits) and the first and last menu lines survive."""
    welcome_line = "Welcome to IIT PKD 2026"
    contact_line = "Contact us at 678557"
    text = f"{welcome_line}\n{welcome_line}\n{_menu_block(BIG_MENU_LETTERS)}\n{contact_line}"
    result = clean_page_text(text)
    assert _result_lines(result) == [welcome_line, "Menu Item A", "Menu Item Z", contact_line]


def test_clean_page_text_collapses_blank_lines():
    """End-to-end: lines with only spaces become empty, and the long empty run shrinks to one."""
    text = "Intro 2026\n   \n   \n   \nBody 2027"
    assert clean_page_text(text) == "Intro 2026\n\nBody 2027"