import re
from typing import List
from backend.utils.bm25 import STOPWORDS

MAX_REWRITE_LENGTH = 300
REFUSAL_WORD = "apologize"
INSTITUTE_ABBREVIATIONS = {
    "iitpkd": "IIT Palakkad",
    "cs": "Computer Science and Engineering",
    "cse": "Computer Science and Engineering",
    "hod": "Head of Department Head",
    "ds": "Data Science and Engineering",
    "dse": "Data Science and Engineering",
    "ee": "Electrical Engineering",
    "me": "Mechanical Engineering",
    "ce": "Civil Engineering",
    "mme": "Materials Engineering Materials and Metallurgical Engineering",
    "ess": "Earth Sciences",
    "acad": "academics",
    "acads": "academics",
    "btp": "BTech Project",
    "oelp": "Open Ended Lab Project",
    "citf": "Central IT Facilities",
    "cif": "Central Instrumentation Facility",
    "hpc": "Chandra High Performance Computing Cluster",
    "bog": "Board of Governors",
    "cdc": "Career Development Centre placements",
    "techin": "TECHIN Technology Innovation Foundation startups incubated",
    "nirf": "NIRF ranking engineering",
    "josaa": "JoSAA counseling seat allocation cutoff rank",
    "coap": "COAP Common Offer Acceptance Portal GATE M.Tech admission",
    "nep": "NEP National Education Policy exit option",
    "sac": "Students Affairs Council",
    "mess": "hostel mess dining",
    "nila": "Nila campus",
    "sahyadri": "Sahyadri campus",
    "cgpa": "CGPA grade point average",
    "pg": "PG postgraduate M.Tech M.Sc admission",
    "phd": "PhD research program admission",
    "postgraduate": "PG M.Tech M.Sc admission",
    "ug": "B.Tech undergraduate admission",
    "btech": "B.Tech undergraduate admission",
    "mtech": "M.Tech PG admission",
    "package": "average CTC median CTC highest CTC LPA Career Development Centre CDC placement",
    "packages": "average CTC median CTC highest CTC LPA Career Development Centre CDC placement",
    "paying": "average CTC highest CTC LPA salary placement",
    "salary": "average CTC median CTC LPA placement",
    "avg": "average mean median CTC",
    "branch": "B.Tech department Computer Science Data Science Electrical Mechanical Civil Materials Engineering",
    "branches": "B.Tech department Computer Science Data Science Electrical Mechanical Civil Materials Engineering",
    "placement": "Career Development Centre CDC placement statistics average CTC",
    "placements": "Career Development Centre CDC placement statistics average CTC",
    "pakkad": "Palakkad",
    "plkd": "Palakkad",
    "pkd": "Palakkad",
    "city": "Palakkad Town Stadium Bus Stand",
    "town": "Palakkad Town Stadium Bus Stand",
    "bus": "bus times Sahyadri Nila Town",
    "buses": "bus times Sahyadri Nila Town",
    "canteen": "canteen Amul Cafe cafeteria food snacks beverages dinner",
    "canteens": "canteen Amul Cafe cafeteria food snacks beverages dinner",
    "cafeteria": "canteen Amul Cafe cafeteria food",
    "cafe": "Amul Cafe canteen cafeteria",
    "amul": "Amul Cafe Sangraha burger delivery menu",
    "food": "canteen Amul Cafe mess dining restaurants",
    "menu": "canteen Amul Cafe mess breakfast lunch snacks dinner",
    "gym": "Kedaram Malhar gym timings instructor",
    "auto": "auto drivers phone number transport",
    "clinic": "institute medical clinic doctor nurse ambulance",
    "hospital": "institute medical clinic doctor nurse ambulance",
    "doctor": "institute medical clinic doctor nurse",
    "josaa": "B.Tech admission cutoff opening closing rank seat matrix",
    "cutoff": "JoSAA opening closing rank B.Tech admission",
    "cutoffs": "JoSAA opening closing rank B.Tech admission",
    "hostel": "hostels Nila Sahyadri rules Tilang Brindavani Saveri Kedaram Bageshri",
    "hostels": "hostels Nila Sahyadri rules Tilang Brindavani Saveri Kedaram Bageshri",
    "leave": "overnight long leave form hostel Nila Kedaram",
    "holiday": "academic calendar holidays list",
    "holidays": "academic calendar holidays list",
}

FOLLOWUP_HINTS = re.compile(
    r"\b(it|its|they|them|their|he|him|his|she|her|that|those|this|these|same|there|above|more|else|also)\b",
    re.IGNORECASE,
)


_ME_COLLOCATION_RE = re.compile(
    r"\b(?:vs|or|branch|department|cutoff|b\.?tech|m\.?tech)\s+me\b"
    r"|\bme\s+(?:vs|or|branch|department|cutoff|cutoffs|placement|placements|package|packages|syllabus|curriculum|seat|seats)\b",
    re.IGNORECASE,
)


def expand_institute_query(query: str) -> str:
    """Appends expanded domain terms for common IIT Palakkad acronyms to improve BM25 recall."""
    tokens = re.findall(r"\w+", query.lower())
    expansions = []
    seen = set(tokens)
    has_me_branch = bool(re.search(r"\bME\b", query) or _ME_COLLOCATION_RE.search(query))
    for tok in tokens:
        if tok == "me" and not has_me_branch:
            continue
        if tok in INSTITUTE_ABBREVIATIONS:
            exp = INSTITUTE_ABBREVIATIONS[tok]
            for word in exp.lower().split():
                if word not in seen:
                    seen.add(word)
            expansions.append(exp)

    if not expansions:
        return query
    return f"{query} ({' '.join(expansions)})"


def split_compound_query(query: str) -> List[str]:
    """
    Splits multi-part user questions (e.g. 'bus timings to nila and hostel fees')
    into distinct sub-queries for broader retrieval coverage.
    """
    cleaned = query.strip()
    if not cleaned:
        return []

    # Split multi-sentence queries or long compound clauses without breaking phrases like "pin code and phone number"
    parts = re.split(r"\s*(?:\?+|;)\s*", cleaned)
    if len(parts) <= 1:
        and_parts = re.split(r"\s+(?:and|also)\s+", cleaned, flags=re.IGNORECASE)
        if len(and_parts) > 1 and all(len(p.strip().split()) >= 4 for p in and_parts):
            parts = and_parts

    sub_queries = [p.strip() for p in parts if len(p.strip().split()) >= 2]
    if len(sub_queries) <= 1:
        return [cleaned]
    return [cleaned] + sub_queries[:3]


def needs_contextual_rewrite(query: str, chat_history: str) -> bool:
    """Checks if a follow-up query relies on prior conversation context."""
    if not chat_history or not chat_history.strip():
        return False
    words = query.strip().split()
    if len(words) <= 5:
        return True
    return bool(FOLLOWUP_HINTS.search(query))

def _content_words(text: str) -> set:
    """Returns the important words of a text (no 'the', 'is', 'and', etc.)."""
    return {w for w in re.findall(r"\w+", text.lower()) if w not in STOPWORDS}


def _shares_a_word(original: str, rewritten: str) -> bool:
    """True if the rewrite keeps at least one important word of the original."""
    original_words = _content_words(original)
    if not original_words:
        return True  # e.g. "who is he?" has no important words, so we cannot check
    return bool(original_words & _content_words(rewritten))


def _is_good_rewrite(original: str, rewritten: str) -> bool:
    """Decides if the LLM's rewrite is safe to use."""
    if not rewritten or len(rewritten) > MAX_REWRITE_LENGTH:
        return False
    if REFUSAL_WORD in rewritten.lower():
        return False
    return _shares_a_word(original, rewritten)

def contextualize_query(query: str, chat_history: str, llm=None) -> str:
    """
    Rewrites an ambiguous follow-up query into a self-contained question using chat history.
    Returns the original query unchanged if no rewrite is needed or if LLM call fails.
    """
    if llm is None or not needs_contextual_rewrite(query, chat_history):
        return query

    from backend.utils.response_utils import clean_llm_response

    prompt = (
        "Given the conversation history and a follow-up question, rewrite the follow-up "
        "question into a single standalone question about IIT Palakkad. "
        "Do NOT answer the question. Output ONLY the rewritten standalone question.\n\n"
        f"History:\n{chat_history}\n\n"
        f"Follow-up question: {query}\n\n"
        "Standalone question:"
    )
    try:
        res = llm.invoke(prompt)
        rewritten = clean_llm_response(res).strip().strip('"').strip("'")
        if _is_good_rewrite(query, rewritten):
            return rewritten
    except Exception:
        pass
    return query
