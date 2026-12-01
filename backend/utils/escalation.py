import re
from typing import Optional


class EscalationHandler:
    """Interception handler for sensitive student queries requiring direct administrative contact."""

    def __init__(self):
        self.escalation_rules = {
            r"\b(fee|payment|paid|receipt).*(not reflecting|issue|problem|failed)\b": (
                "For fee payment issues, please contact the Accounts Section at accounts@iitpkd.ac.in or call 04923-226500."
            ),
            r"(?=.*\b(hostel|room)\b)(?=.*\b(not\s+allott?ed|not\s+allocat(?:ed|e)|allotment|change|issue|problem)\b)": (
                "For hostel allotment or room issues, please contact the Hostel Office at hostelmanager@iitpkd.ac.in."
            ),
            r"\b(mailing list|email|smail|login).*(not working|added|password)\b": (
                "For IT and email-related issues, please contact the Central IT Facilities (CITF) team at sysadmin@iitpkd.ac.in."
            ),
            r"\b(medical\s+emergency|emergency|sick|fever|injured|hospitali[sz]ation|need\s+(?:a\s+)?doctor|ambulance)\b": (
                "For medical emergencies or urgent health center help, contact the Institute Clinic "
                "(Room 101, Bageshri Block, Nila Campus) at +91 491 209 2271 / 2270, "
                "Dr. Manu Mohan at 9400500832, or medical@iitpkd.ac.in."
            ),
            r"\b(ragg(?:ing|ed|s)?|harass(?:ment|ed|ing)?)\b": (
                "To report incidents of ragging or harassment, contact the Anti-Ragging Squad immediately at antiragging@iitpkd.ac.in or call the 24x7 helpline 1800-180-5522."
            ),
        }

        self.compiled_rules = {
            re.compile(pattern, re.IGNORECASE): response
            for pattern, response in self.escalation_rules.items()
        }

    def check_escalation(self, question: str) -> Optional[str]:
        for pattern, response in self.compiled_rules.items():
            if pattern.search(question):
                return response
        return None


_escalation_handler = EscalationHandler()


def get_escalation_handler() -> EscalationHandler:
    return _escalation_handler
