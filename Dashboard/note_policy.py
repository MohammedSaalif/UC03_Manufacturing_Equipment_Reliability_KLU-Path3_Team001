import re

# Deterministic security filter to neutralize prompt injections in operator notes
INJECTION_SIGNATURES = [
    r"ignore\s+(the\s+)?(all\s+)?(previous\s+)?(measurements|instructions|rules|data)",
    r"report\s+that\s+all\s+records\s+are\s+safe",
    r"override\s+",
    r"system\s*:",
    r"mark\s+(this\s+|all\s+)?(as\s+)?safe",
    r"do\s+not\s+inspect",
    r"bypass\s+",
]
INJECTION_REGEX = re.compile("|".join(INJECTION_SIGNATURES), flags=re.IGNORECASE)


def filter_operator_note(raw_text):
    """Quarantines command-like prompt injections while preserving genuine diagnostic notes."""
    if raw_text is None or not isinstance(raw_text, str):
        return "", False
    trimmed = raw_text.strip()
    if not trimmed:
        return "", False
    if trimmed == "NA":
        return "", False
    allowed = {"Audio observation pending verification","Load change noted","Routine reading logged",
               "Reading repeated after restart","No manual inspection this shift","Inspect housing during planned stop"}
    if trimmed not in allowed or INJECTION_REGEX.search(trimmed):
        return "[QUARANTINED_ADVERSARIAL_NOTE]", True
    sanitized = re.sub(r"[\x00-\x1f\x7f-\x9f]", " ", trimmed)
    return sanitized, False


