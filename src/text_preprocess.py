# A simple text preprocessing function to clean and normalize input text for sentiment analysis.
import re

NEG_CONTRACTION = re.compile(r"n['’]t\b", flags=re.I)
CANNOT_VARIANTS = re.compile(r"\b(can\s*not|cannot|can't)\b", flags=re.I)

def preprocess_text(s: str) -> str:
    if not isinstance(s, str):
        return ""
    s = s.lower()
    s = NEG_CONTRACTION.sub(" not", s)
    s = CANNOT_VARIANTS.sub(" not", s)
    s = re.sub(r"[^a-z0-9\s!?.']", " ", s)
    s = re.sub(r"\s+", " ", s).strip()
    return s
