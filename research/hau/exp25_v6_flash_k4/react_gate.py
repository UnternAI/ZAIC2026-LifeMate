import re


HEDGE = re.compile(r"\b(maybe|perhaps|probably|i think|i guess|might be)\b", re.I)

ID_RE = re.compile(r"\b[a-z]{1,16}_[a-z0-9_]*\d[a-z0-9_]*\b")


MAX_WORDS = 90

def vi_share(text: str) -> float:
    letters = [c for c in text.lower() if c.isalpha()]
    return sum(c in VI_MARKS for c in letters) / len(letters) if letters else 0.0
