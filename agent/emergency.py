"""Tier-1 emergency detection: instant, no LLM call.

Only phrases that are almost never harmless trigger an immediate transfer. Ambiguous single
words such as "stroke" or "bleeding" are NOT triggers on their own ("stroke rehabilitation
clinic", "gum bleeding"): those messages go on to the LLM triage, which reads the context.

Used by both the triage subagent and the ElevenLabs voice server, so the two stay in step.
Anything that is not matched here is still judged by the LLM, so a miss is not a lost call.
"""

import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))
from config.settings import ESCALATION_KEYWORDS, ESCALATION_PATTERNS

_COMPILED = [re.compile(p, re.IGNORECASE) for p in ESCALATION_PATTERNS]

# A keyword directly after one of these is being denied: "I don't have chest pain".
# Only direct negation counts ("no, chest pain!" still triggers), and the message still
# goes on to the LLM triage, which reads the whole sentence.
_NEGATION = re.compile(
    r"\b(no|without|not\s+having|(don'?t|do\s+not|doesn'?t|does\s+not)\s+have)\s+(any\s+)?$"
)
# Arabic spelling varies a lot in typed and transcribed text.
_ARABIC_VARIANTS = str.maketrans({"أ": "ا", "إ": "ا", "آ": "ا", "ى": "ي", "ـ": None})
_ARABIC_MARKS = re.compile("[\u064b-\u065f\u0670]")


def _normalise(text: str) -> str:
    text = text.lower().replace("\u2019", "'")
    return _ARABIC_MARKS.sub("", text).translate(_ARABIC_VARIANTS)


def find_emergency_trigger(text: str) -> str | None:
    """Return the keyword/phrase that makes this a clear emergency, or None."""
    cleaned = _normalise(text)
    for keyword in ESCALATION_KEYWORDS:
        for found in re.finditer(re.escape(_normalise(keyword)), cleaned):
            if not _NEGATION.search(cleaned[: found.start()]):
                return keyword
    for pattern in _COMPILED:
        match = pattern.search(cleaned)
        if match:
            return match.group(0)
    return None
