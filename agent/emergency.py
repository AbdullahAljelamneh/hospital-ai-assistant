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


def find_emergency_trigger(text: str) -> str | None:
    """Return the keyword/phrase that makes this a clear emergency, or None."""
    lowered = text.lower()
    for keyword in ESCALATION_KEYWORDS:
        if keyword.lower() in lowered:
            return keyword
    for pattern in _COMPILED:
        match = pattern.search(text)
        if match:
            return match.group(0)
    return None
