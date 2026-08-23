"""Heuristic prompt -> /effort level mapping for claude_panel.py's "auto" effort mode. Deliberately
simple (word count + a few keyword signals) rather than a model call -- effort changes require a CLI
reconnect (see claude_session.py's set_effort docstring), so the classifier itself needs to be free
and instant, not another round-trip. Tune the word lists/thresholds here if it's guessing wrong in
practice; there's no ground truth to train against, just observed misfires.
"""

from __future__ import annotations

_LOW_SIGNALS = (
    "typo", "rename", "one-line", "one line", "quick fix", "small fix", "just add", "just remove",
    "just change", "small tweak", "simple fix",
)
_HIGH_SIGNALS = (
    "architecture", "refactor", "investigate", "root cause", "trade-off", "tradeoff",
    "design a", "why is", "why does", "why isn't", "why doesn't", "debug", "compare",
    "plan out", "audit", "review the", "diagnose",
)

_MEDIUM_WORD_THRESHOLD = 20
_HIGH_WORD_THRESHOLD = 60
_XHIGH_WORD_THRESHOLD = 150


def infer_effort(prompt: str) -> str:
    """Returns one of claude_session.EFFORT_LEVELS' real values (never "auto" itself)."""
    text = prompt.strip().lower()
    words = len(text.split())

    if words <= _MEDIUM_WORD_THRESHOLD and any(s in text for s in _LOW_SIGNALS):
        return "low"
    if words > _XHIGH_WORD_THRESHOLD:
        return "xhigh"
    if words > _HIGH_WORD_THRESHOLD or any(s in text for s in _HIGH_SIGNALS):
        return "high"
    if words <= _MEDIUM_WORD_THRESHOLD:
        return "low"
    return "medium"
