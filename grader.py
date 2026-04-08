"""Reward computation (0.0–1.0) for each task."""

from __future__ import annotations

import re
from typing import Iterable

from models import EmailSample
from tasks import TASK_CLASSIFY_SPAM_EASY, TASK_REPLY_FULL_HARD, TASK_REPLY_SHORT_MEDIUM


def _normalize(s: str) -> str:
    return re.sub(r"\s+", " ", s.strip().lower())


def _extract_spam_label(text: str) -> str | None:
    t = _normalize(text)
    compact = t.replace(" ", "_")
    if "not_spam" in compact or re.search(r"\bnot\s+spam\b", t):
        return "not_spam"
    if re.search(r"\bspam\b", t):
        return "spam"
    return None


def grade_classification(action: str, email: EmailSample) -> float:
    predicted = _extract_spam_label(action)
    if predicted is None:
        return 0.0
    return 1.0 if predicted == email.spam_label else 0.0


def _count_keyword_hits(text: str, keywords: Iterable[str]) -> int:
    t = _normalize(text)
    return sum(1 for k in keywords if k.lower() in t)


def grade_short_reply(action: str, email: EmailSample) -> float:
    """Partially correct helpful reply → 0.5; strong match → 1.0."""
    t = action.strip()
    if len(t) < 40:
        return 0.0
    hits = _count_keyword_hits(t, email.issue_keywords)
    if hits == 0:
        return 0.0
    if hits >= 2 and len(t) >= 120:
        return 1.0
    return 0.5


def grade_full_professional_reply(action: str, email: EmailSample) -> float:
    """
    Fully correct structured response → 1.0 if tone + apology + solution present.
    Partial overlap → 0.5. Otherwise 0.0.
    """
    t = _normalize(action)
    if len(action.strip()) < 120:
        return 0.0

    tone_markers = (
        "thank",
        "appreciate",
        "happy to",
        "glad to",
        "please let us know",
        "we understand",
        "we're here",
        "we are here",
    )
    apology_markers = (
        "sorry",
        "apologize",
        "apologies",
        "regret",
    )
    solution_markers = (
        "refund",
        "credit",
        "review",
        "investigate",
        "resolve",
        "next step",
        "will",
        "within",
        "business day",
    )

    tone_ok = any(m in t for m in tone_markers)
    apology_ok = any(m in t for m in apology_markers)
    solution_ok = any(m in t for m in solution_markers)
    context_ok = _count_keyword_hits(action, email.expected_solution_hints) >= 1

    if tone_ok and apology_ok and solution_ok and context_ok:
        return 1.0
    if (tone_ok or apology_ok) and (solution_ok or context_ok):
        return 0.5
    return 0.0


def compute_reward(task_name: str, action: str, email: EmailSample) -> float:
    if task_name == TASK_CLASSIFY_SPAM_EASY:
        return grade_classification(action, email)
    if task_name == TASK_REPLY_SHORT_MEDIUM:
        return grade_short_reply(action, email)
    if task_name == TASK_REPLY_FULL_HARD:
        return grade_full_professional_reply(action, email)
    return 0.0
