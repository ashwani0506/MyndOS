"""Unprompted remarks: at most one a day, only when he is idle, never mid-conversation.

Two rules, both over the notes on disk and the clock. No model call, so a remark
can't be invented, and each one can be explained by pointing at the note it came
from.

1. A note with a due date that is tomorrow.
2. An entity marked active, whose newest note is at least 14 days old.

A remark is spoken and shown on the panel. Saying "dismiss" or "ignore that"
silences the current remark, and the daily limit still holds, so dismissing
never buys a second remark the same day.

ponytail: rules are two functions in a list, not a rule engine. Add a third
when a third is wanted; a config format for rules is not before then.
"""

import datetime
from pathlib import Path

import memory

HERE = Path(__file__).parent
STATE = HERE / "cache" / "proactive_last.txt"
ACTIVE = HERE / "active.txt"

# Off until set. True to enable, False to disable. Same single-switch shape as
# BRIEFING_AT, so turning both off is one line each.
ENABLED = False
INACTIVE_DAYS = 14


def active_entities() -> list[str]:
    """Entities marked active, one per line in active.txt. Missing file = none."""
    try:
        return [l.strip() for l in ACTIVE.read_text(encoding="utf-8").splitlines() if l.strip()]
    except FileNotFoundError:
        return []


def mark_active(entity: str) -> None:
    names = set(active_entities()) | {memory.entity_for(entity)}
    ACTIVE.write_text("\n".join(sorted(names)) + "\n", encoding="utf-8")


def _notes() -> list[tuple[Path, str]]:
    if not memory.NOTES.exists():
        return []
    return [(p, p.read_text(encoding="utf-8", errors="replace"))
            for p in memory.NOTES.glob("*.md")]


def rule_due_tomorrow(today: datetime.date) -> str | None:
    tomorrow = (today + datetime.timedelta(days=1)).isoformat()
    for p, text in _notes():
        if memory._due_of(text) == tomorrow:
            return f"Reminder: {_summary(text)} is due tomorrow."
    return None


def rule_active_gone_quiet(today: datetime.date) -> str | None:
    for entity in active_entities():
        dates = [memory._created_of(p) for p, text in _notes()
                 if memory._entity_of(text) == entity]
        dates = [d for d in dates if d]
        if not dates:
            continue  # active but never written to: nothing to say yet
        newest = max(dates)
        if (today - newest).days >= INACTIVE_DAYS:
            return f"{entity} has had no new notes for {(today - newest).days} days."
    return None


RULES = (rule_due_tomorrow, rule_active_gone_quiet)


def _summary(text: str) -> str:
    lines = [l.strip() for l in text.splitlines() if l.strip()]
    body = [l for l in lines if not l.lower().startswith(("entity:", "due:"))]
    return body[0] if body else ""


def _already_today(today: datetime.date) -> bool:
    try:
        return STATE.read_text(encoding="utf-8").strip() == today.isoformat()
    except FileNotFoundError:
        return False


def is_dismissal(utterance: str) -> bool:
    """True when he says to drop the current remark: "dismiss", or "ignore that"
    said as the whole sentence. A sentence that merely contains those words, like
    "I can't ignore that email", is not a dismissal."""
    said = " ".join(utterance.lower().replace(",", " ").replace(".", " ").split())
    return said in {"dismiss", "dismiss that", "dismissed", "ignore that", "ignore it"}


def next_remark(now: datetime.datetime) -> str | None:
    """The one remark to make right now, or None. Records the day it was made,
    before anything is spoken, so a crash cannot make it repeat."""
    if not ENABLED:
        return None
    today = now.date()
    if _already_today(today):
        return None
    for rule in RULES:
        if (text := rule(today)):
            STATE.parent.mkdir(exist_ok=True)
            STATE.write_text(today.isoformat(), encoding="utf-8")
            return text
    return None
