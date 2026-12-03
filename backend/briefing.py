"""A daily spoken briefing, built from the notes on disk. No model call.

The briefing is a template over what is already remembered: notes grouped by
the entity they are tagged with, then the most recent untagged ones. A fixed
template can't invent a fact the way a generated summary can, costs nothing,
and is the same every time, which makes it easy to check.

It fires from the main loop's idle tick, once per calendar day, at the first
tick at or after BRIEFING_AT. That one rule covers both cases: on time while
the machine is on, and catch-up when it was off at that hour. The day it last
fired is written to a file before anything is spoken, so a crash mid-briefing
cannot make it repeat.

ponytail: "active at the machine" is approximated as "the assistant is running
and idle". A Windows last-input check would tell whether he is actually
present; add it when a briefing spoken to an empty room is a real complaint.
"""

import datetime
from pathlib import Path

import memory

HERE = Path(__file__).parent
STATE = HERE / "cache" / "briefing_last.txt"

# Off until set. A time string, 24-hour. None turns the briefing off entirely.
BRIEFING_AT: str | None = "04:00pm"
UNTAGGED_MAX = 5


def _when(at: str) -> datetime.time:
    """Accepts "04:00pm" as well as "16:00", since either is how it gets typed."""
    for fmt in ("%I:%M%p", "%H:%M"):
        try:
            return datetime.datetime.strptime(at.strip().lower(), fmt).time()
        except ValueError:
            pass
    raise ValueError(f"BRIEFING_AT not a time: {at!r}")


def due(now: datetime.datetime, at: str | None, last_day: str | None) -> bool:
    """True when the briefing should fire now: enabled, past the time today,
    and not already fired today."""
    if at is None:
        return False
    today = now.date().isoformat()
    return now.time() >= _when(at) and last_day != today


def last_fired() -> str | None:
    try:
        return STATE.read_text(encoding="utf-8").strip() or None
    except FileNotFoundError:
        return None


def mark_fired(now: datetime.datetime) -> None:
    STATE.parent.mkdir(exist_ok=True)
    STATE.write_text(now.date().isoformat(), encoding="utf-8")


def _summary(text: str) -> str:
    """The first line of a note's body, without its entity tag."""
    lines = [l.strip() for l in text.splitlines() if l.strip()]
    body = [l for l in lines if not l.lower().startswith("entity:")]
    return body[0] if body else ""


def build() -> str:
    """The briefing as one sentence-ish string, ready to speak and to show."""
    notes = [
        (p, p.read_text(encoding="utf-8", errors="replace"))
        for p in memory.NOTES.glob("*.md")
    ] if memory.NOTES.exists() else []

    tagged: dict[str, list[str]] = {}
    untagged = []
    for p, text in sorted(notes, key=lambda n: n[0].stat().st_mtime, reverse=True):
        entity = memory._entity_of(text)
        if entity:
            tagged.setdefault(entity, []).append(_summary(text))
        else:
            untagged.append(_summary(text))

    parts = []
    for entity in sorted(tagged):
        parts.append(f"{entity}: " + "; ".join(s for s in tagged[entity] if s))
    if untagged[:UNTAGGED_MAX]:
        parts.append("Other recent notes: " + "; ".join(s for s in untagged[:UNTAGGED_MAX] if s))
    if not parts:
        return "Nothing saved to brief you on yet."
    return "Here is your briefing. " + ". ".join(parts) + "."
