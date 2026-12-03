"""Self-check for proactive remarks. No model, no audio, no real notes.

Run: python test_proactive.py
"""

import datetime
import tempfile
from pathlib import Path

import memory
import proactive

TODAY = datetime.date(2026, 12, 3)
NOW = datetime.datetime(2026, 12, 3, 10, 0)


def _setup(notes: dict[str, str], active: str | None = None) -> None:
    d = Path(tempfile.mkdtemp())
    memory.NOTES = d
    proactive.STATE = d / "last.txt"
    proactive.ACTIVE = d / "active.txt"
    proactive.ENABLED = True
    for name, body in notes.items():
        (d / name).write_text(body, encoding="utf-8")
    if active:
        proactive.mark_active(active)


def test_off_by_default_says_nothing():
    _setup({"2026-12-03-x.md": "due: 2026-12-04\nsend it"})
    proactive.ENABLED = False
    assert proactive.next_remark(NOW) is None


def test_a_note_due_tomorrow_is_raised():
    _setup({"2026-12-01-send.md": "due: 2026-12-04\nsend the draft"})
    assert "send the draft" in proactive.next_remark(NOW)


def test_a_note_due_later_is_not_raised():
    _setup({"2026-12-01-send.md": "due: 2026-12-09\nsend the draft"})
    assert proactive.next_remark(NOW) is None


def test_an_active_entity_gone_quiet_for_14_days_is_raised():
    _setup({"2026-11-01-old.md": "entity: MyndOS\nold fact"}, active="MyndOS")
    assert "MyndOS has had no new notes" in proactive.next_remark(NOW)


def test_an_active_entity_with_recent_notes_is_quiet():
    _setup({"2026-12-01-new.md": "entity: MyndOS\nfresh fact"}, active="MyndOS")
    assert proactive.next_remark(NOW) is None


def test_at_most_one_remark_per_day_even_with_two_rules_firing():
    _setup({
        "2026-12-01-send.md": "due: 2026-12-04\nsend the draft",
        "2026-11-01-old.md": "entity: MyndOS\nold fact",
    }, active="MyndOS")
    assert proactive.next_remark(NOW) is not None
    assert proactive.next_remark(NOW) is None, "a second remark the same day"


def test_dismissing_does_not_buy_a_second_remark_today():
    """Dismissal silences the current remark only; the day is already spent."""
    _setup({"2026-12-01-send.md": "due: 2026-12-04\nsend the draft"})
    proactive.next_remark(NOW)
    assert proactive.next_remark(NOW + datetime.timedelta(hours=1)) is None


def test_dismissal_needs_the_whole_sentence():
    """"ignore that" alone dismisses; a sentence that merely contains it does not."""
    assert proactive.is_dismissal("Dismiss.")
    assert proactive.is_dismissal("ignore that")
    assert not proactive.is_dismissal("I can't ignore that email")
    assert not proactive.is_dismissal("what is the time")


if __name__ == "__main__":
    for name, fn in sorted(globals().items()):
        if name.startswith("test_"):
            fn()
    print("ok")
