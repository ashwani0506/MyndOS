"""Self-check for the daily briefing. No model, no audio, no real notes.

Run: python test_briefing.py
"""

import datetime
import tempfile
from pathlib import Path

import briefing
import memory

D = datetime.date(2026, 12, 3)


def at(h: int, m: int = 0) -> datetime.datetime:
    return datetime.datetime(D.year, D.month, D.day, h, m)


def test_both_time_spellings_are_read():
    assert briefing._when("04:00pm") == datetime.time(16, 0)
    assert briefing._when("16:00") == datetime.time(16, 0)


def test_off_by_default_when_no_time_is_set():
    assert briefing.due(at(23), None, None) is False


def test_fires_once_at_the_time():
    assert briefing.due(at(15, 59), "04:00pm", None) is False
    assert briefing.due(at(16, 0), "04:00pm", None) is True
    assert briefing.due(at(16, 0), "04:00pm", D.isoformat()) is False


def test_catch_up_when_the_machine_was_off_at_the_time():
    """Booted at 9pm, the 4pm briefing never got a tick; it fires on the first
    tick after boot, once, and not again that day."""
    assert briefing.due(at(21), "04:00pm", None) is True
    assert briefing.due(at(21, 30), "04:00pm", D.isoformat()) is False


def test_yesterday_does_not_block_today():
    yesterday = (D - datetime.timedelta(days=1)).isoformat()
    assert briefing.due(at(16, 5), "04:00pm", yesterday) is True


def test_untagged_notes_are_capped_and_tagged_come_first():
    d = Path(tempfile.mkdtemp())
    memory.NOTES = d
    briefing.STATE = d / "last.txt"
    (d / "p.md").write_text("entity: MyndOS\nports the router", encoding="utf-8")
    for i in range(8):
        (d / f"u{i}.md").write_text(f"loose note {i}", encoding="utf-8")
    text = briefing.build()
    assert text.index("MyndOS") < text.index("Other recent notes")
    assert text.count("loose note") == briefing.UNTAGGED_MAX


def test_the_day_is_recorded_before_anything_is_spoken():
    d = Path(tempfile.mkdtemp())
    briefing.STATE = d / "last.txt"
    briefing.mark_fired(at(16, 0))
    assert briefing.last_fired() == D.isoformat()


if __name__ == "__main__":
    for name, fn in sorted(globals().items()):
        if name.startswith("test_"):
            fn()
    print("ok")
