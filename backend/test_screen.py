"""Self-check for the screen capture. Nothing is captured: ImageGrab is stubbed.

Run: python test_screen.py
"""

import screen
import tools


def test_a_screenshot_needs_his_own_words():
    assert "capture_screen" in tools.unlocked_by("take a screenshot please")
    assert "capture_screen" in tools.unlocked_by("what's on my screen")
    assert "capture_screen" not in tools.unlocked_by("the screen door is stuck")
    assert "capture_screen" not in tools.unlocked_by("read this page")


def test_the_capture_is_written_to_a_file_and_nothing_else():
    import tempfile
    from pathlib import Path

    saved = []

    class FakeImage:
        def save(self, path):
            saved.append(Path(path))

    original = screen.ImageGrab.grab
    screen.ImageGrab.grab = lambda **_: FakeImage()
    screen.SHOTS = Path(tempfile.mkdtemp())
    try:
        msg = screen.capture_screen()
    finally:
        screen.ImageGrab.grab = original
    assert len(saved) == 1 and saved[0].suffix == ".png"
    assert str(saved[0]) in msg


if __name__ == "__main__":
    for name, fn in sorted(globals().items()):
        if name.startswith("test_"):
            fn()
    print("ok")
