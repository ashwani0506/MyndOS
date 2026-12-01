"""Self-check for the conversation loop. No microphone, no speaker, no model.

The real `main()` runs, with every piece of hardware swapped for a stand-in:
the hotkey presses once, then Ctrl-C's; `vad.capture` is scripted to say
whether he spoke. What is left is the control flow this file exists to pin --
when a conversation keeps going, when it stops, and that the assistant never
hears its own reply as his next sentence.

Run: python test_main.py
"""

import types
from unittest import mock

import numpy as np

import main
import vad

SPEECH = (b"\x00\x10" * 480, 1.0)  # a recording, and a second of talking in it
SILENCE = (b"", 0.0)


def _run(script):
    """Run main() through one hotkey turn. Returns (said to agent, captures)."""
    said, captures, stream = [], [], {}
    script = iter(script)

    class Stream:
        def __init__(self, callback, **_):
            stream["callback"] = callback
        start = stop = close = lambda self: None

    class Hotkey:
        presses = iter([True])

        def pressed(self):
            if next(self.presses, False):
                return True
            raise KeyboardInterrupt  # second poll: the turn is over, stop

    class Agent:
        def __init__(self, confirm):
            self.pending = []

        def resolve_pending(self, text):
            return None

        def say(self, text):
            said.append(text)
            return "Noted."

    def speak(text):
        # The microphone hears every reply: push one loud block, exactly as
        # the stream callback would while the speaker is playing.
        loud = np.full((main.BLOCKSIZE, 1), 8000, dtype=np.int16)
        stream["callback"](loud, main.BLOCKSIZE, None, None)

    def capture(read_frame, level, lead_in=vad.LEAD_IN_SEC, **_):
        follow_up = lead_in == main.FOLLOW_UP_SEC
        # What a follow-up hears first must be the room, not the reply.
        heard = vad.rms(read_frame()) if follow_up else None
        captures.append((follow_up, heard))
        return next(script)

    # The panel: every method a no-op, so a readout can't fail a logic test.
    quiet = type("Quiet", (), {"__getattr__": lambda self, _: (lambda *a, **k: None)})

    with mock.patch.object(main, "sd", types.SimpleNamespace(InputStream=Stream)), \
         mock.patch.object(main, "ui", types.SimpleNamespace(Panel=quiet)), \
         mock.patch.object(main, "WakeWord", lambda: types.SimpleNamespace(
             reset=lambda: None, heard=lambda _: False, last_score=0.0)), \
         mock.patch.object(main, "Transcriber", lambda: types.SimpleNamespace(
             transcribe_bytes=lambda _: "and then?")), \
         mock.patch.object(main, "tts", types.SimpleNamespace(
             warm=lambda: None, speak=speak)), \
         mock.patch.object(main, "Agent", Agent), \
         mock.patch.object(main, "Hotkey", Hotkey), \
         mock.patch.object(main.measure, "log", lambda _: None), \
         mock.patch.object(main.vad, "capture", capture), \
         mock.patch.object(main.vad, "queue_reader",  # an empty read waits 10ms, not 1s
                           lambda q, rate, real=vad.queue_reader: real(q, rate, timeout=0.01)), \
         mock.patch.object(main.time, "sleep", lambda _: None):
        main.main()
    return said, captures


def test_silence_in_a_follow_up_window_ends_the_conversation():
    """Two exchanges, then he says nothing. Two answers, and the silent window
    is not transcribed, answered, or met with "I didn't catch that"."""
    said, captures = _run([SPEECH, SPEECH, SILENCE])
    assert said == ["and then?", "and then?"], said
    assert [f for f, _ in captures] == [False, True, True], "first, then follow-ups"


def test_the_reply_is_not_heard_as_the_next_sentence():
    """The microphone stays open through every reply now. If the settle and
    drain were missing, a follow-up's first frame would be the reply's 8000
    instead of silence -- the start of an assistant talking to itself."""
    _, captures = _run([SPEECH, SPEECH, SILENCE])
    for follow_up, heard in captures:
        if follow_up:
            assert heard == 0.0, f"follow-up opened on the reply (rms {heard})"


def test_a_window_that_never_goes_quiet_is_still_bounded():
    """A TV, or someone else talking, can keep every window from closing on
    silence. The cap is what makes follow-ups bounded rather than continuous:
    the wake word re-arms after MAX_FOLLOW_UPS, however much is being said."""
    said, captures = _run([SPEECH] * 50)
    assert len(said) == main.MAX_FOLLOW_UPS + 1, len(said)
    assert len(captures) == main.MAX_FOLLOW_UPS + 1


if __name__ == "__main__":
    for name, fn in sorted(globals().items()):
        if name.startswith("test_"):
            fn()
    print("ok")
