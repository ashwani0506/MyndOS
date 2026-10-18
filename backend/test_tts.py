"""Self-check for the speech module. No model, no audio device, no sound.

The cache that used to live here is gone, so most of what this file asserted is
gone with it. What remains is the one property that still matters and can be
checked without a voice file: **a missing model costs the sentence, not the
loop**. pyttsx3 used to fail the other way -- silently, from the second
utterance on -- and that cost an evening of debugging the wrong file.

Run: python test_tts.py
"""

import tts


def test_a_missing_voice_is_reported_and_does_not_raise():
    """The voice loop calls this from a turn that is meant to survive. A model
    file that isn't there must return quietly, having said what to run -- not
    raise into the loop and take the assistant down."""
    t = tts.TTS("no-such-voice-at-all")
    assert t._voice_or_none() is None
    # Idempotent: a second attempt reports again rather than caching a failure
    # as if it were a voice.
    assert t._voice_or_none() is None


def test_speaking_with_a_missing_voice_is_a_no_op():
    """speak() is called from inside a turn, with the microphone drained right
    after it. Returning without saying anything is the correct failure."""
    t = tts.TTS("no-such-voice-at-all")
    t.speak("this will not be spoken")
    t.warm()


def test_empty_text_does_not_touch_the_model():
    """main.py can reach here with "" when a turn produced nothing. Raising for
    an empty string would turn a handled case into a crash, and loading a
    63MB model to say nothing would be worse."""
    t = tts.TTS("no-such-voice-at-all")
    t.speak("")
    assert t._voice is None, "empty text must not load the voice"


def test_the_voice_name_is_part_of_the_path():
    """The model is found by name, so a typo is a clear missing-file message
    rather than a wrong voice or an exception from inside onnxruntime.

    The directory is deliberately *not* asserted to exist: it holds a 63MB
    download and is gitignored, so a fresh clone would fail a test about path
    construction for a reason that has nothing to do with it.
    """
    a, b = tts.TTS("alpha"), tts.TTS("beta")
    assert a.name != b.name
    assert tts.MODELS.name == "piper"
    assert tts.MODELS.parent.name == "models"


if __name__ == "__main__":
    for name, fn in sorted(globals().items()):
        if name.startswith("test_"):
            fn()
    print("ok")
