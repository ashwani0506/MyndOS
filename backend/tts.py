"""Speech, from a local neural voice. No cache, no engine dance, no SAPI5.

Three things this file used to be, and no longer is.

**It used to build an engine per utterance.** pyttsx3 only honoured the first
`say()` of an engine's life -- three consecutive utterances measured 3711ms,
174ms, 114ms, the last two returning without making a sound -- so each one got
a fresh engine and a `gc.collect()` to stop pyttsx3 handing back the spent one.
Piper's voice object is a loaded model, reusable for as long as the process
lives, so both the workaround and its 84ms of setup per sentence are gone.

**It used to pre-render fixed phrases to WAV.** That existed to hide SAPI5's
cost, and it worked: caching *"Yes, sir"* took the acknowledgement from ~2300ms
to ~1200ms. Piper synthesises the same phrase in **72ms**, which is less time
than reading a file back would take. So the cache, its hash-named directory,
its WAV trimmer and their tests are all deleted rather than ported -- the
reason for them was a library this no longer uses.

**It used to synthesise the whole reply, then play it.** Piper yields one chunk
per sentence: measured on a three-sentence reply, chunk 0 at 221ms, chunk 1 at
416ms, chunk 2 at 626ms. Writing each to the output stream as it arrives means
speech starts after the first sentence is ready instead of after the last one.
Time to first sound goes from ~2400ms to ~220ms, and the rest plays while the
following sentences are still being computed.

The perceived latency of the whole turn is now set by the model, the VAD and
the acknowledgement -- not by the speech engine, which is what it should have
been all along.

ponytail: one voice, English, chosen at load. A second language or a
per-request voice is a config value and a dictionary; not before something
needs one.
"""

import threading
from pathlib import Path

import sounddevice as sd
from piper import PiperVoice

HERE = Path(__file__).parent
MODELS = HERE / "models" / "piper"

# British male, and "medium" rather than "high" on purpose: the high models are
# several times the compute for a difference nobody asked for on a voice that is
# reading short commands across a room.
VOICE = "en_GB-alan-medium"


class TTS:
    def __init__(self, name: str = VOICE):
        self.name = name
        self._voice = None
        # Serialises speech: two utterances at once is one talking over the
        # other, and a shared output stream is not something to write to twice.
        self._lock = threading.Lock()

    def _voice_or_none(self):
        """The loaded voice, or None with a printed reason.

        Returned rather than raised because every caller is on the voice path,
        where a speech engine that cannot start must cost the sentence and not
        the turn. The message says what to run, because a missing model file is
        the one failure here that is the operator's to fix.
        """
        if self._voice is not None:
            return self._voice
        model = MODELS / f"{self.name}.onnx"
        config = MODELS / f"{self.name}.onnx.json"
        if not model.exists() or not config.exists():
            print(
                f"[tts] No voice at {MODELS}. Run this once:\n"
                f'  python -c "from piper.download_voices import download_voice; '
                f"from pathlib import Path; download_voice('{self.name}', "
                f"Path('{MODELS.as_posix()}'))\"",
                flush=True,
            )
            return None
        try:
            self._voice = PiperVoice.load(model, config_path=config)
            return self._voice
        except Exception as e:
            print(f"[tts] Could not load {model.name}: {type(e).__name__}: {e}")
            return None

    def warm(self) -> None:
        """Load the model and run one throwaway synthesis, at startup.

        Both halves are load rather than speech. The model is 3.5s off disk,
        and the *first* synthesis costs ~2400ms because the first pass through
        onnxruntime is where the graph gets built -- every one after it was
        measured at 72-314ms. Paying that on the first wake word would look
        exactly like the assistant being slow to wake.
        """
        with self._lock:
            voice = self._voice_or_none()
            if voice is None:
                return
            try:
                for _ in voice.synthesize("Ready."):
                    pass
            except Exception as e:
                print(f"[tts] Warm-up failed: {type(e).__name__}: {e}")

    def speak(self, text: str) -> None:
        """Say `text`, out loud, returning once it has been said.

        Blocks until playback finishes, which every caller relies on: the voice
        loop drains the microphone queue afterwards specifically because it
        heard this.
        """
        if not text:
            return
        with self._lock:
            voice = self._voice_or_none()
            if voice is None:
                return
            try:
                # The rate comes from the model rather than a constant here:
                # voices are trained at different rates, and playing one back
                # at the wrong rate makes it sound sped up or sluggish in a way
                # that is easy to blame on the voice.
                with sd.RawOutputStream(
                    samplerate=voice.config.sample_rate, channels=1, dtype="int16"
                ) as out:
                    for chunk in voice.synthesize(text):
                        out.write(chunk.audio_int16_bytes)
            except Exception as e:
                # An audio device that will not open, or a synthesis that
                # fails mid-sentence. Either costs the sentence, not the loop
                # that is meant to survive from login to shutdown.
                print(f"[tts] speak failed: {type(e).__name__}: {e}")


# Shared instance. The lock inside it is what serialises speech, so every
# module speaks through this one.
tts = TTS()
