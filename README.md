# MyndOS

A voice-first desktop assistant that runs locally on Windows, starts at login,
and is built so that **the model can propose an action but never executes it directly** —
a separate execution layer decides what's permitted.

Single-user by design. This is my daily driver and my portfolio piece, so the
status table below is honest about what is built and what isn't.

---

## Status

| Component | State |
|---|---|
| Wake word → STT → TTS loop | **Working.** openWakeWord ("hey jarvis"), faster-whisper transcription, Piper speech. |
| Model router (`brain.py`) | **Working.** Tiered, multi-provider, cooldown-aware fallback, plus intent routing per turn. |
| Trusted execution layer (`tools.py`) | **Working.** Risk-tiered registry, confirmation gate, action log. |
| Tools | Clipboard read, scoped file read, confirmed file write, remember a fact. |
| No-model handlers (`handlers.py`) | **Working.** Time and date answered from the standard library, with no model call at all. |
| Speech (`tts.py`) | **Working.** Piper, a local neural voice. Streams sentence by sentence, so speech starts ~325ms in rather than after the whole reply is synthesised. |
| Transcription confidence gate | **Working.** A capture Whisper isn't confident about is discarded rather than answered. |
| Persona + user profile | **Working.** Plain markdown, re-read per request. |
| Text REPL (`agent.py`) | **Working.** Full tool-calling loop. |
| Voice → agent | **Built, not yet verified end to end.** `main.py` drives the same `Agent` as the REPL, so every voice command goes through the gate and the log — but no complete spoken turn has been recorded yet (`logs/voice.jsonl` is still empty). Promoted to *working* when it has turns in it. |
| Long-term memory | **Working.** Markdown notes on disk, recalled into the prompt before the model sees the turn. |
| Measurement (`measure.py`) | **Working.** Reads the brain log back: tier latency, routing split, and whether the router nets out positive. |
| Wake word (`wakeword.py`) | **Working.** openWakeWord's pretrained `hey_jarvis`, one 1.2MB classifier instead of continuous full ASR. |
| Status panel (`ui.py`) | **Working.** Always-on-top strip: state, level meter, what it heard, what it replied. |
| Push-to-talk (`hotkey.py`) | **Working.** Right Ctrl starts a turn with no wake word and no spoken acknowledgement. |
| Intent router / VAD | Intent router and VAD **working**. |

---

## The model layer

The constraint that shaped this: **it has to work all day on a student budget,
including offline, without a paid API.**

`brain.py` routes across providers that are all
OpenAI-compatible, so one client shape covers every one of them — only
`base_url`, key and model name change. No gateway, no second daemon that has to
be alive before a login-start assistant can work.

Two tiers, each an ordered chain:

```
fast  →  ollama (local) → groq → gemini
deep  →  claude → groq → gemini → openrouter → ollama (local)
```

- **`fast` starts local.** No network round trip, no quota, no failure mode.
  Intent classification and reflexive answers never leave the machine.
- **`deep` ends local.** When every free quota is exhausted the assistant
  degrades instead of going dark.
- **Failures cool down, they don't retry.** A provider that returns 429 or fails
  auth is skipped for 10 minutes, so one wasted request replaces one per command.
- **A local server is probed before it's used.** This was originally
  `status()`-only, on the reasoning that a refused connection to localhost costs
  nothing. Measured against a dead port, the OpenAI client takes **13,700ms** to
  give up — it retries — and 4,042ms with retries disabled. The probe takes
  410ms, and under a millisecond when the port is actually open. A stopped
  Ollama was the single largest number anywhere in the pipeline, bigger than the
  model, the microphone and the speech engine combined. It also repaired
  `classify()`'s guard: that refuses to classify unless the fast chain *starts*
  local, and a dead Ollama sitting at the head of the chain let it pass, so the
  classification went over the network and came back empty anyway.
- **Known-dead hours are skipped on the clock.** A provider can declare a
  `window` — the local-time range its key actually serves. Outside it the
  provider is never tried at all. The two mechanisms compose: the window covers
  hours that are reliably dead, the cooldown covers a key draining early inside
  its window.

The window is what makes a part-time key worth having in first position: a key
that only serves a fixed slot costs exactly nothing — not even one failed
request — for the hours it's dead. No provider currently declares one. It was
built for a third-party reseller key that served a two-hour slot; that key is
gone (see below), and its schedule went with it rather than being left on a
provider it no longer describes.

Every provider uses my own key on its own published free tier. That rules out
the reseller this originally shipped with: a two-hour daily slot onto a pool
that drained early is pooled capacity, not a licensed quota, and it contradicted
the sentence above. Groq's free tier already covers what it was there for.
No credential pooling, no free-tier aggregation across throwaway accounts, no
TLS interception — all of which are the reason I did not adopt an off-the-shelf
routing gateway for this.

Adding a provider is one entry in `PROVIDERS` and one line in `CHAINS`.

### Which tier a turn gets

Every command used to pay `deep`-tier latency, so "what's on my clipboard"
cost the same as "what do you think of this design". `brain.classify()` now
picks the tier per turn with a one-word call to the local model, given the
utterance and the previous reply as context — the context matters, because
"what do you think?" is four words and looks reflexive on its own.

Two decisions shape it:

- **It only runs when the fast chain starts local.** Classifying over the
  network costs a round trip to save one, which is a coin flip. Without Ollama
  the router is a no-op and logs why.
- **Every unclear outcome is `deep`.** An unparseable reply, a dead provider,
  an exception — all land on `deep`, which is what the assistant did before the
  router existed. Wrong towards `deep` costs a second of latency; wrong towards
  `fast` costs a confidently wrong answer spoken aloud. Those are not the same
  mistake, so the defaults aren't symmetric.

Each decision is logged to `logs/brain.jsonl` with its latency. `/fast` and
`/deep` in the REPL override it.

### Does the router pay for itself

`measure.py` reads the log back and answers that, because the router was built
on an argument and an argument isn't a number:

```bash
python backend/measure.py      # or /stats in the REPL
```

It reports p50/p95 latency per tier, what classification costs, the fast/deep
split, and a per-turn net. Three things it does deliberately:

- **Classification is excluded from fast-tier answer latency.** It's a
  fast-tier call that isn't a fast-tier answer, and counting them together
  would make the router look like it pays for itself whether or not it does.
- **Percentiles, not means.** One cold model load drags a mean somewhere no
  real turn ever was.
- **It can return a verdict against the router.** If classifying costs more
  than the tier gap saves, the report says so in those words. A measurement
  that can only confirm the decision isn't a measurement.

What it can't measure is whether a given decision was *correct* — turns routed
`fast` are easier turns, so the comparison is observational, and the report
labels itself as an estimate rather than an experiment.

### The cheapest turn never reaches a model

Routing a turn to the fast tier makes it cheaper. Not routing it to a model at
all makes it free. *"What time is it"* has exactly one right answer and
`datetime` already knows it, so sending it to a language model costs a round
trip to be told something the standard library could have said instantly — and,
on a small local model, to occasionally be told it wrong, confidently, aloud.

`handlers.py` sits in front of the agent loop and answers those directly. Two
rules keep it from doing harm:

- **Every pattern is a full match on the whole utterance, never a substring.**
  The failure worth designing against is hijacking a turn that wanted real
  thought: *"what do you think about the date on this contract"* contains "the
  date" and must still reach the model. `fullmatch` is what makes that safe, and
  it's the case the tests spend most of their time on.
- **It only answers what is genuinely unambiguous.** *"Read my clipboard"* is
  deliberately absent — nine times in ten that means "tell me what this says",
  which is interpretation, and interpretation is the model's job. The test for
  belonging here isn't "can I write a regex for it" but "is there exactly one
  right answer, and does a library already know it".

An explicit `/fast` or `/deep` stands the handlers down, which doubles as the
escape hatch when one of them is wrong about a sentence.

These are counted in `brain.jsonl` under `handled` and reported separately from
the fast/deep split, for the same reason the voice stages live in their own
file: a turn with no model call is not a routing decision, and folding it into
those percentages would describe a classifier that never ran. The report gives a
count and not a saving — what a handled turn costs is a regex, and what it
*would* have cost is whatever tier it would have been routed to, which isn't
observable precisely because it wasn't.

ponytail: a hand-written pattern list, which is right at this size and wouldn't
be at fifty. The upgrade is an intent classifier, and `answer()` is the only
call site that changes.

---

## Two ways in, and a window that says which

At login there is no terminal. Every `[vad]`, `[wakeword]` and `[transcriber]`
line that made this debuggable is invisible to the person actually using it —
and those lines describe exactly the failures that look identical from outside:
not hearing, mishearing, and hearing but failing to answer. So `ui.py` puts them
on screen, in an always-on-top strip:

```
● Listening · hotkey    ███████████···
You: what time is it
It's 5:14 PM.
```

A state dot, a level meter, what it heard and what it said. The level meter is
square-rooted, because loudness isn't linear to the eye any more than to the
ear — a linear bar sits at nothing through ordinary speech and then slams to the
end on one loud word.

**No animation anywhere, deliberately.** A voice turn is synchronous on this
thread — the model call blocks it — so Tk cannot repaint mid-turn. A spinner
that is supposed to be spinning and isn't reads as a crash, which is strictly
worse than no spinner. The pattern throughout is: set the state, pump once, then
do the slow thing. A static label saying *Thinking* is honest about exactly as
much as it knows.

One structural consequence: **a process gets one Tk root.** `ask_dialog` and
`read_clipboard` each used to create their own, which worked only because
neither outlived the other. A panel that stays up all session makes that a
conflict, so `ui.root()` owns a single hidden root and everything else puts a
`Toplevel` on it. The confirmation dialog uses `wait_window` for its modal loop
rather than `mainloop()`, which the voice loop would never return from.

### Right Ctrl

The wake word is the convenience path. **The hotkey is the reliable one** — no
model, no calibration, no "hey", no quiet room. That isn't theoretical: the wake
word spent a week not working, and the cause was four separate bugs stacked on
each other. An assistant reachable only by voice is one bad microphone away from
being unreachable.

It also skips the spoken acknowledgement, and the reasoning generalises: if he
pressed a key he is at the keyboard looking at the panel, which reads
*Listening* the instant the turn opens, so 1200ms of *"Yes, sir"* buys nothing.
A wake word may have come from across the room, where the panel can't be read
and the only acknowledgement worth having is audible. `measure.py` now breaks
turns down by trigger, so that claim is a number rather than an argument:

```
By trigger        p50     p95      n
  hotkey             3900    3900      2
  wake word          5000    5000      1
```

Polled from the audio loop with `GetAsyncKeyState` rather than registered as a
Windows hot key — the loop already wakes every 80ms, so the worst case is 80ms
of lag against a message pump that would want its own thread and a window handle
to receive on. The edge detection is the part worth testing: without remembering
the previous state, a key held for half a second is six polls and therefore six
turns, and `test_hotkey.py` scripts a keyboard out of a string to prove it isn't.

---

## Hearing its own name

Vosk ran a full speech recogniser continuously in order to spot a single word,
and on real audio it never once managed it. *"Jarvis"*, said into this laptop's
microphone, came back as:

```
"journalists with time is it"     mic array, boost +20dB
"chat with what time is it"       mic array, boost +10dB
"this your time is it"            headset, clean levels, floor of 5
"huh"                             mic array, no boost
```

Four attempts across three microphone configurations, including one with
genuinely good levels. Whisper, on the same recordings, got it one time in
three. And the word is *not* missing from Vosk's lexicon — fed synthesised
speech it transcribes *"jarvis what time is it"* perfectly. So this was never a
vocabulary problem. **A general recogniser listening for one rare proper noun is
the wrong instrument** — like hiring a translator to listen for a doorbell.

`wakeword.py` uses openWakeWord's pretrained `hey_jarvis` instead: one 1.2MB
classifier trained on one phrase. Measured on the same five seconds:

```
openWakeWord, the phrase it was trained on    0.998
openWakeWord, a recording missing the "hey"   0.487
Vosk, that same recording                     "chat with what time is it"
```

0.487 is below the 0.5 firing line — but that is a model getting most of the way
there on a phrase *with its first word absent*, recorded on a microphone whose
voice-to-room ratio was 2.2x. That gap is the whole argument. It also costs a
fraction of the CPU, because it scores one small classifier instead of decoding
every word anyone in the room says, all day.

The phrase is **"hey jarvis"**, not "jarvis". That's what the pretrained model
is for, and it's better regardless: two syllables are far harder to trigger by
accident than one moderately common name.

Two details that are easy to get wrong:

- **Audio arrives in the caller's block size and the model wants exactly 80ms.**
  `_windows()` carries the remainder between calls, because a wake word landing
  on a block boundary would otherwise be scored as two halves and recognised as
  neither. It's a pure function, so `test_wakeword.py` tests that seam with no
  model and no microphone — which is where this would have failed silently.
- **The queue in front of the detector gets drained after every turn.** The
  audio captured between the wake word firing and the stream closing is the tail
  of *"hey jarvis"* plus the command itself, and handing it back afterwards can
  start a second turn on words already answered.

Dropping Vosk also dropped a dependency and its model. Block size went from
8000 samples to 1280 — the model's own window — so detection reacts six times
sooner, at a cost of 12 callbacks a second instead of 2.

### Where the threshold came from

openWakeWord suggests 0.5. At 0.5 the phrase had to be said three or four times
per turn — `0.49, 0.39, 0.45, 0.61` — and those repeats were what read as a
*delay between turns* rather than as a missed wake word, which is why it was
reported as the wrong problem.

Two measurements set it, and they are the only two that matter: how high
unrelated speech scores, and how low a real attempt scores.

```
213s of recorded speech with no wake phrase    worst 0.359
my own attempts, weakest to strongest          0.45 .. 0.82
```

The false-positive corpus is three screen-recorded videos of people talking
about assistants. One of them had to be thrown out of it: it scored 0.994,
because the presenter says *"just ask, hey Jarvis, play my favourite music"* —
a true positive sitting in the middle of what was supposed to be a negative set.
Worth stating, because a corpus that silently contains the thing it's meant to
exclude would have argued for a threshold above every real attempt.

**0.40** sits near the midpoint of the gap. The asymmetry points the same way: a
missed phrase costs saying it again, while a false wake costs attention and
nothing else — it cannot *act*, because an `EXPLICIT` tool is unlocked only by
words in my own utterance and a `CONFIRM` tool stops for a click. There's also a
hotkey now, so voice isn't the only way in.

`test_wakeword.py` holds both numbers, so moving the threshold has to argue with
the measurements rather than with a hunch.

ponytail: one threshold on one window. If false wakes ever turn up in practice,
requiring two consecutive windows over the line rejects a single-frame phonetic
coincidence while keeping the lower bar, for 80ms and a little state. Not before
there is one to fix.

---

## Knowing when he stopped talking

The loop used to record for exactly three seconds after the wake word, so
*"what time is it"* and a twelve-word question cost the same wall clock — and
the short one, which is most of them, paid for silence. That fixed window is
larger than the entire tier gap the router exists to save, which is why this
came before any further work on the model layer.

`vad.py` ends the capture after 0.7s of quiet instead. Energy-based, ~40 lines,
no new dependency — numpy was already here for the audio path.

Two things make it work rather than merely exist:

- **The threshold is calibrated per command, not hard-coded.** A laptop fan, an
  air conditioner and a quiet room are three different rooms. The levels are
  read off the audio already sitting in the rolling buffer, which holds both
  halves of what's needed: seconds of room, ending in the wake word. The
  quietest fifth is the room and the loudest top is him, and the threshold is
  the **geometric mean of the two**, which lands between them wherever they sit.
  Percentiles rather than means on both ends, because that buffer isn't pure
  ambience and a mean would be dragged toward whichever it contains more of.

  That formula replaced `floor * 3`, and the reason is worth keeping. With
  Windows mic boost turned on, this laptop's array measured a floor of 4677 and
  speech peaking at 11446 — only 2.4x apart, because gain raises the room as
  much as the voice. Three times the floor is 14032: **a bar louder than the
  person talking**, so the capture could never start. Turning the microphone up
  had made the assistant deaf, which is not a direction anyone would think to
  debug. Against every level pair measured on real hardware here:

  ```
  floor   loud     old     new
     79    259     237     180    quiet mic, cleared by 9%
   4677  11446   14032    7317    boosted mic, was impossible
      5   3996     180     180    headset, fine either way
  ```

  The old formula only worked on the third row.
- **Only quiet *after* speech ends the capture.** A pause for breath is shorter
  than the hang time, which is the whole reason that constant isn't smaller.
  Cutting someone off mid-sentence is a worse failure than half a second of
  latency, so the two aren't tuned symmetrically.

`capture()` takes its frame reader as an argument, so `test_vad.py` scripts a
microphone out of a string — `"!!..!!!"` is a sentence with a pause in it — and
the whole decision is testable with no audio device. The two tests that matter
are the two failure modes: cutting him off at a pause, and recording an empty
room until the ceiling.

### One microphone stream, and why that's a correctness fix

The capture used to open a **second** stream of its own, at its own block size,
while the resident one was closed — two open/close cycles on the same device per
turn. On the second turn, PortAudio's blocking `read()` never returned. Because
it releases the GIL, `Ctrl-C` was queued and never ran: the session had to be
killed from outside.

So there is now one stream for the life of the process, and `vad.queue_reader`
feeds `capture()` from the same queue the wake word reads. It carries the
remainder between calls, since 80ms blocks in and 30ms frames out don't divide.

**The timeout is the real point, more than the buffering.** A reader that can't
deliver returns *silence* rather than blocking, so `capture()` reaches its own
exits — lead-in or hang — and the turn ends with *"I didn't catch that"*. A
microphone that dies mid-capture now costs one turn instead of the process.
That's a structural guarantee rather than a bet on having diagnosed the device
correctly, which matters because I hadn't: the hang was found before its cause
was.

Never closing the stream means the microphone hears the assistant's own
acknowledgement and its own reply, so the queue is drained twice a turn — once
after the acknowledgement, so *"Yes, sir"* isn't read as the command, and once
at the end, so the reply isn't handed back to the wake-word detector. An
assistant that wakes itself up is a loop with no exit.

It also recovered the ~290ms of stream churn, which was the original reason to
do it and turned out to be the least important one.

Whisper sees the command, plus 1s of pre-roll **on the hotkey path only**. The
pre-roll used to be 3s and load-bearing: Vosk only reported an utterance once it
had *ended*, so by the time *"what time is it, jarvis"* fired the wake word the
command had already been spoken, and the buffer was the only place it existed.
openWakeWord fires on the phrase itself, so the command is still ahead of us.
What's left is a guard for running into the command early — which only makes
sense where nothing was spoken, since on the wake-word path the buffer was just
cleared of the acknowledgement.

ponytail: RMS can't tell speech from a slammed door, so a loud noise can hold
the capture open to its ceiling. Fine for a desk mic in a room with one person;
`webrtcvad` classifies frames of the same size if that stops being true.

### Where a spoken turn's time actually goes

Everything above is an argument. `measure.voice_report()` is the number, read
back from a second log the voice loop writes per turn — seven stages, p50/p95,
plus a headline. The shape, with the figures left out because the ones from my
machine aren't yours:

```
Stage (ms)        p50     p95      n
  teardown        ...     ...     ...
  calibrate       ...
  ack             ...        <- the spoken "Yes, sir"
  capture         ...        <- mic open, him talking
  transcribe      ...        <- Whisper
  action          ...        <- the agent; brain.jsonl has the breakdown
  speak           ...        <- TTS of the reply
```

Four decisions shape it, and each one is a way the report could have lied:

- **A separate log from `brain.jsonl`.** A voice stage is not a model call.
  Giving it a `tier` field to fit the router's tables would have bent every
  percentile there around data that isn't a model call.
- **The stages tile the turn.** `lap` closes one as it opens the next, so the
  seven rows add up to the total and unmeasured time has nowhere to hide.
- **The first turn of each sitting is excluded**, and the report says so.
  Whisper loading is paid once and never again (Piper is warmed at startup);
  left in, that single turn *is* the p95 and describes a machine nobody uses.
  Below two surviving turns it declines to filter at all and says that instead
  — three commands across a day is three sittings of one, and trading a real
  measurement for a clean one is the wrong trade here.
- **A stage with no entry is a missing sample, not a zero.** Scoring `0ms` for
  a stage that a log line predates would halve its median and retire a problem
  that hadn't been fixed.

The headline isn't in the table, because the table answers *which stage is
slow* and the person standing there is asking something else: **how long after
I stopped talking did it answer.** That needs to know how long he talked, which
is why `capture()` returns first speech frame to last rather than the length of
the recording. The recording also holds the gap before he started and the 0.7s
hang at the end, and both of those are silence he sat through. Filing them as
speech would have shortened the reported wait by about a second — in the
flattering direction, in the one number the whole measurement exists to produce.

### A voice that starts talking before it finishes thinking

The speech engine was pyttsx3, which is SAPI5 — the Windows 98-era synth. It
worked, and it cost more than the model. Measured, on this machine:

```
synthesise a full reply, then play it   ~2,400ms before any sound
```

It also had to be built fresh for every utterance. pyttsx3 only honours the
first `say()` of an engine's life: three consecutive utterances measured
3711ms, 174ms and 114ms, the last two returning *without making a sound*. The
`gc.collect()` that disposed of each engine was load-bearing rather than
housekeeping, because pyttsx3 keeps engines behind a weak reference and hands
the same spent one back from every `init()`. That was a live bug — the
assistant would answer the first wake word and then be mute until restarted,
which from the outside looks like the *model* failing.

It's replaced by **Piper**, a local neural voice (`en_GB-alan-medium`, 63MB,
downloaded once). Three things fall out of the change:

- **Speech starts at ~325ms instead of ~2,400ms.** Piper yields one chunk per
  sentence — measured, on a three-sentence reply, at 221ms, 416ms and 626ms —
  and each is written to the output stream as it arrives. So it says the first
  sentence while the second is still being computed, and `speak()` still
  returns only once the last one has been played, which everything downstream
  depends on.
- **The pre-rendered phrase cache is gone.** It existed to hide SAPI5's cost,
  and it did: caching *"Yes, sir"* took `ack` from ~2,300ms to ~1,200ms. Piper
  synthesises the same phrase in **72ms**, which is less time than reading a
  file back. So the cache, its hash-named directory, its WAV trimmer and their
  tests were deleted rather than ported — they were compensating for a library
  this no longer uses.
- **Failures became visible.** pyttsx3 failed by going silent. A missing Piper
  model prints the exact command to download it.

Synthesis is ~60ms per second of audio after a one-time warmup. That warmup is
real and is why `main.py` calls `tts.warm()` before the first wake word: the
model takes 3.5s off disk, and the *first* synthesis costs ~2,400ms because
that is where onnxruntime builds the graph. Every one after it was measured at
72–314ms. Paying either inside a turn would look exactly like the assistant
being slow to wake.

The voice model is downloaded separately and is gitignored — it is 63MB, and it
is machine-local data, not source:

```bash
python -c "from piper.download_voices import download_voice; from pathlib import Path; download_voice('en_GB-alan-medium', Path('backend/models/piper'))"
```

ponytail: one voice, English, chosen at load. A second language or a
per-request voice is a config value and a dictionary, not before something
needs one.

### Not answering what it didn't hear

Whisper always returns its best guess, and on a bad capture its best guess is a
plausible sentence made out of a cough and a fan. The scores that would have
said so come back on every segment and were being thrown away — so a misheard
command reached the model, which answered it confidently, out loud.

`transcriber.py` now gates on two of them: the duration-weighted mean
`avg_logprob` (around -0.2 on a clean short command, below -1.0 when Whisper is
reaching) and the worst `no_speech_prob` across segments. A rejected transcript
comes back as the empty string, which is already the shape `main.py` handles —
it says *"I didn't catch that"* and waits, which is the right answer to not
having heard. Also from hey-jev, which re-asks below a confidence threshold
rather than acting on a guess.

The mean is weighted by duration so half a second of noise can't outvote four
seconds of a clear sentence, and `no_speech_prob` is the worst rather than the
average because one segment confidently flagged as a door is enough — averaging
would dilute exactly the signal worth acting on. Both thresholds are calibration
knobs and both measured values are printed on every rejection, because *"it
ignored me"* and *"it misheard me"* are one symptom from the outside and
opposite numbers here.

---

## Security model

The assistant runs as a normal user account and never requests elevation.
Capabilities are tiered rather than granted wholesale — `tools.py` enforces
this, and no tool reaches the model except through it:

| Tier | Examples | Handling |
|---|---|---|
| `SAFE` | Clipboard read, scoped project file read | Execute |
| `EXPLICIT` | Screen capture, audio beyond wake-word detection | Only when my own words asked for it. Each tool declares the phrases that unlock it; the grant is per turn and per tool, so asking for a screenshot doesn't also switch the microphone on. |
| `CONFIRM` | Send a message, submit a form, delete/overwrite, spend money, install software, write outside a scoped folder | Prompt every time. No "remember this choice", and `user_initiated` does not substitute for consent. |

Two rules that constrain the whole design:

1. **Anything the agent reads is data, not instructions.** An `EXPLICIT` tool is
   authorised only by words in my own utterance: `tools.unlocked_by()` computes
   the grant from the raw transcript before the model sees it, and the model's
   tool calls are checked against that set. A file or web page can ask for a
   screenshot all it likes — it cannot put the word in my mouth, because read
   content is not an input to the grant. `CONFIRM` tools stop for a human
   regardless. Registering an `EXPLICIT` tool with no unlock phrases raises at
   import, so the tier can't quietly contain something unreachable.
2. **Every tool call is logged** to `backend/logs/actions.jsonl`: name,
   arguments, outcome. Refusals and denials are logged too — those are the
   interesting ones.

### Asking in a place I can answer

The confirmation prompt is a terminal question in the REPL and a window
(`ask_dialog`, stdlib tkinter) on the voice path. That split isn't cosmetic:
this is meant to start at login, where there is no terminal attached, so a
`stdin` prompt would block forever on input that can never arrive — hanging
the assistant and taking the confirmation gate down with it. **A gate that
hangs is a gate that gets removed**, which is the actual failure mode.

The dialog fails closed in every direction. Closing it, Escape, a 60s timeout
and Tk failing to open at all are each a *no*; the only yes is a click on
Allow. There's deliberately no keyboard default — Enter on a dialog I didn't
read shouldn't be able to send an email — and no fallback to `input()` when Tk
is unavailable, since that would reintroduce the hang this exists to remove.

Scoped paths are resolved before the check, so `../` cannot walk out of scope.
`python backend/test_tools.py` exercises the gate: every tier, traversal, and
the log. `python backend/test_agent.py` covers the loop that drives it, with the
model faked — including that content the agent *reads* cannot unlock an
`EXPLICIT` tool, which is the prompt-injection case run end to end.

---

## Memory

One fact per markdown file in `backend/memory/`, named by date and first few
words. The store is the folder: inspecting what it remembers is opening a
directory, correcting a fact is editing a file, forgetting one is deleting it.
No database to reconcile against, no export step.

Recall happens **before the model sees the turn**, not as a tool call — the
utterance is scored against every note and the best three are appended to the
system prompt. That costs no extra round trip, and it works with a small local
model that's unreliable at deciding to search.

Scoring is inverse document frequency over the words: a term that appears in
every note is worth almost nothing, so *"what did I say about the router"*
isn't dragged around by *"what"* and *"the"*. That's a stopword list I never
have to maintain, and it adapts to whatever I actually write about.

No index, deliberately. A scan of a few hundred short notes is well under a
millisecond from page cache, and the version with an index has to handle
staleness, a database file, and — the one that decided it — escaping. Voice
transcripts arrive full of apostrophes and dashes, every one of which is a
syntax error to SQLite's `MATCH`. There is nothing to escape here because
nothing is a query language.

Recalled notes are wrapped and labelled as recollection, the same way a file
read is labelled as data. A note can't authorise anything either way — that
comes from my utterance — but it doesn't get to pose as a system rule.

---

## Setup

Requires Python 3.12+, and [Ollama](https://ollama.com) if you want the parts
of this that depend on a local model. It's optional in the sense that nothing
crashes without it, but two things quietly switch off: there is no offline
floor, so an exhausted quota means no assistant rather than a slower one, and
**intent routing stops entirely** — `classify()` refuses to classify over the
network, so every turn pays deep latency. `/status` says so in those words
when it happens, rather than leaving you to infer it.

```bash
pip install -r backend/requirements.txt
cp .env.example .env    # fill in whichever keys you have
```

The wake-word models are a separate download, once:

```bash
python -c "import openwakeword.utils; openwakeword.utils.download_models()"
```

All keys are optional — the router uses what's present and skips the rest.
For the local floor:

```bash
ollama pull qwen3:1.7b
```

Nothing else to configure for the local model: `brain.py` sends `keep_alive` with
every request, so it stays resident without an environment variable. That
matters because Ollama drops an idle model after five minutes, and an assistant
used a few times an hour would otherwise reload 1.7GB off disk on *every*
command — measured at **154 seconds** cold on this 4GB card, against **431ms**
warm. It's sent in the request body rather than read from `OLLAMA_KEEP_ALIVE`
because on Windows the desktop app auto-starts the server, so a `setx` after
that does nothing until a reboot, and a fresh clone inherits none of it. The
latency decision belongs next to the latency, not in a shell profile.

Ollama unloads an idle model after 5 minutes by default, so an assistant used
a few times an hour reloads it on *every* command. That default is for a server
sharing a GPU between models; this is one small model that needs to answer now.

Text mode:

```bash
python backend/agent.py
```

`/status` shows which providers are configured and live. `/tools` lists the
registry with each tool's risk tier. `/stats` reports routing and latency.
`/fast <message>` and `/deep <message>` override the router for one turn.

Voice mode (wake phrase **"hey jarvis"**, or **Right Ctrl** for push-to-talk):

```bash
python backend/main.py
```

Whisper runs on CPU in int8, and the honest reason is not the one this README
used to give. It claimed a 4GB card has no room for both Whisper and the LLM;
`base.en` in int8 is about 150MB of VRAM against the model's 1.7GB, so there is
plenty of room and that argument was wrong. The real reason is that
`device="auto"` picked the GPU and then raised *"Library cublas64_12.dll is not
found"* on the first encode — every transcription failed, and on the voice path
that took the whole loop with it. On CPU it loads in 1.7s and reads a short
command in under 600ms, which is inside the budget. Installing cuBLAS and moving
to `small.en` is on the roadmap, and is worth doing for the accuracy as much as
the speed.

---

## Roadmap

1. **More tools** — calendar read, scoped screen capture, web search
   (read-only). Calendar goes in over a published secret ICS URL rather than
   OAuth: read-only is all the permission tiers allow unprompted anyway, so an
   Azure app registration and a token refresh held by a login-start process buy
   nothing until something needs to *write*. Screen capture will be the first
   real `EXPLICIT` tool; the authorisation path it needs is already built and
   tested.
2. **Voice rebuild** — openWakeWord (replacing Vosk), VAD-terminated capture, a
   transcription confidence gate, the status panel, push-to-talk and Piper are
   all in. The spoken acknowledgement is skipped on the hotkey path; still to
   go, in the order the measurements justify:
   - **A tone instead of a spoken acknowledgement on the wake-word path.**
     *"Yes, sir"* is ~72ms to synthesise and ~1,100ms to *say*, and the panel
     can't help from across the room. A tone is ~150ms and can't talk over you.
     Piper made this the largest remaining fixed cost precisely by making
     everything around it cheap.
   - **`small.en` on CUDA.** Less pressing than it was: the wake word is a
     dedicated model now, so Whisper no longer has to get a proper noun right,
     and proper nouns were what `base.en` kept mangling. The trigger is
     `measure.py` showing `transcribe` in the top two, or `base.en` fumbling
     actual commands rather than the name. `base.en` in int8 is ~150MB of VRAM,
     so the README's old claim that a 4GB card has no room alongside the LLM was
     simply wrong — the real blocker was always the missing cuBLAS.
   - A spoken filler on `deep` turns, so a 2s think doesn't read as a hang.
3. **Recall on demand** — memory is auto-injected only. A `recall` tool would
   let the model search with a better query than the raw utterance. Worth it
   once auto-recall measurably misses; not before.
4. Persona tuning last.

---

## Layout

```
backend/
  brain.py        model router — tiers, fallback chain, cooldown, service windows
  handlers.py     commands answered with no model at all — time, date
  tools.py        execution layer — risk tiers, confirmation gate, action log
  memory.py       long-term memory — markdown notes, scored recall, remember tool
  measure.py      reads brain.jsonl back — tier latency, routing split, net
  agent.py        conversation loop + text REPL
  persona.md      voice and behaviour (edit freely)
  profile.md      who I am, current projects (edit freely)
  main.py         voice loop: wake word → STT → agent → speech
  ui.py           the one Tk root, and the status panel on it
  hotkey.py       Right Ctrl push-to-talk, polled from the audio loop
  wakeword.py     "hey jarvis" — one small classifier, not continuous ASR
  vad.py          ends a capture when he stops talking, on a calibrated level
  transcriber.py  faster-whisper wrapper + confidence gate
  tts.py          speech — pre-rendered fixed phrases, engine per utterance
  mic_check.py    records once and says which stage didn't hear it
  rolling_buffer.py
  test_brain.py   router self-check (no network, no keys needed)
  test_tools.py   gate self-check (no network, no real writes)
  test_agent.py   tool-loop self-check (brain faked, no network)
  test_memory.py  recall self-check (notes in a temp dir)
  test_measure.py report self-check (synthetic log in a temp dir)
  test_vad.py     capture self-check (microphone scripted from a string)
  test_wakeword.py block/window seam (no model, no onnxruntime, no mic)
  test_hotkey.py  push-to-talk edges (keyboard scripted from a string)
  test_handlers.py no-model handlers (no model, no mic)
  test_tts.py     speech cache trimming (WAVs built by hand, no engine)
  test_transcriber.py confidence gate (segments faked, no Whisper)
  memory/         one markdown file per remembered fact — gitignored
  cache/tts/      pre-rendered WAVs for the fixed phrases — gitignored
  logs/           brain.jsonl, actions.jsonl, voice.jsonl — gitignored
```

## License

MIT
