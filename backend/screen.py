"""Look at the screen, once, when he asks. Explicit invocation only.

Captures one screenshot and returns it to the model as a file path to describe.
It never records in the background: the tool runs only when his own words
unlock it this turn (see tools.unlocked_by), so a page or document can ask for
a screenshot all it likes and get nothing.

Pillow's ImageGrab does the capture, and Pillow is already installed for the
rest of the stack, so this adds no dependency.

ponytail: one full-screen capture, to a file. Region selection and multi-monitor
choice are the upgrade path; the laptop has one screen in use.
"""

import time
from pathlib import Path

from PIL import ImageGrab

import tools
from tools import Risk

HERE = Path(__file__).parent
SHOTS = HERE / "cache" / "screens"


@tools.tool(
    Risk.EXPLICIT,
    "Take one screenshot of the whole screen, only when he explicitly asks to see "
    "or look at his screen. Returns the file path of the image.",
    unlock=("screenshot", "look at my screen", "what's on my screen", "whats on my screen"),
)
def capture_screen() -> str:
    SHOTS.mkdir(parents=True, exist_ok=True)
    path = SHOTS / f"{time.strftime('%Y%m%d-%H%M%S')}.png"
    ImageGrab.grab(all_screens=False).save(path)
    return f"Screenshot saved to {path}."
