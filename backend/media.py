"""Volume and playback, by sending the keyboard's own media keys.

Windows already knows what volume up means, and the keyboard's media keys are
the one interface to it that needs no admin rights and no new dependency. Each
tool here presses one key, the same way a physical key would be pressed.

Deliberately limited to relative changes: up, down, mute, play/pause, next,
previous. Setting an exact level needs the Windows audio API and a dependency,
and "turn it down a bit" is what gets said across a room anyway.

Risk tier is SAFE: a key press changes what the speakers do, nothing on disk
and nothing sent to anyone. The action log still records each call.

ponytail: media keys act on whatever app has focus. Sending to a specific player
is the upgrade path, and not before a player is named.
"""

import ctypes

import tools
from tools import Risk

# Windows virtual-key codes for the media keys.
VK = {
    "volume_up": 0xAF,
    "volume_down": 0xAE,
    "volume_mute": 0xAD,
    "media_play_pause": 0xB3,
    "media_next": 0xB0,
    "media_previous": 0xB1,
}
_KEYUP = 0x0002


def press(vk: int) -> None:
    """One key down, one key up. keybd_event is in user32, a normal-user call."""
    ctypes.windll.user32.keybd_event(vk, 0, 0, 0)
    ctypes.windll.user32.keybd_event(vk, 0, _KEYUP, 0)


@tools.tool(Risk.SAFE, "Turn the volume up a step.")
def volume_up() -> str:
    press(VK["volume_up"])
    return "Volume up."


@tools.tool(Risk.SAFE, "Turn the volume down a step.")
def volume_down() -> str:
    press(VK["volume_down"])
    return "Volume down."


@tools.tool(Risk.SAFE, "Mute or unmute the speakers.")
def volume_mute() -> str:
    press(VK["volume_mute"])
    return "Toggled mute."


@tools.tool(Risk.SAFE, "Play or pause whatever is playing.")
def media_play_pause() -> str:
    press(VK["media_play_pause"])
    return "Toggled playback."


@tools.tool(Risk.SAFE, "Skip to the next track.")
def media_next() -> str:
    press(VK["media_next"])
    return "Next track."


@tools.tool(Risk.SAFE, "Go back to the previous track.")
def media_previous() -> str:
    press(VK["media_previous"])
    return "Previous track."
