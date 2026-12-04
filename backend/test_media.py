"""Self-check for the media keys. Nothing is pressed: press() is stubbed.

Run: python test_media.py
"""

import media
import tools
from tools import Risk


def _recording():
    sent = []
    media.press = lambda vk: sent.append(vk)
    return sent


def test_every_media_tool_is_safe_and_presses_its_own_key():
    sent = _recording()
    for name, vk in media.VK.items():
        t = tools.REGISTRY[name]
        assert t.risk is Risk.SAFE, name
        t.fn()
        assert sent[-1] == vk, name


def test_each_tool_presses_exactly_one_key():
    sent = _recording()
    tools.REGISTRY["volume_up"].fn()
    assert len(sent) == 1


if __name__ == "__main__":
    for name, fn in sorted(globals().items()):
        if name.startswith("test_"):
            fn()
    print("ok")
