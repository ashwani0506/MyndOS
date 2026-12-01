"""Self-check for the confirmation queue. No model, no audio, no real tools.

A CONFIRM-tier call is parked, then a spoken yes runs it once, a spoken no
drops it, and anything else leaves it waiting. "do not" must read as a no --
it contains "do", which once made a refusal run the action.

Run: python test_agent_queue.py
"""

import agent
import tools


def _setup():
    ran = []

    class Fake:
        name = "fake"
        risk = tools.Risk.CONFIRM
        fn = staticmethod(lambda **a: ran.append(a) or "ok")

    tools.REGISTRY["fake"] = Fake()
    a = agent.Agent.__new__(agent.Agent)
    a.pending = []
    return a, ran


def test_a_spoken_no_drops_the_action_even_with_do_in_it():
    a, ran = _setup()
    a.pending = [("fake", {"x": 1})]
    a.resolve_pending("do not do it")
    assert ran == [] and a.pending == []


def test_a_spoken_yes_runs_it_once():
    a, ran = _setup()
    a.pending = [("fake", {"x": 2})]
    a.resolve_pending("yes")
    assert ran == [{"x": 2}] and a.pending == []


def test_anything_else_leaves_the_queue_alone():
    a, ran = _setup()
    a.pending = [("fake", {"x": 3})]
    assert a.resolve_pending("what is the time") is None
    assert ran == [] and a.pending == [("fake", {"x": 3})]


if __name__ == "__main__":
    for name, fn in sorted(globals().items()):
        if name.startswith("test_"):
            fn()
    print("ok")
