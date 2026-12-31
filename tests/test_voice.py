import json
import time
import types

import pytest
import voice_node as V


@pytest.mark.parametrize("text, order", [
    ("Hey Dummy, find the bottle.", "find the bottle."), ("find the bottle, dummy", "find the bottle"),
    ("Hey Dummy, stop following me", "stop following me"), ("stop, dummy", "stop"), ("never mind dummy", "never mind"),
    ("Hey Dummy, find a dog. Hey Dummy, go to the bottle", "go to the bottle")])
def test_called(text, order):
    assert V.find_name(text) == (True, order)


@pytest.mark.parametrize("text", ["find the bottle", "stop", "he is such a dummy", "you dummy"])
def test_not_called(text):
    assert V.find_name(text)[0] is False


@pytest.mark.parametrize("text", ["I didn't say go to the kitchen", "you shouldn't follow me", "nevermind follow me",
                                  "don't go to the kitchen", "I can't go to the kitchen", "stop following me", "find the bottle"])
def test_not_a_driving_order(text):
    assert V.understand(text) == ("unknown", None)


def test_orders_still_work():
    assert V.understand("go to the bottle") == ("go", "bottle")
    assert V.understand("can you follow me") == ("follow", None)


def sent(text, late=0.0):
    out = []
    quiet = types.SimpleNamespace(info=lambda t: None, warning=lambda t: None)
    n = V.VoiceNode.__new__(V.VoiceNode)
    n.awake_until, n.unfinished, n.unfinished_sure = -100.0, "", 1.0
    n.pub = types.SimpleNamespace(publish=lambda m: out.append(json.loads(m.data)))
    n.get_logger = lambda: quiet
    n.get_clock = lambda: types.SimpleNamespace(now=lambda: types.SimpleNamespace(nanoseconds=time.time_ns()))
    end = time.monotonic() - late
    n.decide(text, 0.9, end - 1, end)
    return out


def test_dont_go_is_sent_with_its_words():
    assert sent("Hey Dummy, don't go")[0]["text"] == "don't go"


def test_a_late_stop_still_counts_but_a_late_order_does_not():
    assert sent("Hey Dummy, stop", 12) and not sent("Hey Dummy, go to the kitchen", 12)


@pytest.mark.parametrize("text", ["Stop! Hey dummy!", "stop, okay dummy", "don't go, dummy", "okay stop, dummy", "no, stop, dummy",
                                  "Hey dummy, don't go there", "Hey dummy, okay stop", "Hey dummy, please pause now"])
def test_every_way_to_call_it_off_arrives(text):
    assert V.CANCEL.search(sent(text, 12)[0]["text"].lower())


def test_private_talk_is_never_shown(capsys):
    logged = []
    n = V.VoiceNode.__new__(V.VoiceNode)
    n.awake_until, n.unfinished = -100.0, ""
    n.get_logger = lambda: types.SimpleNamespace(info=logged.append, warning=logged.append)
    n.decide("my bank code is 1234", 0.9, time.monotonic(), time.monotonic())
    assert "1234" not in str(logged) + capsys.readouterr().out
