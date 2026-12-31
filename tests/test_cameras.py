import json
import math

import numpy as np
import pytest


def run(n, clock, rows, times):
    n.model.rows = rows
    for _ in range(times):
        clock.now += 0.1
        n.look()
    return json.loads(n.sent["people"][-1]), json.loads(n.sent["objects"][-1])


PERSON = (280, 60, 360, 460, 0.9, 0)
CUP = (300, 200, 340, 250, 0.9, 41)


def test_a_remembered_thing_says_how_old_it_is(make, clock):
    n = make()
    people, objects = run(n, clock, [PERSON, CUP], 8)
    assert people["ages"] == [0.0] and objects["objects"][0]["age"] == 0
    people, objects = run(n, clock, [], 5)
    assert people["count"] == 1 and people["ages"][0] == pytest.approx(0.5, abs=0.02)
    assert objects["objects"][0]["age"] == pytest.approx(0.5, abs=0.02)
    people, objects = run(n, clock, [], 5)
    assert people["count"] == 0 and objects["objects"] == []


def test_old_programs_still_find_their_fields(make, clock):
    people, objects = run(make(), clock, [PERSON, CUP], 8)
    assert {"time", "count", "ids", "confidence", "where", "degrees", "meters"} <= set(people)
    assert {"name", "confidence", "degrees", "meters", "about", "age"} <= set(objects["objects"][0])
    assert isinstance(people["degrees"][0], int) and people["meters"] == [2.0]


@pytest.mark.parametrize("left", [20, 300, 560])
def test_range_is_along_the_floor_not_straight_ahead(make, clock, left):
    _, objects = run(make(), clock, [(left, 200, left + 60, 260, 0.9, 41)], 8)
    o = objects["objects"][0]
    assert o["range"] * math.cos(math.radians(o["bearing"])) == pytest.approx(2.0, abs=0.03)
    assert (o["bearing"] > 0) == (left < 290)       # plus is left


def test_no_depth_is_null_never_a_guess(make, clock):
    n = make()
    n.cam.depth = None
    people, objects = run(n, clock, [PERSON, (100, 100, 400, 450, 0.9, 56)], 8)
    assert people["meters"] == [None] and people["ranges"] == [None] and people["depth"] is False
    assert objects["objects"][0]["range"] is None


def test_time_is_when_the_picture_was_taken(make, clock):
    n = make()
    n.cam.late = 0.4
    people, _ = run(n, clock, [PERSON], 8)
    assert people["time"] == pytest.approx(clock.now - 0.4, abs=0.002)


def test_back_camera_signs(make, clock):
    n = make(back=True)
    n.cam.depth = None
    left, _ = run(n, clock, [(0, 60, 80, 460, 0.9, 0)], 6)
    assert -170 < left["degrees"][0] < -90 and left["meters"] == [None]     # its left is the robot's right
    middle, _ = run(make(back=True), clock, [PERSON], 6)
    assert abs(middle["degrees"][0]) >= 178
    assert n.FRAME != "camera"


def test_something_coming_closer_is_believed_quickly(clock):
    from people_node import Tracker
    t = Tracker()
    for i in range(8):
        t.update([(0.5, 0.9, 3.0, None)], i * 0.1)
    t.update([(0.5, 0.9, 1.2, None)], 0.8)
    assert t.update([(0.5, 0.9, 1.2, None)], 0.9)[0]["far"] <= 1.2


def test_webcam_never_uses_a_picture_twice(clock, monkeypatch):
    import people_node
    monkeypatch.setattr("time.sleep", lambda s: None)
    w = people_node.Webcam.__new__(people_node.Webcam)
    w.picture, w.when, w.used, w.late = np.zeros((480, 640, 3), np.uint8), clock.now - 0.3, 0.0, 0.0
    assert w.read()[0] is not None and w.late == pytest.approx(0.3)
    assert w.read()[0] is None


def test_extras_age_starts_when_the_picture_was_taken_and_old_depth_expires(clock):
    from people_node import Extras
    e = Extras.__new__(Extras)
    e.memory = []
    s = dict(name="door", box=[100, 100, 200, 300], sure=0.8, far=2.1, about=False)
    for t in (1000.0, 1000.3):
        e.remember([dict(s)], (0, 0, 640, 480), t)
    clock.now = 1001.3                          # the model took a second
    assert e.results()[0]["age"] == pytest.approx(1.0)
    for k in range(5):
        e.remember([dict(s, far=None)], (0, 0, 640, 480), 1000.6 + k * 0.3)
    clock.now = 1001.9
    assert e.results()[0]["far"] is None
