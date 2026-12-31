"""Runs the real nodes with pretend ROS, camera, model and microphone. No hardware, no downloads."""
import os
import sys
import types

import numpy as np
import pytest

here = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [os.path.join(here, "stubs"), os.path.dirname(here)]


def fake(name, **things):
    m = types.ModuleType(name)
    m.__dict__.update(things)
    sys.modules[name] = m


fake("ultralytics", YOLO=object)
fake("sounddevice", InputStream=object)
fake("faster_whisper", WhisperModel=object)
fake("faster_whisper.vad", get_vad_model=lambda: None)


class Table(np.ndarray):
    def int(self):
        return self.astype(int).view(Table)


class Result:
    def __init__(self, rows):
        a = np.array(rows, float).reshape(-1, 6).view(Table)
        self.boxes = types.SimpleNamespace(xyxy=a[:, :4], conf=a[:, 4], cls=a[:, 5])

    def __getitem__(self, _):
        return self

    def plot(self):
        return np.zeros((480, 640, 3), np.uint8)


class Model:
    names = {0: "person", 39: "bottle", 41: "cup", 56: "chair"}

    def __init__(self):
        self.rows = []

    def __call__(self, *a, **k):
        return [Result(self.rows)]


class Camera:
    def __init__(self, *a):
        self.depth, self.late, self.setting = np.full((480, 640), 2000, np.uint16), 0.0, "pretend"

    def read(self):
        return np.zeros((480, 640, 3), np.uint8), self.depth

    def release(self):
        pass


@pytest.fixture
def clock(monkeypatch):
    c = types.SimpleNamespace(now=1000.0)
    monkeypatch.setattr("time.monotonic", lambda: c.now)
    return c


@pytest.fixture
def make(monkeypatch, clock):
    import back_node
    import people_node

    def build(back=False):
        kind = back_node.BackNode if back else people_node.PeopleNode
        monkeypatch.setattr(kind, "load_model", lambda self: Model())
        monkeypatch.setattr(people_node.PeopleNode, "USE_EXTRAS", False)
        monkeypatch.setattr(people_node.PeopleNode, "show", lambda *a: None)
        monkeypatch.setattr(people_node.PeopleNode, "watch_for_stuck", lambda self: None)
        monkeypatch.setattr(people_node, "Kinect", Camera)
        monkeypatch.setattr(kind, "start_camera", lambda self: setattr(self, "cam", Camera()))
        n = kind()
        n.sent = {"people": [], "objects": []}
        n.pub.publish = lambda m: n.sent["people"].append(m.data)
        n.object_pub.publish = lambda m: n.sent["objects"].append(m.data)
        n.get_clock = lambda: types.SimpleNamespace(now=lambda: types.SimpleNamespace(
            to_msg=lambda: types.SimpleNamespace(sec=int(clock.now), nanosec=int(clock.now % 1 * 1e9))))
        return n
    return build
