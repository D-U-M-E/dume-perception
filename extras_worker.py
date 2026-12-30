"""Runs the extra objects model by itself, so if it crashes, the cameras keep working.

people_node.py starts this and talks to it. You never need to run it yourself.
It gets pictures in, and sends back what it found, one line per picture."""
import faulthandler
import json
import os
import signal
import sys

faulthandler.enable()                           # if it crashes, say where
signal.signal(signal.SIGINT, signal.SIG_IGN)    # people_node.py decides when this stops
answers = os.fdopen(os.dup(1), "w")
os.dup2(2, 1)                                   # so other prints can't get mixed in

# stay on a few processor cores, so the cameras and the voice keep the rest
cores = sorted(os.sched_getaffinity(0))
if len(cores) >= 8:
    os.sched_setaffinity(0, cores[-len(cores) // 3:])
os.nice(5)

import numpy as np  # noqa: E402
from ultralytics import YOLO  # noqa: E402


def main(folder, high, wide, sure):
    high, wide, sure = int(high), int(wide), float(sure)
    model = YOLO(folder, task="segment")
    model(np.zeros((high, wide, 3), np.uint8), imgsz=(high, wide), verbose=False)     # warm up
    print("ready", file=answers, flush=True)
    while True:
        data = sys.stdin.buffer.read(high * wide * 3)
        if len(data) < high * wide * 3:
            return          # people_node.py closed
        frame = np.frombuffer(data, np.uint8).reshape(high, wide, 3).copy()
        boxes = model(frame, conf=sure, imgsz=(high, wide), verbose=False)[0].boxes
        found = [[model.names[int(k)], box, s] for k, box, s in
                 zip(boxes.cls.tolist(), boxes.xyxy.tolist(), boxes.conf.tolist())]
        print(json.dumps(found), file=answers, flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
