import json
import time
import cv2
import rclpy
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from std_msgs.msg import String
from ultralytics import YOLO

START_SURE = 0.5    # how sure YOLO must be to add a new person
KEEP_SURE = 0.25    # how sure it must be to keep someone it already knows
REMEMBER = 0.8      # seconds to remember someone after losing sight of them
MARGIN = 0.05       # how far past a line you must go before your side changes
SEEN_TIMES = 5      # how many times someone must be seen before they count
SAME_PERSON = 0.6   # if this much of a box is inside a bigger one, it's the same person


def merge_boxes(boxes):
    """Drops extra boxes on the same person (like one on just an arm).
    boxes: list of (left, top, right, bottom, how sure)"""
    def area(b):
        return max(0, b[2] - b[0]) * max(0, b[3] - b[1])

    kept = []
    for b in sorted(boxes, key=area, reverse=True):
        for i, k in enumerate(kept):
            inside = area((max(b[0], k[0]), max(b[1], k[1]), min(b[2], k[2]), min(b[3], k[3])))
            if inside > SAME_PERSON * area(b):
                kept[i] = (*k[:4], max(k[4], b[4]))
                break
        else:
            kept.append(b)
    return kept


class PeopleTracker:
    """Remembers people for a moment so they don't flicker."""

    def __init__(self):
        self.people = []

    def side(self, x, old=None):
        if old == "left" and x < 1 / 3 + MARGIN:
            return "left"
        if old == "right" and x > 2 / 3 - MARGIN:
            return "right"
        if old == "center" and 1 / 3 - MARGIN < x < 2 / 3 + MARGIN:
            return "center"
        return "left" if x < 1 / 3 else "right" if x > 2 / 3 else "center"

    def update(self, found, now):
        """found: list of (x from 0 to 1, how sure)"""
        free = list(self.people)
        new = []
        for x, sure in sorted(found, key=lambda f: -f[1]):
            near = min(free, key=lambda p: abs(p["x"] - x), default=None)
            if near and abs(near["x"] - x) < 0.2:
                free.remove(near)
                near["x"] = 0.6 * near["x"] + 0.4 * x
                near["side"] = self.side(near["x"], near["side"])
                near["seen"] = now
                near["times"] += 1
            elif sure >= START_SURE:
                new.append(x)
        for x in new:
            # if someone just vanished, this is probably them after moving fast
            moved = min(free, key=lambda p: abs(p["x"] - x), default=None)
            if moved:
                free.remove(moved)
                moved.update(x=x, side=self.side(x), seen=now, times=moved["times"] + 1)
            else:
                self.people.append({"x": x, "side": self.side(x), "seen": now, "times": 1})
        self.people = [p for p in self.people if now - p["seen"] < REMEMBER]
        # someone only counts after a few sightings, so one bad frame is ignored
        return sorted(p["side"] for p in self.people if p["times"] >= SEEN_TIMES)


class PeopleNode(Node):
    def __init__(self):
        super().__init__("people_node")
        self.pub = self.create_publisher(String, "people", 10)
        self.model = YOLO("yolo26n.pt")
        self.cam = cv2.VideoCapture(0)
        self.tracker = PeopleTracker()
        self.last = None
        self.timer = self.create_timer(0.1, self.look)   # 10 times a second
        self.get_logger().info("Looking for people. Press Ctrl + C to stop.")

    def look(self):
        ok, frame = self.cam.read()
        if not ok:
            self.get_logger().warn("No picture from the camera")
            return
        # class 0 is "person"
        result = self.model(frame, classes=[0], conf=KEEP_SURE, verbose=False)[0]
        width = frame.shape[1]
        boxes = [(*box, sure) for box, sure in
                 zip(result.boxes.xyxy.tolist(), result.boxes.conf.tolist())]
        found = [((b[0] + b[2]) / 2 / width, b[4]) for b in merge_boxes(boxes)]
        where = self.tracker.update(found, time.monotonic())
        text = json.dumps({"count": len(where), "where": where})
        self.pub.publish(String(data=text))
        if text != self.last:            # only print when something changes
            self.get_logger().info(text)
            self.last = text
        cv2.imshow("D.U.M.E. sees", result.plot())
        cv2.waitKey(1)


def main():
    rclpy.init()
    node = PeopleNode()
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        node.cam.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
