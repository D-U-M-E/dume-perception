"""Finds people and objects with the Kinect, and sends where they are and how far.

/people:  {"count": 1, "where": ["20 degrees left"], "degrees": [20], "meters": [2.1]}
/objects: {"objects": [{"name": "chair", "degrees": -12, "meters": 1.8}]}
/camera/image_raw: the plain camera picture, 640x480, 10 a second
/camera/image_raw/compressed: the same picture as a JPEG, for other computers
"degrees" is the angle from straight ahead: plus is left, minus is right (the ROS way).
Left and right are from the robot's point of view.
The closest person comes first. "meters" is null when the distance isn't known.
If the Kinect isn't plugged in, it uses the webcam and every distance is null."""
import array
import ctypes
import json
import math
import os
import time
import cv2
import numpy as np
import rclpy
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from sensor_msgs.msg import CompressedImage, Image
from std_msgs.msg import String
from ultralytics import YOLO

MODEL = "yolo26s.pt"
FAST_MODEL = "yolo26s_openvino_model"     # the same model, turned into a faster format
SIZE = (480, 640)
START_SURE = 0.65   # how sure YOLO must be to add a new person (higher = fewer jackets)
KEEP_SURE = 0.4     # how sure it must be to keep someone it already knows
OBJECT_START = 0.5  # the same two numbers, for objects
OBJECT_KEEP = 0.3
CLOSE = 1.25        # metres. Closer than this, it reports every object it knows
BIG = {"chair", "couch", "plant", "bed", "table", "toilet", "tv", "fridge", "oven",
       "bench", "bicycle"}      # farther than that, only these
OUR_NAMES = {"potted plant": "plant", "dining table": "table", "refrigerator": "fridge",
             "cell phone": "phone"}
# things that won't be in a house, so seeing one is a mistake
SKIP = {"car", "motorcycle", "airplane", "bus", "train", "truck", "boat", "traffic light",
        "fire hydrant", "stop sign", "parking meter", "bird", "horse", "sheep", "cow",
        "elephant", "bear", "zebra", "giraffe", "kite", "surfboard", "snowboard", "skis"}
REMEMBER = 0.8      # seconds to remember someone after losing sight of them
ZOOM = 525 / 640    # the Kinect's lens (focal length / picture width), used to work out angles
SEEN_TIMES = 5      # how many times someone must be seen before they count
SAME_PERSON = 0.6   # if this much of a box is inside a bigger one, it's the same person


class Kinect:
    """Reads the Xbox 360 Kinect: the picture, and the distance to every dot in it."""
    RGB, DEPTH_IN_MM = 0, 4     # 4 = millimetres, lined up with the picture

    def __init__(self):
        self.lib = ctypes.CDLL("libfreenect_sync.so.0.5")
        if self.read()[0] is None:
            raise OSError("no picture from the Kinect")

    def get(self, function, kind, shape, number):
        data, when = ctypes.c_void_p(), ctypes.c_uint32()
        if function(ctypes.byref(data), ctypes.byref(when), 0, kind) or not data.value:
            return None
        size = int(np.prod(shape)) * np.dtype(number).itemsize
        return np.frombuffer(ctypes.string_at(data, size), number).reshape(shape)

    def read(self):
        picture = self.get(self.lib.freenect_sync_get_video, self.RGB, (480, 640, 3), np.uint8)
        depth = self.get(self.lib.freenect_sync_get_depth, self.DEPTH_IN_MM, (480, 640), np.uint16)
        if picture is None or depth is None:
            return None, None
        return cv2.cvtColor(picture, cv2.COLOR_RGB2BGR), depth

    def release(self):
        self.lib.freenect_sync_stop()


class Webcam:
    def __init__(self):
        self.cam = cv2.VideoCapture(0)

    def read(self):
        ok, picture = self.cam.read()
        return (picture if ok else None), None

    def release(self):
        self.cam.release()


def angle(x):
    """Degrees from straight ahead. x goes from 0 (left edge) to 1 (right edge)."""
    return math.degrees(math.atan((0.5 - x) / ZOOM))


def in_words(degrees):
    if abs(degrees) < 3:
        return "center"
    return f"{abs(degrees)} degrees {'left' if degrees > 0 else 'right'}"


def colour_map(depth):
    """Close is red, far is blue, black means it couldn't measure."""
    near, far = 500, 5000
    scaled = 255 - (np.clip(depth, near, far).astype(np.float32) - near) * 255 / (far - near)
    picture = cv2.applyColorMap(scaled.astype(np.uint8), cv2.COLORMAP_JET)
    picture[depth == 0] = 0
    return picture


def measure(depth, box, person=False):
    """Returns (metres, x of the middle), or (None, None) if the Kinect can't tell.

    A box also has wall and floor in it. So this groups the dots by distance and uses one
    group: the closest real group for a person, and the biggest one for an object."""
    if depth is None:
        return None, None
    high, wide = depth.shape
    left, top, right, bottom = box[:4]
    if person:
        bottom = top + 0.75 * (bottom - top)        # skip the feet and the floor
    else:                                           # skip the edges
        left, right = left + 0.15 * (right - left), right - 0.15 * (right - left)
        top, bottom = top + 0.15 * (bottom - top), bottom - 0.15 * (bottom - top)
    left, top = max(0, int(left)), max(0, int(top))
    area = depth[top:min(high, int(bottom) + 1):2, left:min(wide, int(right) + 1):2]
    good = (area > 400) & (area < 8000)             # 0 means it couldn't measure
    values = area[good]
    if values.size < 20 or values.size < 0.08 * area.size:
        return None, None
    counts = np.bincount(values // 100, minlength=82)               # 10 cm steps
    groups = np.convolve(counts, np.ones(5, int), "same")           # 50 cm wide groups
    if person:
        big_enough = np.flatnonzero(groups >= max(0.2 * values.size, 0.5 * groups.max()))
        near = big_enough[0]
        peak = near + int(np.argmax(groups[near:near + 5]))
    else:
        peak = int(np.argmax(groups))
    group = good & (np.abs(area.astype(np.int32) - (peak * 100 + 50)) <= 250)
    straight = float(np.median(area[group])) / 1000
    x = (left + 2 * float(np.median(np.nonzero(group)[1]))) / wide
    # the Kinect measures straight ahead, so correct it for things off to the side
    return straight / math.cos(math.radians(angle(x))), x


def how_far(depth, box):
    return measure(depth, box)[0]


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

    def __init__(self, start_sure=START_SURE):
        self.people = []
        self.start_sure = start_sure

    def update(self, found, now):
        """found: list of (x from 0 to 1, how sure, metres or None)"""
        free = list(self.people)
        new = []
        for x, sure, far in sorted(found, key=lambda f: -f[1]):
            near = min(free, key=lambda p: abs(p["x"] - x), default=None)
            if near and abs(near["x"] - x) < 0.2:
                free.remove(near)
                # small wobbles get smoothed a lot, real movement hardly at all
                follow = min(0.8, max(0.15, abs(x - near["x"]) / 0.15))
                near["x"] += follow * (x - near["x"])
                near["seen"] = now
                near["times"] += 1
                if far is not None:
                    # the middle one of the last 5, so one wild number can't move it
                    near["recent"] = (near["recent"] + [far])[-5:]
                    middle = sorted(near["recent"])[len(near["recent"]) // 2]
                    old = near["far"]
                    near["far"] = middle if old is None else 0.5 * old + 0.5 * middle
                    near["measured"] = now
            elif sure >= self.start_sure:
                new.append((x, far))
        for x, far in new:
            # if someone just vanished, this is probably them after moving fast
            moved = min(free, key=lambda p: abs(p["x"] - x), default=None)
            if moved:
                free.remove(moved)
                moved.update(x=x, seen=now, times=moved["times"] + 1,
                             far=far, measured=now, recent=[] if far is None else [far])
            else:
                self.people.append({"x": x, "seen": now, "times": 1,
                                    "far": far, "measured": now,
                                    "recent": [] if far is None else [far]})
        self.people = [p for p in self.people if now - p["seen"] < REMEMBER]
        # someone only counts after a few sightings, so one bad frame is ignored
        for p in self.people:
            if now - p["measured"] > REMEMBER:       # too old to trust
                p["far"], p["recent"] = None, []
        people = [p for p in self.people if p["times"] >= SEEN_TIMES]
        people.sort(key=lambda p: (p["far"] is None, p["far"] or 0, p["x"]))
        return [(p["x"], None if p["far"] is None else round(p["far"], 1)) for p in people]


class PeopleNode(Node):
    def __init__(self):
        super().__init__("people_node")
        self.pub = self.create_publisher(String, "people", 10)
        self.object_pub = self.create_publisher(String, "objects", 10)
        # only the newest picture matters, so it never keeps a line of old ones
        self.picture_pub = self.create_publisher(Image, "camera/image_raw", 1)
        self.jpeg_pub = self.create_publisher(CompressedImage, "camera/image_raw/compressed", 1)
        self.model = self.load_model()
        self.cam = None
        self.misses = 0
        self.open_camera()
        self.tracker = PeopleTracker()
        # YOLO's number for each object, and what we call it (0 is "person")
        self.objects = {kind: OUR_NAMES.get(name, name) for kind, name in self.model.names.items()
                        if kind != 0 and name not in SKIP}
        self.object_trackers = {kind: PeopleTracker(OBJECT_START) for kind in self.objects}
        self.last = None
        self.last_names = []
        self.timer = self.create_timer(0.1, self.look)   # 10 times a second
        self.get_logger().info("Looking for people. Press Ctrl + C to stop.")

    def load_model(self):
        """Uses the fast version if it can, and the normal one if anything goes wrong."""
        try:
            import openvino  # noqa: F401  (only checks that it's installed)
            if not os.path.isdir(FAST_MODEL):
                self.get_logger().info("Making the fast model. This only happens once...")
                YOLO(MODEL).export(format="openvino", imgsz=SIZE, verbose=False)
            model = YOLO(FAST_MODEL, task="detect")
            model(np.zeros((*SIZE, 3), np.uint8), imgsz=SIZE, verbose=False)     # warm up
            self.get_logger().info("Using the fast model")
            return model
        except Exception as problem:
            self.get_logger().warning(f"Using the normal model, it's slower ({problem})")
            return YOLO(MODEL)

    def open_camera(self):
        if self.cam is not None:
            self.cam.release()
        try:
            self.cam = Kinect()
            self.get_logger().info("Using the Kinect")
        except (OSError, AttributeError) as problem:
            self.get_logger().warning(f"No Kinect ({problem}). Using the webcam, so no distances.")
            self.cam = Webcam()

    def changed(self, degrees, meters):
        if self.last is None or len(self.last[0]) != len(degrees):
            return True
        if any(abs(a - b) >= 5 for a, b in zip(self.last[0], degrees)):
            return True
        return any((a is None) != (b is None) or (a is not None and abs(a - b) >= 0.3)
                   for a, b in zip(self.last[1], meters))

    def look(self):
        frame, depth = self.cam.read()
        if frame is None:
            self.misses += 1
            if self.misses % 20 == 10:       # after about 1 second, then every 2 seconds
                self.get_logger().warning("No picture from the camera. Trying to reconnect...")
                self.open_camera()
            return
        self.misses = 0
        self.send_picture(frame)
        # class 0 is "person"
        result = self.model(frame, classes=[0, *self.objects], conf=OBJECT_KEEP,
                            imgsz=SIZE, verbose=False)[0]
        width = frame.shape[1]
        boxes, visible = {}, []
        for box, sure, kind in zip(result.boxes.xyxy.tolist(), result.boxes.conf.tolist(),
                                   result.boxes.cls.int().tolist()):
            wanted = sure >= KEEP_SURE if kind == 0 else self.matters(kind, box, depth, frame)
            visible.append(wanted and sure >= OBJECT_START)     # the window hides weak guesses
            if wanted:
                boxes.setdefault(kind, []).append((*box, sure))

        def found(kind):
            things = []
            for b in merge_boxes(boxes.get(kind, [])):
                far, x = measure(depth, b, person=kind == 0)
                if x is None or kind != 0:
                    x = (b[0] + b[2]) / 2 / width
                things.append((x, b[4], far))
            return things

        now = time.monotonic()
        people = self.tracker.update(found(0), now)
        self.send_objects(found, now)
        degrees = [round(angle(x)) for x, _ in people]
        meters = [far for _, far in people]
        text = json.dumps({"count": len(people), "where": [in_words(d) for d in degrees],
                           "degrees": degrees, "meters": meters})
        self.pub.publish(String(data=text))
        if self.changed(degrees, meters):    # only print when something changes
            self.get_logger().info(text)
            self.last = (degrees, meters)
        picture = result[np.array(visible, dtype=bool)].plot() if any(visible) else frame.copy()
        self.show(picture, depth, people, degrees)

    def matters(self, kind, box, depth, frame):
        """Big things always matter. Small things only matter when they're close."""
        if self.objects[kind] in BIG:
            return True
        far = how_far(depth, box)
        if far is None:     # can't measure: if it fills a lot of the picture, it's close
            size = (box[2] - box[0]) * (box[3] - box[1])
            return size > 0.05 * frame.shape[0] * frame.shape[1]
        already_there = bool(self.object_trackers[kind].people)
        return far <= CLOSE + (0.15 if already_there else 0)     # so it doesn't flicker at the line

    def send_picture(self, frame):
        """Shares the camera, because only one program can open the Kinect."""
        stamp = self.get_clock().now().to_msg()
        if self.picture_pub.get_subscription_count():       # no work if nobody's watching
            message = Image()
            message.header.stamp, message.header.frame_id = stamp, "camera"
            message.height, message.width = frame.shape[:2]
            message.encoding, message.is_bigendian = "bgr8", 0
            message.step = frame.shape[1] * 3
            message.data = array.array("B", frame.tobytes())
            self.picture_pub.publish(message)
        if self.jpeg_pub.get_subscription_count():
            ok, jpeg = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 85])
            if ok:
                message = CompressedImage()
                message.header.stamp, message.header.frame_id = stamp, "camera"
                message.format = "bgr8; jpeg compressed bgr8"
                message.data = array.array("B", jpeg.tobytes())
                self.jpeg_pub.publish(message)

    def send_objects(self, found, now):
        objects = []
        for kind, name in self.objects.items():
            for x, far in self.object_trackers[kind].update(found(kind), now):
                objects.append({"name": name, "degrees": round(angle(x)), "meters": far})
        self.object_pub.publish(String(data=json.dumps({"objects": objects})))
        names = sorted(o["name"] for o in objects)
        if names != self.last_names:         # only print when something appears or leaves
            self.get_logger().info("Objects: " + (", ".join(
                f"{o['name']} ({in_words(o['degrees'])}, {o['meters'] or '?'} m)"
                for o in objects) or "none"))
            self.last_names = names

    def show(self, picture, depth, people, degrees):
        """YOLO's picture on the left, the colour map on the right."""
        views = [picture] if depth is None else [picture, colour_map(depth)]
        high, wide = picture.shape[:2]
        for view in views:
            cv2.line(view, (wide // 2, 0), (wide // 2, high), (255, 255, 255), 1)
            for row, ((x, far), d) in enumerate(zip(people, degrees)):
                label = in_words(d) + (", ? m" if far is None else f", {far} m")
                cv2.circle(view, (int(x * wide), high // 2), 6, (255, 255, 255), -1)
                for colour, thick in ((0, 0, 0), 4), ((255, 255, 255), 2):
                    cv2.putText(view, label, (10, high - 15 - 28 * row),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.75, colour, thick, cv2.LINE_AA)
        cv2.imshow("D.U.M.E. sees", cv2.hconcat(views))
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
