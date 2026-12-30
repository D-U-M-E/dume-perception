"""Finds people and objects with the Kinect, and sends where they are and how far.

/people:  {"time": 1798585167.138, "count": 1, "ids": [3], "confidence": [0.91],
           "where": ["20 degrees left"], "degrees": [20], "meters": [2.1]}
/objects: {"time": 1798585167.138, "objects": [
           {"name": "chair", "confidence": 0.82, "degrees": -12, "meters": 1.8}]}
"time" is when the picture was taken, in seconds. The camera picture has the same time.
"confidence" is how sure YOLO is, from 0 to 1.
"ids" are numbers, not names. Someone keeps their number while they're in view, and usually
gets it back within a minute if they leave, going by the colours of their clothes.
/camera/image_raw: the plain camera picture, 640x480, 10 a second
/camera/image_raw/compressed: the same picture as a JPEG, for other computers
"degrees" is the angle from straight ahead: plus is left, minus is right (the ROS way).
Left and right are from the robot's point of view.
The closest person comes first. "meters" is null when the distance isn't known.
If the Kinect isn't plugged in, it uses another webcam if there is one (never the back
camera), and every distance is null."""
import array
import ctypes
import glob
import json
import math
import os
import sys
import threading
import time
os.environ.setdefault("OPENCV_VIDEOIO_V4L_SELECT_TIMEOUT", "3")     # seconds, for webcams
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
BACK_CAMERA = "C270"    # part of the name of the camera on the back of the chair
OPEN_LIMIT = 20     # seconds the Kinect gets to start before we call it stuck
MEASURED = (18, 593) # the Kinect never measures outside these columns of the picture
READ_LIMIT = 5      # seconds it gets to send a picture
ZOOM = 525 / 640    # the Kinect's lens (focal length / picture width), used to work out angles
SEEN_TIMES = 5      # how many times someone must be seen before they count
SAME_CLOTHES = 0.25 # how alike clothes must be to give someone their old number back
DIFFERENT = 0.5     # clothes this different mean it's someone else
COME_BACK = 60      # seconds to remember someone's number after they leave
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


def find_webcams():
    """Every webcam's address. These names stay the same whichever port they're in."""
    return sorted(glob.glob("/dev/v4l/by-id/*-video-index0"))


def who_has(address):
    """The names of other programs that have this camera open."""
    camera, names = os.path.realpath(address), set()
    for link in glob.glob("/proc/[0-9]*/fd/*"):
        try:
            if os.readlink(link) == camera and link.split("/")[2] != str(os.getpid()):
                names.add(open(f"/proc/{link.split('/')[2]}/comm").read().strip())
        except OSError:
            pass
    return ", ".join(sorted(names)) or "nobody else"


class Webcam:
    """Always has the newest picture ready. No distances, because it can't measure them."""
    # tried in this order: the later ones need less from the USB port
    SETTINGS = [("MJPG", 640, 480), ("YUYV", 640, 480), ("MJPG", 320, 240), ("YUYV", 320, 240)]

    def __init__(self, address):
        tried = []
        for code, wide, high in self.SETTINGS:
            self.cam = cv2.VideoCapture(address, cv2.CAP_V4L2)
            if not self.cam.isOpened():
                tried.append(f"{code} {wide}x{high}: can't open it")
                continue
            self.cam.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*code))
            self.cam.set(cv2.CAP_PROP_FRAME_WIDTH, wide)
            self.cam.set(cv2.CAP_PROP_FRAME_HEIGHT, high)
            start = time.monotonic()
            if self.cam.read()[0]:
                self.setting = f"{code} {wide}x{high}"
                break
            tried.append(f"{code} {wide}x{high}: no picture after {time.monotonic() - start:.1f}s")
            self.cam.release()
        else:
            raise OSError("; ".join(tried) + f". Also open in: {who_has(address)}")
        self.picture, self.when, self.running = None, 0.0, True
        self.thread = threading.Thread(target=self.keep_reading, daemon=True)
        self.thread.start()

    def keep_reading(self):
        while self.running:
            ok, picture = self.cam.read()
            if ok:
                self.picture, self.when = picture, time.monotonic()
            else:
                time.sleep(0.1)

    def read(self):
        for _ in range(20):         # wait a moment for the first picture
            if self.picture is not None:
                break
            time.sleep(0.05)
        if self.picture is None or time.monotonic() - self.when > 1:
            return None, None       # an old picture is worse than none
        picture = self.picture
        if picture.shape[:2] != SIZE:
            picture = cv2.resize(picture, SIZE[::-1])
        return picture, None

    def release(self):
        self.running = False
        self.thread.join(timeout=2)
        self.cam.release()


class NoCamera:
    def read(self):
        return None, None

    def release(self):
        pass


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
    tall, broad = box[3] - box[1], box[2] - box[0]
    left, top, right = max(MEASURED[0], int(left)), max(0, int(top)), min(MEASURED[1], right)
    if right - left < 10:
        return None, None
    area = depth[top:min(high, int(bottom) + 1):2, left:min(wide, int(right) + 1):2]
    good = (area > 400) & (area < 8000)             # 0 means it couldn't measure
    values = area[good]
    if values.size < 20 or values.size < 0.08 * area.size:
        return None, None
    # Very close, the Kinect loses most of a person. Then what's left to measure is behind
    # them, so a big box full of holes means "can't tell", not "far away".
    holes = 1 - values.size / area.size
    big = (right - left) * (bottom - top) > 0.12 * high * wide or tall > 0.7 * high
    too_close = person and holes > 0.4 and big
    counts = np.bincount(values // 100, minlength=82)               # 10 cm steps
    groups = np.convolve(counts, np.ones(5, int), "same")           # 50 cm wide groups
    if person:
        enough = np.full(groups.size, max(0.2 * values.size, 0.5 * groups.max()))
        enough[:10] = 0.06 * area.size      # under 1 metre, even a small part of someone counts
        near = int(np.flatnonzero(groups >= np.minimum(enough, groups.max()))[0])
        peak = near + int(np.argmax(groups[near:near + 5]))
    else:
        peak = int(np.argmax(groups))
    group = good & (np.abs(area.astype(np.int32) - (peak * 100 + 50)) <= 250)
    straight = float(np.median(area[group])) / 1000
    if too_close and straight > 1.0:
        return None, None
    # Nobody is 2.3 metres tall or 1.6 wide. If they'd have to be, that's the wall behind them.
    if person and (tall * straight / (ZOOM * wide) > 2.3 or broad * straight / (ZOOM * wide) > 1.6):
        return None, None
    x = (left + 2 * float(np.median(np.nonzero(group)[1]))) / wide
    # the middle of the dots is steadier than the box, but it can't be far from its middle
    middle, reach = (left + right) / 2 / wide, 0.15 * (right - left) / wide
    x = min(middle + reach, max(middle - reach, x))
    # the Kinect measures straight ahead, so correct it for things off to the side
    return straight / math.cos(math.radians(angle(x))), x


def how_far(depth, box):
    return measure(depth, box)[0]


def someone_behind(small, big, depth):
    """True if the small box is another person, standing behind the one in the big box."""
    if depth is None or small[4] < START_SURE:
        return False
    edge = 0.25 * (small[2] - small[0])     # the front person can cover the edges
    middle = (small[0] + edge, small[1], small[2] - edge, small[3])
    behind, front = measure(depth, middle, person=True)[0], measure(depth, big, person=True)[0]
    return behind is not None and front is not None and behind - front > 0.4


def merge_boxes(boxes, depth=None):
    """Drops extra boxes on the same person (like one on just an arm).
    boxes: list of (left, top, right, bottom, how sure)"""
    def area(b):
        return max(0, b[2] - b[0]) * max(0, b[3] - b[1])

    kept = []
    for b in sorted(boxes, key=area, reverse=True):
        for i, k in enumerate(kept):
            inside = area((max(b[0], k[0]), max(b[1], k[1]), min(b[2], k[2]), min(b[3], k[3])))
            if inside > SAME_PERSON * area(b) and not someone_behind(b, k, depth):
                kept[i] = (*k[:4], max(k[4], b[4]))
                break
        else:
            kept.append(b)
    return kept


def clothes(frame, box):
    """The colours on someone's chest, as a list of numbers, to tell people apart."""
    left, top, right, bottom = box[:4]
    wide, tall = right - left, bottom - top
    chest = frame[max(0, int(top + 0.2 * tall)):int(top + 0.55 * tall) + 1:2,
                  max(0, int(left + 0.25 * wide)):int(left + 0.75 * wide) + 1:2]
    if chest.size == 0:
        return None
    hue, colourful, bright = cv2.split(cv2.cvtColor(chest, cv2.COLOR_BGR2HSV))
    colour = (colourful > 60) & (bright > 40)
    # colourful dots are sorted by colour, and the rest by how bright they are
    counts = np.concatenate([np.bincount(hue[colour] // 12, minlength=15),
                             np.bincount(bright[~colour] // 32, minlength=8)]).astype(np.float32)
    counts = np.convolve(np.pad(counts, 1), [0.2, 0.6, 0.2], "valid")     # forgive small changes
    return counts / counts.sum()


def difference(a, b):
    """0 = same colours, 1 = nothing in common."""
    if a is None or b is None:
        return 0.3      # can't tell
    return math.sqrt(max(0.0, 1 - float(np.sum(np.sqrt(a * b)))))


class Tracker:
    """Remembers people or objects for a moment so they don't flicker."""

    def __init__(self, start_sure=START_SURE):
        self.people = []
        self.start_sure = start_sure
        self.gone = []          # people who left, in case they come back
        self.next_id = 1

    def cost(self, p, x, far, look):
        """How badly something new fits someone we know. None means it can't be them."""
        if abs(p["x"] - x) >= 0.2:
            return None
        cost = abs(p["x"] - x) / 0.2
        if far is not None and p["far"] is not None:
            cost += min(1.0, abs(p["far"] - far))
        if look is not None:
            cost += 2 * difference(p["look"], look)
        return cost

    def update(self, found, now):
        """found: list of (x from 0 to 1, how sure, metres or None, clothes or None)"""
        pairs = []
        for i, (x, sure, far, look) in enumerate(found):
            for j, p in enumerate(self.people):
                cost = self.cost(p, x, far, look)
                if cost is not None:
                    pairs.append((cost, i, j))
        match, taken = {}, set()
        for _, i, j in sorted(pairs):           # best fits first
            if i not in match and j not in taken:
                match[i] = j
                taken.add(j)
        free = [p for j, p in enumerate(self.people) if j not in taken]
        for i, (x, sure, far, look) in enumerate(found):
            if i in match:
                p = self.people[match[i]]
                # small wobbles get smoothed a lot, real movement hardly at all
                p["x"] += min(0.8, max(0.15, abs(x - p["x"]) / 0.15)) * (x - p["x"])
                if far is not None:
                    # the middle one of the last 5, so one wild number can't move it
                    p["recent"] = (p["recent"] + [far])[-5:]
                    middle = sorted(p["recent"])[len(p["recent"]) // 2]
                    p["far"] = middle if p["far"] is None else 0.5 * p["far"] + 0.5 * middle
                    p["measured"] = now
                if look is not None and (p["look"] is None or p["id"] is None):
                    # still getting to know them
                    p["look"] = look if p["look"] is None else 0.5 * p["look"] + 0.5 * look
                elif look is not None and difference(p["look"], look) < DIFFERENT:
                    new = max(0.1, 1 / p["times"])      # learn fast at first, then slowly
                    p["look"], p["strange"] = (1 - new) * p["look"] + new * look, 0
                elif look is not None:
                    p["strange"] += 1
                    if p["strange"] >= 8:      # someone else took their place
                        if p["id"]:
                            self.gone.append({"id": p["id"], "look": p["look"], "seen": now})
                        p.update(id=None, look=look, strange=0)
                p.update(seen=now, times=p["times"] + 1, sure=sure)
            elif sure >= self.start_sure:
                # if someone just vanished and it looks like them, they moved fast
                moved = min(free, key=lambda p: abs(p["x"] - x), default=None)
                if moved and difference(moved["look"], look) < DIFFERENT:
                    free.remove(moved)
                    moved.update(x=x, seen=now, times=moved["times"] + 1, sure=sure, far=far,
                                 measured=now, recent=[] if far is None else [far])
                else:
                    self.people.append({"id": None, "x": x, "seen": now, "times": 1, "sure": sure,
                                        "far": far, "measured": now, "look": look, "strange": 0,
                                        "recent": [] if far is None else [far]})
        self.gone += [p for p in self.people if now - p["seen"] >= REMEMBER and p["id"]]
        self.gone = [p for p in self.gone if now - p["seen"] < COME_BACK][-20:]
        self.people = [p for p in self.people if now - p["seen"] < REMEMBER]
        for p in self.people:
            if now - p["measured"] > REMEMBER:       # too old to trust
                p["far"], p["recent"] = None, []
        # someone only counts after a few sightings, so one bad frame is ignored
        people = [p for p in self.people if p["times"] >= SEEN_TIMES]
        for p in people:
            if p["id"] is None:
                p["id"] = self.pick_id(p)
        people.sort(key=lambda p: (p["far"] is None, p["far"] or 0, p["x"]))
        return [{"id": p["id"], "x": p["x"], "sure": round(p["sure"], 2),
                 "far": None if p["far"] is None else round(p["far"], 1)} for p in people]

    def pick_id(self, new):
        """Their old number if they were here before, or else a new one."""
        if new["look"] is not None and self.gone:
            fits = sorted((difference(p["look"], new["look"]), i) for i, p in enumerate(self.gone))
            # it has to look like them, and clearly more than like anyone else who left
            if fits[0][0] < SAME_CLOTHES and (len(fits) == 1 or fits[1][0] - fits[0][0] > 0.05):
                return self.gone.pop(fits[0][1])["id"]
        self.next_id += 1
        return self.next_id - 1


class PeopleNode(Node):
    NAME = "people_node"
    TOPICS = ""                     # goes in front of every topic name
    CAMERA = "Kinect"
    WINDOW = "D.U.M.E. sees"
    EVERY = 0.1                     # seconds between pictures
    FIRST_ID = 1

    def __init__(self):
        super().__init__(self.NAME)
        self.pub = self.create_publisher(String, self.TOPICS + "people", 10)
        self.object_pub = self.create_publisher(String, self.TOPICS + "objects", 10)
        # only the newest picture matters, so it never keeps a line of old ones
        self.picture_pub = self.create_publisher(Image, self.TOPICS + "camera/image_raw", 1)
        self.jpeg_pub = self.create_publisher(CompressedImage,
                                              self.TOPICS + "camera/image_raw/compressed", 1)
        self.model = self.load_model()
        self.cam = None
        self.deadline = None        # when to give up on the Kinect, or None if we're not waiting
        threading.Thread(target=self.watch_for_stuck, daemon=True).start()
        self.misses = 0
        self.open_camera()
        self.tracker = Tracker()
        self.tracker.next_id = self.FIRST_ID
        # YOLO's number for each object, and what we call it (0 is "person")
        self.objects = {kind: OUR_NAMES.get(name, name) for kind, name in self.model.names.items()
                        if kind != 0 and name not in SKIP}
        self.object_trackers = {kind: Tracker(OBJECT_START) for kind in self.objects}
        self.last = None
        self.last_names = []
        self.timer = self.create_timer(self.EVERY, self.look)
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

    def watch_for_stuck(self):
        """A stuck Kinect never answers, so the only way out is to restart this program."""
        while True:
            time.sleep(0.5)
            if self.deadline is not None and time.monotonic() > self.deadline:
                tries = int(os.environ.get("KINECT_TRIES", 0)) + 1
                self.get_logger().error(f"The {self.CAMERA} is stuck. Restarting its program (try {tries})")
                if tries >= 2:
                    self.get_logger().error(f"Still stuck. Unplug the {self.CAMERA} (and its wall power) "
                                            "for 10 seconds, then plug it back in.")
                os.environ["KINECT_TRIES"] = str(tries)
                os.execv(sys.executable, [sys.executable, *sys.argv])

    def open_camera(self):
        self.deadline = time.monotonic() + OPEN_LIMIT
        self.start_camera()
        self.deadline = None

    def start_camera(self):
        if self.cam is not None:
            self.cam.release()
        try:
            self.cam = Kinect()
            self.get_logger().info("Using the Kinect")
            os.environ["KINECT_TRIES"] = "0"
        except (OSError, AttributeError) as problem:
            self.cam = NoCamera()
            # never use the back camera here, or behind the chair would look like in front
            for address in find_webcams():
                if BACK_CAMERA in address:
                    continue
                try:
                    self.cam = Webcam(address)
                    self.get_logger().warning(f"No Kinect ({problem}). Using a webcam, so no distances.")
                    return
                except OSError:
                    pass
            self.get_logger().error(f"No Kinect ({problem}), so it can't see in front. Trying again...")

    def angle(self, x):
        """Which way something is from the robot's point of view, in degrees."""
        return angle(x)

    def in_words(self, degrees):
        return in_words(degrees)

    def changed(self, ids, degrees, meters):
        if self.last is None or self.last[2] != ids:
            return True
        if any(abs(a - b) >= 5 for a, b in zip(self.last[0], degrees)):
            return True
        return any((a is None) != (b is None) or (a is not None and abs(a - b) >= 0.3)
                   for a, b in zip(self.last[1], meters))

    def look(self):
        self.deadline = time.monotonic() + READ_LIMIT
        frame, depth = self.cam.read()
        self.deadline = None
        if frame is None:
            self.misses += 1
            if self.misses % 20 == 10:       # after about 1 second, then every 2 seconds
                self.get_logger().warning("No picture from the camera. Trying to reconnect...")
                self.open_camera()
            return
        self.misses = 0
        stamp = self.get_clock().now().to_msg()
        taken = round(stamp.sec + stamp.nanosec / 1e9, 3)
        self.send_picture(frame, stamp)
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
            for b in merge_boxes(boxes.get(kind, []), depth if kind == 0 else None):
                far, x = measure(depth, b, person=kind == 0)
                if x is None or kind != 0:
                    x = (b[0] + b[2]) / 2 / width
                look = clothes(frame, b) if kind == 0 else None
                things.append((x, b[4], far, look))
            return things

        now = time.monotonic()
        people = self.tracker.update(found(0), now)
        self.send_objects(found, now, taken)
        ids = [p["id"] for p in people]
        degrees = [round(self.angle(p["x"])) for p in people]
        meters = [p["far"] for p in people]
        text = json.dumps({"time": taken, "count": len(people), "ids": ids,
                           "confidence": [p["sure"] for p in people], "where": [self.in_words(d) for d in degrees],
                           "degrees": degrees, "meters": meters})
        self.pub.publish(String(data=text))
        if self.changed(ids, degrees, meters):    # only print when something changes
            self.get_logger().info(text)
            self.last = (degrees, meters, ids)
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

    def send_picture(self, frame, stamp):
        """Shares the camera, because only one program can open the Kinect."""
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

    def send_objects(self, found, now, taken):
        objects = []
        for kind, name in self.objects.items():
            for o in self.object_trackers[kind].update(found(kind), now):
                objects.append({"name": name, "confidence": o["sure"],
                                "degrees": round(self.angle(o["x"])), "meters": o["far"]})
        self.object_pub.publish(String(data=json.dumps({"time": taken, "objects": objects})))
        names = sorted(o["name"] for o in objects)
        if names != self.last_names:         # only print when something appears or leaves
            self.get_logger().info("Objects: " + (", ".join(
                f"{o['name']} ({self.in_words(o['degrees'])}, {o['meters'] or '?'} m)"
                for o in objects) or "none"))
            self.last_names = names

    def show(self, picture, depth, people, degrees):
        """YOLO's picture on the left, the colour map on the right."""
        views = [picture] if depth is None else [picture, colour_map(depth)]
        high, wide = picture.shape[:2]
        for view in views:
            cv2.line(view, (wide // 2, 0), (wide // 2, high), (255, 255, 255), 1)
            for row, (p, d) in enumerate(zip(people, degrees)):
                label = f"#{p['id']} {self.in_words(d)}, {p['far'] or '?'} m"
                cv2.circle(view, (int(p["x"] * wide), high // 2), 6, (255, 255, 255), -1)
                for colour, thick in ((0, 0, 0), 4), ((255, 255, 255), 2):
                    cv2.putText(view, label, (10, high - 15 - 28 * row),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.75, colour, thick, cv2.LINE_AA)
        cv2.imshow(self.WINDOW, cv2.hconcat(views))
        cv2.waitKey(1)


def main(kind=PeopleNode):
    rclpy.init()
    node = kind()
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        node.cam.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
