"""Finds people and objects with the Kinect, and sends where they are and how far.

/people:  {"time": 1798585167.138, "count": 1, "ids": [3], "confidence": [0.91],
           "where": ["20 degrees left"], "degrees": [20], "meters": [2.1]}
/objects: {"time": 1798585167.138, "objects": [
           {"name": "can", "confidence": 0.52, "degrees": -12, "meters": 2.4,
            "about": true, "age": 0.8}]}
"about" means the Kinect couldn't measure the thing itself (cans are shiny), so it measured
what it's standing on. "age" is how many seconds before "time" it was last really seen (for people: "ages").
messages.py explains the rest, like the exact numbers for programs.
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
import fcntl
import glob
import json
import math
import os
import subprocess
import sys
import threading
import time
# only problems get printed. To print everything: DUME_PRINT=all ~/dume-perception/start.sh
PRINT_ALL = os.environ.get("DUME_PRINT") == "all"
if not PRINT_ALL:
    os.environ.setdefault("YOLO_VERBOSE", "False")
os.environ["XDG_SESSION_TYPE"] = "x11"      # what the windows use anyway, without the warning
os.environ.setdefault("OPENCV_VIDEOIO_V4L_SELECT_TIMEOUT", "3")     # seconds, for webcams
import cv2
import numpy as np
import rclpy
from rclpy.executors import ExternalShutdownException
from rclpy.logging import LoggingSeverity
from rclpy.node import Node
from sensor_msgs.msg import CompressedImage, Image
from std_msgs.msg import String
from ultralytics import YOLO

from messages import object_row, objects_message, people_message

MODEL = "yolo26s.pt"
FAST_MODEL = "yolo26s_openvino_model"     # the same model, turned into a faster format
SIZE = (480, 640)
START_SURE = 0.65   # how sure YOLO must be to add a new person (higher = fewer jackets)
KEEP_SURE = 0.4     # how sure it must be to keep someone it already knows
OBJECT_START = 0.5  # the same two numbers, for objects
OBJECT_KEEP = 0.3
FAR = 4.0           # metres. Small things count up to here. Past that, distances get unreliable
BIG = {"chair", "couch", "plant", "bed", "table", "toilet", "tv", "fridge", "oven",
       "bench", "bicycle"}      # farther than that, only these
OUR_NAMES = {"potted plant": "plant", "dining table": "table", "refrigerator": "fridge",
             "cell phone": "phone"}
# things that won't be in a house, so seeing one is a mistake
SKIP = {"car", "motorcycle", "airplane", "bus", "train", "truck", "boat", "traffic light",
        "fire hydrant", "stop sign", "parking meter", "bird", "horse", "sheep", "cow",
        "elephant", "bear", "zebra", "giraffe", "kite", "surfboard", "snowboard", "skis",
        # it kept calling toilet paper a donut or a cake, so leave those out
        "donut", "cake", "tie", "frisbee"}
# A second model that looks for things the first one doesn't know, now and then, on the side.
# Left: how it was told to look for them. Right: what we call them.
EXTRA_MODEL = "extras_openvino_model"
EXTRA_NAMES = {
    "soda can": "can", "beer can": "can", "energy drink can": "can", "tin can": "can",
    "plastic water bottle": "bottle", "glass bottle": "bottle", "cup": "cup", "mug": "cup",
    "toilet paper roll": "toilet paper", "toilet paper": "toilet paper",
    "paper towel roll": "paper towel", "sneakers": "shoe", "boots": "shoe",
    "cardboard box": "box", "trash can": "trash can", "plastic bag": "bag",
    "backpack": "backpack", "stairs": "stairs", "door": "door", "white door": "door",
    "electrical cable": "cable", "extension cord": "cable", "keys": "keys",
    "headphones": "headphones", "eyeglasses": "glasses", "pen": "pen",
    "light switch": "light switch", "electric fan": "fan", "game controller": "controller",
    "wheelchair": "wheelchair", "phone": "phone", "remote control": "remote", "book": "book"}
BIG_EXTRAS = {"door", "stairs", "wheelchair", "trash can", "box", "fan"}    # any distance
# where the second model knows better: "can" replaces the first model's "bottle" or "cup"
BETTER_NAME = {"can": ("bottle", "cup", "vase"), "wheelchair": ("chair",),
               "toilet paper": ("cup", "bowl", "vase"), "paper towel": ("cup", "bottle", "vase")}
# these look alike from far away, so it votes over several looks before choosing a name
LOOK_ALIKE = {"can": 1.4, "cup": 1.0, "bottle": 1.0}    # how much each vote counts
TALLEST_CAN = 0.18       # metres. A big energy drink is 17 cm. Anything longer is a bottle
EASIER = {"can": 0.3, "toilet paper": 0.3}   # needs less proof, because it's hard to spot
EXTRA_START, EXTRA_KEEP = 0.4, 0.25     # how sure it must be, to add and to keep something
EXTRA_EVERY = 0.25      # seconds between looks
EXTRA_REMEMBER = 4.0    # seconds to remember something it saw
EXTRA_MISSES = 3        # forget it sooner if it looked at that spot this many times and it's gone
# It looks at the whole picture, then zooms in on 6 pieces, one at a time, to find far things.
# Each one is (left, top, how many times bigger).
VIEWS = [(0, 0, 1)] + [(x, y, 2) for y in (100, 240) for x in (0, 160, 320)]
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
SAME_SPOT = 0.15      # metres. Two people can't be this close together, so it's one person seen twice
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


def find_kinect():
    """The Kinect camera's USB address, or None if it isn't plugged in."""
    for folder in glob.glob("/sys/bus/usb/devices/*"):
        try:
            if open(folder + "/idVendor").read().strip() != "045e":
                continue
            if open(folder + "/idProduct").read().strip() != "02ae":
                continue
            bus, device = (int(open(f"{folder}/{n}").read()) for n in ("busnum", "devnum"))
            return f"/dev/bus/usb/{bus:03d}/{device:03d}"
        except (OSError, ValueError):
            pass
    return None


def reset_usb(address):
    """Like unplugging it and plugging it back in, but from here."""
    try:
        with open(address, "wb") as device:
            fcntl.ioctl(device, 0x5514, 0)      # USBDEVFS_RESET
        return True
    except OSError:
        return False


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
        self.used, self.late = 0.0, 0.0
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
            if self.picture is not None and self.when != self.used:
                break
            time.sleep(0.05)
        picture, when = self.picture, self.when
        self.late = time.monotonic() - when         # seconds since it was taken
        if picture is None or when == self.used or self.late > 1:
            return None, None       # an old picture is worse than none
        self.used = when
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


def small_distance(depth, box):
    """Returns (metres, was it only about right?) for a small thing."""
    if depth is None:
        return None, False
    left, top, right, bottom = box[:4]
    edge_x, edge_y = 0.15 * (right - left), 0.15 * (bottom - top)
    spots = [(left + edge_x, top + edge_y, right - edge_x, bottom - edge_y),
             # can't measure it, so try what it's standing on, right under it
             (left, bottom, right, bottom + max(6, 0.4 * (bottom - top)))]
    for about, (a, b, c, d) in enumerate(spots):
        area = depth[max(0, int(b)):int(d) + 1, max(MEASURED[0], int(a)):min(MEASURED[1], int(c)) + 1]
        good = area[(area > 400) & (area < 8000)]
        if good.size >= max(6, 0.25 * area.size):
            x = (left + right) / 2 / depth.shape[1]
            return float(np.median(good)) / 1000 / math.cos(math.radians(angle(x))), bool(about)
    return None, False


def length(box, far):
    """How long something really is in metres, standing up or lying down. None without a distance."""
    if far is None:
        return None
    away = far * math.cos(math.radians(angle((box[0] + box[2]) / 2 / SIZE[1])))
    return max(box[2] - box[0], box[3] - box[1]) * away / (ZOOM * SIZE[1])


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

    def __init__(self, start_sure=START_SURE, remember=REMEMBER, seen_times=None):
        self.people = []
        self.remember = remember
        self.seen_times = seen_times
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
                    two = p["recent"][-2:]
                    if p["far"] is not None and len(two) == 2 and max(two) < p["far"] - 0.4:
                        p["far"], p["recent"] = max(two), two       # it really did come closer
                    else:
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
        self.gone += [p for p in self.people if now - p["seen"] >= self.remember and p["id"]]
        self.gone = [p for p in self.gone if now - p["seen"] < COME_BACK][-20:]
        self.people = [p for p in self.people if now - p["seen"] < self.remember]
        for p in self.people:
            if now - p["measured"] > self.remember:       # too old to trust
                p["far"], p["recent"] = None, []
        # someone only counts after a few sightings, so one bad frame is ignored
        people = [p for p in self.people if p["times"] >= (self.seen_times or SEEN_TIMES)]
        # someone it just lost, right where it sees someone now, is the same person
        here = [p for p in people if p["seen"] == now]
        people = [p for p in people if p["seen"] == now or p["look"] is None
                  or not any(same_spot((p["x"], p["far"]), (h["x"], h["far"])) for h in here)]
        for p in people:
            if p["id"] is None:
                p["id"] = self.pick_id(p)
        people.sort(key=lambda p: (p["far"] is None, p["far"] or 0, p["x"]))
        return [{"id": p["id"], "x": p["x"], "sure": round(p["sure"], 2),
                 "far": None if p["far"] is None else round(p["far"], 1), "exact": p["far"],
                 "age": max(0.0, now - p["seen"])} for p in people]

    def pick_id(self, new):
        """Their old number if they were here before, or else a new one."""
        if new["look"] is not None and self.gone:
            fits = sorted((difference(p["look"], new["look"]), i) for i, p in enumerate(self.gone))
            # it has to look like them, and clearly more than like anyone else who left
            if fits[0][0] < SAME_CLOTHES and (len(fits) == 1 or fits[1][0] - fits[0][0] > 0.05):
                return self.gone.pop(fits[0][1])["id"]
        self.next_id += 1
        return self.next_id - 1


def same_spot(a, b):
    """True if two people are standing in the same place. a and b: (x from 0 to 1, metres)"""
    if a[1] is None or b[1] is None or abs(a[1] - b[1]) > 0.2:
        return False
    return abs(a[0] - b[0]) / ZOOM * min(a[1], b[1]) < SAME_SPOT


def overlap(a, b):
    """How much two boxes cover the same spot, from 0 to 1."""
    wide = min(a[2], b[2]) - max(a[0], b[0])
    tall = min(a[3], b[3]) - max(a[1], b[1])
    if wide <= 0 or tall <= 0:
        return 0.0
    both = wide * tall
    return both / ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - both)


class Extras:
    """Looks for extra objects with a second model, which runs as its own program.

    People are never kept waiting for it, and if it crashes, the camera keeps working."""

    def __init__(self, log):
        self.log = log
        if not os.path.isdir(EXTRA_MODEL):
            raise FileNotFoundError(f"the folder {EXTRA_MODEL} is missing")
        self.memory = []        # everything it has seen lately
        self.turn = 0           # which view is next
        self.when = 0.0
        self.worker = None
        self.job, self.ready = None, threading.Event()
        threading.Thread(target=self.work, daemon=True).start()

    def start_worker(self):
        script = os.path.join(os.path.dirname(os.path.abspath(__file__)), "extras_worker.py")
        self.worker = subprocess.Popen(
            [sys.executable, script, EXTRA_MODEL, *map(str, SIZE), str(EXTRA_KEEP)],
            stdin=subprocess.PIPE, stdout=subprocess.PIPE)
        self.answer()       # waits for "ready"
        self.log.info("Also looking for cans, shoes, boxes and more")

    def answer(self):
        line = self.worker.stdout.readline()
        if not line:
            raise RuntimeError(f"it stopped with code {self.worker.wait()}")
        return line

    def ask(self, frame):
        self.worker.stdin.write(frame.tobytes())
        self.worker.stdin.flush()
        return json.loads(self.answer())

    def give(self, frame, depth, known, taken=None):
        """known: list of (name, box) the first model already found in this picture"""
        if self.job is None and time.monotonic() - self.when > EXTRA_EVERY:
            self.job = (frame.copy(), depth, known, time.monotonic() if taken is None else taken)
            self.ready.set()

    def results(self):
        """Everything it's sure about: name, box, how sure, metres, about, age."""
        now = time.monotonic()
        return [{**m, "age": now - m["seen"]} for m in list(self.memory)
                if m["times"] >= 2 and now - m["seen"] < EXTRA_REMEMBER]

    def work(self):
        crashes = 0
        while crashes < 3:
            try:
                self.start_worker()
                while True:
                    self.ready.wait()
                    self.ready.clear()
                    self.look(*self.job)
                    self.when = time.monotonic()
                    self.job = None
                    crashes = 0
            except Exception as problem:
                time.sleep(0.5)
                if not rclpy.ok():
                    return          # everything is closing, so nothing went wrong
                crashes += 1
                self.log.warning(f"The extra objects program crashed ({problem}), try {crashes} of 3")
                if self.worker is not None:
                    self.worker.kill()
                self.ready.clear()
                self.when, self.job = time.monotonic(), None
                time.sleep(2)
        self.log.error("Extra objects are off. People and normal objects still work.")
        self.job = "off"

    def look(self, frame, depth, known, taken):
        left, top, zoom = VIEWS[self.turn]
        self.turn = (self.turn + 1) % len(VIEWS)
        high, wide = SIZE[0] // zoom, SIZE[1] // zoom
        piece = frame[top:top + high, left:left + wide]
        if zoom > 1:
            piece = cv2.resize(piece, SIZE[::-1], interpolation=cv2.INTER_CUBIC)
        spotted = []
        for prompt, box, sure in self.ask(piece):
            name = EXTRA_NAMES.get(prompt)
            if name is None or (zoom > 1 and self.cut_off(box)):
                continue
            box = [box[0] / zoom + left, box[1] / zoom + top, box[2] / zoom + left, box[3] / zoom + top]
            far, about = small_distance(depth, box)
            if name not in BIG_EXTRAS and (far is None or far > FAR):
                continue
            if name == "can" and (length(box, far) or 0) > TALLEST_CAN:
                name = "bottle"
            # skip it if the first model already has a good name for this spot
            same_spot = [k for k, other in known if overlap(box, other) > 0.5]
            if any(k not in BETTER_NAME.get(name, ()) for k in same_spot):
                continue
            spotted.append({"name": name, "box": box, "sure": sure, "far": far, "about": about})
        self.remember(spotted, (left, top, left + wide, top + high), taken)

    @staticmethod
    def cut_off(box):
        """True if a zoomed piece only shows part of it. Another piece will show all of it."""
        return box[0] < 4 or box[1] < 4 or box[2] > SIZE[1] - 4 or box[3] > SIZE[0] - 4

    def remember(self, spotted, view, now):
        memory, new = self.memory, []
        seen = set()
        for s in sorted(spotted, key=lambda s: -s["sure"]):
            middle = ((s["box"][0] + s["box"][2]) / 2, (s["box"][1] + s["box"][3]) / 2)
            reach = max(12, 0.6 * max(s["box"][2] - s["box"][0], s["box"][3] - s["box"][1]))
            same = [m for m in memory + new
                    if (m["name"] == s["name"]
                        or (m["name"] in LOOK_ALIKE and s["name"] in LOOK_ALIKE))
                    and math.dist(m["middle"], middle) < reach]
            if same:
                m = min(same, key=lambda m: math.dist(m["middle"], middle))
                m["votes"][s["name"]] = (m["votes"].get(s["name"], 0)
                                         + s["sure"] * LOOK_ALIKE.get(s["name"], 1))
                if id(m) in seen:
                    continue
                if s["far"] is not None:
                    m["measured"] = now
                far = s["far"] if s["far"] is not None or now - m["measured"] > REMEMBER else m["far"]
                m.update(s, name=max(m["votes"], key=m["votes"].get), far=far, middle=middle, seen=now,
                         times=m["times"] + 1, misses=0)
                seen.add(id(m))
            elif s["sure"] >= EASIER.get(s["name"], EXTRA_START):
                new.append({**s, "middle": middle, "seen": now, "measured": now, "times": 1, "misses": 0,
                            "votes": {s["name"]: s["sure"] * LOOK_ALIKE.get(s["name"], 1)}})
                seen.add(id(new[-1]))
        for m in memory:
            inside = (view[0] + 10 < m["box"][0] and m["box"][2] < view[2] - 10
                      and view[1] + 10 < m["box"][1] and m["box"][3] < view[3] - 10)
            if id(m) not in seen and inside and view[2] - view[0] < SIZE[1]:
                m["misses"] += 1        # it zoomed in right there and it wasn't there
        self.memory = [m for m in memory + new
                       if m["misses"] < EXTRA_MISSES and now - m["seen"] < EXTRA_REMEMBER]


class PeopleNode(Node):
    NAME = "people_node"
    TOPICS = ""                     # goes in front of every topic name
    CAMERA = "Kinect"
    FRAME = "camera"                # the name of this camera's position, on its pictures
    WINDOW = "D.U.M.E. sees"
    EVERY = 0.1                     # seconds between pictures
    FIRST_ID = 1
    USE_EXTRAS = True

    def __init__(self):
        super().__init__(self.NAME)
        if not PRINT_ALL:
            self.get_logger().set_level(LoggingSeverity.WARN)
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
        self.extras = None
        if self.USE_EXTRAS:
            try:
                self.extras = Extras(self.get_logger())
            except Exception as problem:
                self.get_logger().warning(f"No extra objects, the rest still works ({problem})")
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
            self.retry_kinect(problem)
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

    def retry_kinect(self, problem):
        """After a bad start, the Kinect's software can crash, so begin again from zero."""
        address = find_kinect()
        tries = int(os.environ.get("KINECT_TRIES", 0)) + 1
        others = [w for w in find_webcams() if BACK_CAMERA not in w]
        if address is None or (tries > 3 and others):
            return          # not plugged in, or it's time to settle for another webcam
        self.get_logger().warning(f"The Kinect didn't start ({problem}). Trying again (try {tries})")
        if tries >= 2:
            worked = reset_usb(address)
            self.get_logger().warning(f"Reset its USB connection: {'done' if worked else 'not allowed'}")
        if tries >= 4:
            self.get_logger().error("Still not starting. Unplug the Kinect's USB and wall power "
                                    "for 10 seconds, then plug both back in.")
        self.deadline = None
        time.sleep(3)
        os.environ["KINECT_TRIES"] = str(tries)
        os.execv(sys.executable, [sys.executable, *sys.argv])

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
        began = time.monotonic()
        frame, depth = self.cam.read()
        late = getattr(self.cam, "late", time.monotonic() - began if frame is not None else 0.0)
        self.deadline = None
        if frame is None:
            self.misses += 1
            if self.misses % 20 == 10:       # after about 1 second, then every 2 seconds
                self.get_logger().warning("No picture from the camera. Trying to reconnect...")
                self.open_camera()
            return
        self.misses = 0
        stamp = self.get_clock().now().to_msg()
        # when it was taken, not when it got here
        whole = stamp.sec * 10 ** 9 + stamp.nanosec - int(min(late, 1.0) * 1e9)
        stamp.sec, stamp.nanosec = whole // 10 ** 9, whole % 10 ** 9
        taken, taken_mono = round(whole / 1e9, 3), time.monotonic() - late
        self.has_depth = depth is not None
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
                if kind == 0 or self.objects[kind] in BIG:
                    far, x = measure(depth, b, person=kind == 0)
                else:
                    far, x = small_distance(depth, b)[0], None
                if x is None or kind != 0:
                    x = (b[0] + b[2]) / 2 / width
                look = clothes(frame, b) if kind == 0 else None
                # boxes come biggest first, so a second box on someone gets left out
                if kind == 0 and any(same_spot((x, far), (t[0], t[2])) for t in things):
                    continue
                things.append((x, b[4], far, look))
            return things

        if self.extras:
            known = [(self.objects[k], b[:4]) for k in boxes if k != 0 for b in boxes[k]
                     if b[4] >= OBJECT_START]
            self.extras.give(frame, depth, known, taken_mono)

        now = time.monotonic()
        people = self.tracker.update(found(0), now)
        self.send_objects(found, now, taken)
        ids = [p["id"] for p in people]
        bearings = [self.angle(p["x"]) for p in people]
        degrees, meters = [round(b) for b in bearings], [p["far"] for p in people]
        text = people_message(taken, people, bearings, self.in_words, self.source(), self.has_depth)
        self.pub.publish(String(data=text))
        if self.changed(ids, degrees, meters):    # only print when something changes
            self.get_logger().info(text)
            self.last = (degrees, meters, ids)
        picture = result[np.array(visible, dtype=bool)].plot() if any(visible) else frame.copy()
        for e in (self.extras.results() if self.extras else []):
            name, sure = e["name"], e["sure"]
            left, top, right, bottom = map(int, e["box"])
            cv2.rectangle(picture, (left, top), (right, bottom), (0, 200, 0), 2)
            long = length(e["box"], e["far"]) if name in LOOK_ALIKE else None
            size = f" {100 * long:.0f}cm" if long else ""
            cv2.putText(picture, f"{name} {sure:.2f}{size}", (left, max(14, top - 5)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 200, 0), 2, cv2.LINE_AA)
        self.show(picture, depth, people, degrees)

    def source(self):
        """Which camera this is. Without the Kinect there are no distances, so say so."""
        return "kinect" if isinstance(self.cam, Kinect) else "webcam"

    def matters(self, kind, box, depth, frame):
        """Big things always matter. Small things only matter up to a few metres."""
        if self.objects[kind] in BIG:
            return True
        far = small_distance(depth, box)[0]
        if far is None:     # can't measure: if it fills a lot of the picture, it's close
            size = (box[2] - box[0]) * (box[3] - box[1])
            return size > 0.05 * frame.shape[0] * frame.shape[1]
        already_there = bool(self.object_trackers[kind].people)
        return far <= FAR + (0.3 if already_there else 0)       # so it doesn't flicker at the line

    def send_picture(self, frame, stamp):
        """Shares the camera, because only one program can open the Kinect."""
        if self.picture_pub.get_subscription_count():       # no work if nobody's watching
            message = Image()
            message.header.stamp, message.header.frame_id = stamp, self.FRAME
            message.height, message.width = frame.shape[:2]
            message.encoding, message.is_bigendian = "bgr8", 0
            message.step = frame.shape[1] * 3
            message.data = array.array("B", frame.tobytes())
            self.picture_pub.publish(message)
        if self.jpeg_pub.get_subscription_count():
            ok, jpeg = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 85])
            if ok:
                message = CompressedImage()
                message.header.stamp, message.header.frame_id = stamp, self.FRAME
                message.format = "bgr8; jpeg compressed bgr8"
                message.data = array.array("B", jpeg.tobytes())
                self.jpeg_pub.publish(message)

    def send_objects(self, found, now, taken):
        objects = []
        for kind, name in self.objects.items():
            for o in self.object_trackers[kind].update(found(kind), now):
                objects.append(object_row(name, o["sure"], self.angle(o["x"]), o["exact"], False, o["age"]))
        first = list(objects)           # what the first model says. The second one can correct it
        for e in (self.extras.results() if self.extras else []):
            name, bearing = e["name"], self.angle((e["box"][0] + e["box"][2]) / 2 / SIZE[1])
            near = [k for k in objects if abs(k["bearing"] - bearing) <= 3 and any(k is f for f in first)]
            objects = [k for k in objects if not any(k is x for x in near)
                       or k["name"] not in BETTER_NAME.get(name, ())]
            if not any(k["name"] == name for k in near):
                objects.append(object_row(name, e["sure"], bearing, e["far"], e["about"], max(0.01, e["age"])))
        self.object_pub.publish(String(data=objects_message(taken, objects, self.source(), self.has_depth)))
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
    node = None
    try:
        node = kind()
        rclpy.spin(node)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    except Exception:
        if rclpy.ok():      # after Ctrl + C, it can fail while sending its last message
            raise
    finally:
        if node is not None and node.cam is not None:
            node.cam.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
