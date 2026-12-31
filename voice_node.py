"""D.U.M.E. voice: say "Hey Dummy" and an order, and it goes out on /voice_command.

Example: {"time": 1798585174.7, "action": "go", "place": "washroom",
          "text": "go to the washroom", "confidence": 0.88}
"time" is when the person finished talking, in seconds.
"confidence" is how sure Whisper is about the words, from 0 to 1.
Actions: go, follow, come, turn around, unknown
"unknown" means it was talking to the robot, but it isn't one of these orders.
There is NO voice stop. Stopping is the job of the physical stop button."""
import json
import os
import queue
import re
import threading
import time

import numpy as np
import rclpy
import sounddevice as sd
from faster_whisper import WhisperModel
from faster_whisper.vad import get_vad_model
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from std_msgs.msg import String

RATE = 16000            # sound samples per second
CHUNK = 512             # the speech detector works on pieces this big
BLOCK = CHUNK * 3       # about 0.1 seconds of sound
SPEECH_START = 0.5      # how sure it must be that someone started talking
SPEECH_KEEP = 0.3       # how sure it must be that they're still talking
QUIET_BLOCKS = 7        # about 0.7 seconds of quiet means you finished
MAX_BLOCKS = 100        # cut off after about 10 seconds
AWAKE_FOR = 8           # seconds to give the order after just saying "Hey Dummy"
TOO_OLD = 8             # seconds. An order later than this is thrown away
MICROPHONE = "C270"     # part of the microphone's name. "" means whatever the PC normally uses
MIC_TIMEOUT = 3         # seconds without sound before the mic is restarted

# Hints so Whisper spells these right. It can still hear places that aren't here.
HINTS = ("Hey Dummy, washroom, bathroom, bedroom, kitchen, living room, hallway, front door, "
         "window, table, chair, couch, desk, fridge, turn around, follow me, come here, "
         "bottle, can, toilet paper, shoe, box, backpack, trash can")

# The name, with room for accents: "hey dummy", "hi dumi", "ok tummy", "hey do me"...
SOUNDS_LIKE_DUMMY = (r"(?:[dt](?:a|e|i|o|u|oo|ou|uh)(?:mm?|bb?|mb)(?:y|ie|i|ee|ey|e|a|ies|ys)"
                     r"|du?mb(?: ?(?:me|e|y))?|do me|due me|the me|doom|dume)")
NAME = re.compile(rf"\b(?:hey|hay|hei|hi|hello|ok|okay|yo|eh|ay)[\s,.!?-]*{SOUNDS_LIKE_DUMMY}\b[\s,.!?]*"
                  r"|^(?:(?:a|the|uh|um|so)\s+)?(?:dummy|dummie|dumby|dumi)\b[\s,.!?]*", re.I)
NAME_LAST = re.compile(r"[\s,]+(?:dummy|dummie|dumby|dumi)[\s.!?]*$", re.I)

GO = re.compile(r"\b(?:go|goes|come|drive|move|head|take me|bring me|get me)\b"
                r"(?: \w+){0,2}? (?:to|into|in|by|near|towards?|beside|behind|at)"
                r"(?: (?:the|my|a|an|your|our))? (?P<place>.+)")
GO_SHORT = re.compile(r"\bgo (?:over )?(?P<place>there|here|home|outside|upstairs|downstairs)\b")
END = re.compile(r"(?: (?:please|now|for me|right now|thanks|thank you|okay|ok))+$")
AGAIN = re.compile(r" (?:go|take me|bring me|get me|drive) (?:to|into|in)\b")
NOT_AN_ORDER = re.compile(r"\b(?:\w+n't|dont|do not|never|nevermind|not|stop|cancel|quit|no longer|avoid)\b")
# "stop, dummy" and "forget it, dummy" count too. Programs that listen can cancel what they're doing
CANCEL = re.compile(r"\b(?:stop|cancel|halt|freeze|pause|never ?mind|abort|forget (?:it|that|about it)|wait|hold (?:on|up|it)"
                    r"|quit|no longer|not now)\b"
                    r"|\b(?:don't|dont|do not|never|no need to)(?: \w+){0,2}? (?:go|move|come|follow|find|look|locate|approach"
                    r"|drive|turn|take|bring|start|bother|do (?:it|that))\b")
LOOK_FOR = re.compile(r"^(?:please )?(?:find|look for|search for|where is|where's|where are)\b")
UNFINISHED = re.compile(r"\b(?:go|take me|bring me|get me|drive|to|the|my|into|near|by)[\s,.]*$", re.I)


def clean(text):
    text = re.sub(r"[^a-z0-9' ]+", " ", text.lower().replace("\u2019", "'"))
    return re.sub(r" +", " ", text).strip()


def understand(text):
    """Turns a sentence into an action and a place."""
    t = clean(text)
    if NOT_AN_ORDER.search(t):      # "don't go to the kitchen", "stop following me"
        return "unknown", None
    if re.search(r"\bfollow me\b", t):
        return "follow", None
    if re.search(r"\bcome (?:over )?(?:here|to me)\b", t):
        return "come", None
    if re.search(r"\bturn around\b", t):
        return "turn around", None
    found = GO_SHORT.search(t) or GO.search(t)
    if found:
        place = END.sub("", AGAIN.split(found["place"])[0]).strip()
        if place in ("the", "my", "a", "an", "your", "our"):    # cut off too early
            return "unknown", None
        if place and not re.search(r"\b(?:minute|second|bit|while|hour)s?$", place):
            return "go", place
    return "unknown", None


def find_name(text):
    """Returns (was it called?, the rest of the sentence)."""
    called = NAME.search(text)
    if called:
        parts = [p.strip() for p in NAME.split(text)[1:]]      # the last thing said after the name
        order = next((p for p in reversed(parts) if p.strip(" ,.!?")), "")
        before = text[:called.start()].strip()
        if not order and CANCEL.search(clean(before)):         # "stop! hey dummy!"
            order = before
        return True, order
    last = NAME_LAST.search(text)           # "go to the kitchen, dummy"
    start = clean(text[:last.start()]) if last else ""
    if last and (understand(start)[0] != "unknown" or CANCEL.search(start) or LOOK_FOR.search(start)):
        return True, text[:last.start()].strip()
    return False, text


class SpeechDetector:
    """Tells talking apart from motors, music and bangs. Remembers the last few sounds."""

    def __init__(self):
        self.session = get_vad_model().session
        self.reset()

    def reset(self):
        self.h = np.zeros((1, 1, 128), np.float32)
        self.c = np.zeros((1, 1, 128), np.float32)
        self.before = np.zeros(64, np.float32)

    def __call__(self, block):
        best = 0.0
        for piece in block.reshape(-1, CHUNK):
            sound = np.concatenate([self.before, piece])[None]
            out, self.h, self.c = self.session.run(None, {"input": sound, "h": self.h, "c": self.c})
            self.before = piece[-64:]
            best = max(best, float(np.ravel(out)[0]))
        return best


def sentences(next_block, detector):
    """Collects sound while someone talks, and gives it back when they finish."""
    before, talking, spoken, quiet = [], [], 0, 0
    while True:
        block = next_block()
        sure = detector(block)
        if sure >= (SPEECH_KEEP if talking else SPEECH_START):
            if not talking:
                talking = before[:]         # keep the start of the first word
            talking.append(block)
            spoken += 1
            quiet = 0
        elif talking:
            talking.append(block)
            quiet += 1
        else:
            before = (before + [block])[-5:]
        if talking and (quiet >= QUIET_BLOCKS or len(talking) >= MAX_BLOCKS):
            if spoken >= 3:
                yield np.concatenate(talking)
            before, talking, spoken, quiet = [], [], 0, 0
            detector.reset()


def even_volume(audio):
    """Makes quiet voices louder, so soft and loud people sound the same to Whisper."""
    audio = audio - audio.mean()
    loud = float(np.percentile(np.abs(audio), 99))
    return np.clip(audio * min(0.5 / max(loud, 1e-4), 30), -1, 1).astype(np.float32)


class VoiceNode(Node):
    def __init__(self):
        super().__init__("voice_node")
        self.pub = self.create_publisher(String, "voice_command", 10)
        self.get_logger().info("Loading the voice model...")
        self.whisper = WhisperModel("small.en", device="cpu", compute_type="int8", cpu_threads=5)
        self.detector = SpeechDetector()
        self.transcribe(np.zeros(RATE, np.float32))      # warm up, so the first order is quick
        self.sound = queue.Queue()
        self.mic = None
        self.awake_until = -100.0
        self.unfinished = ""
        self.unfinished_sure = 1.0
        threading.Thread(target=self.keep_going, daemon=True).start()

    def find_mic(self):
        """The microphone's number, whichever port it's in."""
        if not MICROPHONE:
            return None
        sd._terminate()         # look again, in case it was just plugged in
        sd._initialize()
        mics = [(sd.query_hostapis(d["hostapi"])["name"] != "PulseAudio", number)
                for number, d in enumerate(sd.query_devices())
                if MICROPHONE in d["name"] and d["max_input_channels"] > 0]
        if not mics:
            raise RuntimeError(f"no {MICROPHONE} microphone, check that it's plugged in")
        return min(mics)[1]     # PulseAudio's version first, because it can share the mic

    def open_mic(self):
        self.close_mic()
        mic = self.find_mic()
        self.sound = sound = queue.Queue()

        def heard(data, frames, when, status):
            sound.put(data[:, 0].copy())

        self.mic = sd.InputStream(device=mic, samplerate=RATE, blocksize=BLOCK, channels=1,
                                  dtype="float32", callback=heard)
        self.mic.start()
        self.get_logger().info(f"Microphone: {MICROPHONE or 'the default one'}")
        self.get_logger().info('Listening. Say "Hey Dummy" and an order. Press Ctrl + C to stop.')

    def close_mic(self):
        if self.mic is not None:
            try:
                self.mic.close()
            except Exception:
                pass
            self.mic = None

    def next_block(self):
        try:
            return self.sound.get(timeout=MIC_TIMEOUT)
        except queue.Empty:
            raise RuntimeError("no sound from the microphone") from None

    def keep_going(self):
        """If anything goes wrong, like the mic being unplugged, start listening again."""
        while rclpy.ok():
            try:
                self.open_mic()
                self.detector.reset()
                self.listen()
            except Exception as problem:
                if not rclpy.ok():
                    return
                self.get_logger().error(f"Voice problem, trying again: {problem}")
                self.awake_until, self.unfinished = -100.0, ""
                time.sleep(2)

    def transcribe(self, audio):
        parts, _ = self.whisper.transcribe(
            even_volume(audio), beam_size=3, temperature=0, hotwords=HINTS, max_new_tokens=50,
            condition_on_previous_text=False, without_timestamps=True)
        good = [p for p in parts if p.no_speech_prob < 0.7 and p.avg_logprob > -1.2]
        sure = min((float(np.exp(p.avg_logprob)) for p in good), default=0.0)
        return " ".join(p.text.strip() for p in good).strip(), round(min(sure, 1.0), 2)

    def listen(self):
        for audio in sentences(self.next_block, self.detector):
            # when this sentence began and ended, counting sound still waiting in line
            ended = time.monotonic() - self.sound.qsize() * BLOCK / RATE
            began = ended - len(audio) / RATE
            text, sure = self.transcribe(audio)
            words = clean(text)
            # in noise, Whisper sometimes just repeats the hints back
            if words and not (len(words.split()) >= 4 and words in clean(HINTS)):
                self.decide(text, sure, began, ended)

    def decide(self, text, sure, began, ended):
        called, order = find_name(text)
        if not called and began > self.awake_until:
            self.unfinished = ""
            self.get_logger().info("Heard something that wasn't for me.")     # nobody's business, so not in the log
            return
        if not called and self.unfinished:           # "go to the..." then "kitchen"
            order = f"{self.unfinished} {order}"
            sure = min(sure, self.unfinished_sure)
        late = time.monotonic() - ended
        if late > TOO_OLD and not CANCEL.search(clean(order)):      # a late "stop" still means stop
            self.get_logger().warning(f"Threw away an old order ({late:.0f} seconds late).")
            return
        action, place = understand(order)
        if not order or (action == "unknown" and UNFINISHED.search(order) and not NOT_AN_ORDER.search(clean(order))):
            self.unfinished, self.unfinished_sure = order.rstrip(" ,."), sure
            self.awake_until = ended + AWAKE_FOR
            self.get_logger().info(f"Yes? I'm listening.")
            return
        self.unfinished, self.awake_until = "", -100.0
        spoken = self.get_clock().now().nanoseconds / 1e9 - late
        message = json.dumps({"time": round(spoken, 3), "action": action, "place": place,
                              "text": order, "confidence": sure})
        self.pub.publish(String(data=message))
        # print only shows it here. The logger would also keep it in a file
        print(f"Heard: {order}  (sure: {sure}, {late:.1f} s)", flush=True)


def main():
    rclpy.init()
    node = VoiceNode()
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        node.close_mic()
        os._exit(0)     # leave right away, so Whisper cannot crash while closing


if __name__ == "__main__":
    main()
