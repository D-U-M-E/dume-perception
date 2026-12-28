"""D.U.M.E. voice: hears any sentence and sends what to do on /voice_command.

Example: {"action": "go", "place": "washroom", "text": "Go to the washroom."}
Actions: go, follow, come, turn around, stop, resume, unknown
Vosk listens only for "stop" because it's quick, but it gets fooled by normal talking.
So it stops right away, then Whisper checks. If you were just talking, it sends
"resume", which means carry on with what you were doing."""
import json
import queue
import re
import threading
import time

import numpy as np
import rclpy
import sounddevice as sd
from faster_whisper import WhisperModel
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from std_msgs.msg import String
from vosk import KaldiRecognizer, Model, SetLogLevel

RATE = 16000        # sound samples per second
BLOCK = 1600        # 0.1 seconds of sound
QUIET_BLOCKS = 8    # 0.8 seconds of quiet means you finished talking
MAX_BLOCKS = 100    # cut off after 10 seconds

# Hints so Whisper spells these right. It can still hear places that aren't here.
PLACES = ("washroom, bathroom, bedroom, kitchen, living room, hallway, front door, "
          "window, table, chair, couch, desk, fridge, turn around, follow me, come here")
# If "stop" was heard but Whisper wrote at least this many words with no "stop" in them,
# you were just talking. Anything shorter is unclear, so the robot stays stopped.
JUST_TALKING = 4

GO = re.compile(r"\b(?:go|goes|drive|move|head|take me|bring me|get me)\b"
                r"(?: \w+){0,2}? (?:to|into|in|by|near|towards?)"
                r"(?: (?:the|my|a|an|your|our))? (?P<place>.+)")
GO_SHORT = re.compile(r"\bgo (?:over )?(?P<place>there|here|home|outside|upstairs|downstairs)\b")
END = re.compile(r"(?: (?:please|now|for me|right now|thanks|thank you|okay|ok))+$")


def understand(text):
    """Turns a sentence into an action and a place."""
    t = re.sub(r"[^a-z' ]+", " ", text.lower().replace("\u2019", "'"))
    t = re.sub(r" +", " ", t).strip()
    if re.search(r"\bstop\b", t):                        # stop always wins
        return {"action": "stop", "place": None}
    if re.search(r"\b(?:don't|do not|never|not)\b", t):  # "don't go to the kitchen"
        return {"action": "unknown", "place": None}
    if re.search(r"\bfollow me\b", t):
        return {"action": "follow", "place": None}
    if re.search(r"\bcome (?:over )?(?:here|to me)\b", t):
        return {"action": "come", "place": None}
    if re.search(r"\bturn around\b", t):
        return {"action": "turn around", "place": None}
    found = GO_SHORT.search(t) or GO.search(t)
    if found:
        # if you repeat yourself, keep only the first place
        place = re.split(r" (?:go|take me|bring me|get me|drive) (?:to|into|in)\b", found["place"])[0]
        place = END.sub("", place).strip()
        if place and not re.search(r"\b(?:minute|second|bit|while|hour)s?$", place):
            return {"action": "go", "place": place}
    return {"action": "unknown", "place": None}


def sentences(next_block):
    """Collects sound while someone talks, and gives it back when they finish."""
    noise = float(np.median([np.abs(next_block()).mean() for _ in range(15)]))
    before, talking, quiet = [], [], 0
    while True:
        block = next_block()
        loud = np.abs(block).mean()
        if loud > max(noise * 2.5, 0.003):
            if not talking:
                talking = before[:]       # keep the start of the first word
            talking.append(block)
            quiet = 0
        elif talking:
            talking.append(block)
            quiet += 1
        else:
            noise = 0.95 * noise + 0.05 * loud    # get used to the room
            before = (before + [block])[-4:]
        if talking and (quiet >= QUIET_BLOCKS or len(talking) >= MAX_BLOCKS):
            if len(talking) - quiet >= 8:         # ignore clicks and bumps
                yield np.concatenate(talking)
            before, talking, quiet = [], [], 0


class VoiceNode(Node):
    def __init__(self):
        super().__init__("voice_node")
        self.pub = self.create_publisher(String, "voice_command", 10)
        self.get_logger().info("Loading the voice models...")
        SetLogLevel(-1)
        self.stop_ear = KaldiRecognizer(
            Model(model_name="vosk-model-small-en-us-0.15"), RATE,
            '["stop", "[unk]"]')
        self.whisper = WhisperModel("small.en", device="cpu", compute_type="int8")
        self.for_stop = queue.Queue()
        self.for_whisper = queue.Queue()
        self.last_stop = -10.0
        self.stopped_at = None      # when the robot was told to stop, or None if it can move
        self.lock = threading.Lock()
        self.mic = sd.InputStream(samplerate=RATE, blocksize=BLOCK, channels=1,
                                  dtype="float32", callback=self.heard)
        self.mic.start()
        threading.Thread(target=self.listen_for_stop, daemon=True).start()
        threading.Thread(target=self.listen_for_sentences, daemon=True).start()
        self.get_logger().info("Listening. Press Ctrl + C to stop.")

    def heard(self, data, frames, when, status):
        block = data[:, 0].copy()
        self.for_stop.put(block)
        self.for_whisper.put(block)

    def send(self, action, place, text):
        message = json.dumps({"action": action, "place": place, "text": text})
        self.pub.publish(String(data=message))
        self.get_logger().info(f"Sent: {message}")

    def stop(self, text):
        now = time.monotonic()
        if now - self.last_stop > 1:     # one "stop" shouldn't print 3 times
            self.send("stop", None, text)
        self.last_stop = now
        if self.stopped_at is None:
            self.stopped_at = now

    def listen_for_stop(self):
        while rclpy.ok():
            block = self.for_stop.get()
            sound = (np.clip(block, -1, 1) * 32767).astype(np.int16).tobytes()
            if self.stop_ear.AcceptWaveform(sound):
                words = json.loads(self.stop_ear.Result()).get("text", "")
            else:
                words = json.loads(self.stop_ear.PartialResult()).get("partial", "")
            if "stop" in words.split():
                with self.lock:
                    self.stop("quick stop")
                self.stop_ear.Reset()

    def listen_for_sentences(self):
        for audio in sentences(self.for_whisper.get):
            # when this sentence began and ended, counting sound still waiting in line
            ended = time.monotonic() - self.for_whisper.qsize() * BLOCK / RATE
            began = ended - len(audio) / RATE
            parts, _ = self.whisper.transcribe(audio, beam_size=5, vad_filter=True,
                                               condition_on_previous_text=False,
                                               hotwords=PLACES,
                                               temperature=0,       # one try, no slow retries
                                               max_new_tokens=60)
            text = " ".join(p.text.strip() for p in parts if p.no_speech_prob < 0.6)
            if text:
                with self.lock:
                    self.decide(text, began, ended)

    def decide(self, text, began, ended):
        result = understand(text)
        quick = self.last_stop >= began          # the quick listener heard "stop"
        if result["action"] == "stop":
            if quick:
                self.get_logger().info(f"Stop was real: {text}")
            else:
                self.get_logger().info("The quick listener missed this one:")
                self.stop(text)
            return
        if self.last_stop > ended:               # you said stop after this, so forget it
            self.get_logger().info(f"Ignored, you said stop after: {text}")
            return
        if quick and len(text.split()) < JUST_TALKING:
            self.get_logger().info(f"Not sure, so staying stopped: {text}")
            return
        if result["action"] != "unknown":        # a new order, so it can move again
            self.stopped_at = None
        elif quick and self.stopped_at is not None and self.stopped_at >= began:
            # only undo a stop that this sentence caused, never an earlier real one
            self.stopped_at = None
            result["action"] = "resume"
        self.send(result["action"], result["place"], text)
        late = time.monotonic() - ended
        if late > 3:
            self.get_logger().warn(f"That took {late:.1f} seconds, which is slow")


def main():
    rclpy.init()
    node = VoiceNode()
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        node.mic.stop()


if __name__ == "__main__":
    main()
