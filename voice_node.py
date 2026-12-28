"""D.U.M.E. voice: hears any sentence and sends what to do on /voice_command.

Example: {"action": "go", "place": "washroom", "text": "Go to the washroom."}
Actions: go, follow, come, turn around, stop, unknown
Vosk listens only for "stop" because it's quick. Whisper handles the rest."""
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
PLACES = ("washroom, bathroom, bedroom, kitchen, living room, hallway, door, "
          "window, table, chair, couch, bed, desk, fridge")

GO = re.compile(r"\b(?:go|drive|move|head|take me|bring me|get me)\b"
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
        place = END.sub("", found["place"]).strip()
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
            Model(model_name="vosk-model-small-en-us-0.15"), RATE, '["stop", "[unk]"]')
        self.whisper = WhisperModel("small.en", device="cpu", compute_type="int8")
        self.for_stop = queue.Queue()
        self.for_whisper = queue.Queue()
        self.last_stop = -10.0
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

    def listen_for_stop(self):
        while rclpy.ok():
            block = self.for_stop.get()
            sound = (np.clip(block, -1, 1) * 32767).astype(np.int16).tobytes()
            if self.stop_ear.AcceptWaveform(sound):
                words = json.loads(self.stop_ear.Result()).get("text", "")
            else:
                words = json.loads(self.stop_ear.PartialResult()).get("partial", "")
            if "stop" in words.split():
                now = time.monotonic()
                if now - self.last_stop > 1:     # one "stop" shouldn't print 3 times
                    self.send("stop", None, "stop")
                self.last_stop = now
                self.stop_ear.Reset()

    def listen_for_sentences(self):
        for audio in sentences(self.for_whisper.get):
            # when this sentence began, counting any sound still waiting in line
            waiting = self.for_whisper.qsize() * BLOCK
            began = time.monotonic() - (len(audio) + waiting) / RATE
            parts, _ = self.whisper.transcribe(audio, beam_size=5, vad_filter=True,
                                               condition_on_previous_text=False,
                                               hotwords=PLACES)
            text = " ".join(p.text.strip() for p in parts if p.no_speech_prob < 0.6)
            if not text:
                continue
            if self.last_stop >= began:      # you said stop after this, so forget it
                continue
            result = understand(text)
            if result["action"] == "stop":
                self.last_stop = time.monotonic()
            self.send(result["action"], result["place"], text)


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
