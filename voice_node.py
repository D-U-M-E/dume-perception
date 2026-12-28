import json, queue
import rclpy
import sounddevice as sd
from rclpy.node import Node
from std_msgs.msg import String
from vosk import Model, KaldiRecognizer, SetLogLevel

# Add or change commands here. Keep "[unk]" last, it means "something else".
COMMANDS = [
    "go to the kitchen",
    "go to the bedroom",
    "come here",
    "follow me",
    "turn around",
    "stop",
    "[unk]",
]

class VoiceNode(Node):
    def __init__(self):
        super().__init__("voice_node")
        self.pub = self.create_publisher(String, "voice_command", 10)
        SetLogLevel(-1)
        rate = int(sd.query_devices(kind="input")["default_samplerate"])
        self.rec = KaldiRecognizer(Model(lang="en-us"), rate, json.dumps(COMMANDS))
        self.heard = queue.Queue()
        self.mic = sd.RawInputStream(samplerate=rate, blocksize=4000, dtype="int16",
                                     channels=1, callback=self.on_sound)
        self.mic.start()
        self.timer = self.create_timer(0.05, self.listen)
        self.get_logger().info("Listening. Press Ctrl + C to stop.")

    def on_sound(self, data, frames, time, status):
        self.heard.put(bytes(data))

    def listen(self):
        while not self.heard.empty():
            if self.rec.AcceptWaveform(self.heard.get()):
                text = json.loads(self.rec.Result())["text"]
                if text in COMMANDS and text != "[unk]":
                    self.pub.publish(String(data=text))
                    self.get_logger().info("Sent: " + text)

rclpy.init()
node = VoiceNode()
try:
    rclpy.spin(node)
except KeyboardInterrupt:
    pass
finally:
    node.mic.stop()
    node.mic.close()
