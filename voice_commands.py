import json, queue
import sounddevice as sd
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

SetLogLevel(-1)
rate = int(sd.query_devices(kind="input")["default_samplerate"])
heard = queue.Queue()
rec = KaldiRecognizer(Model(lang="en-us"), rate, json.dumps(COMMANDS))

def callback(data, frames, time, status):
    heard.put(bytes(data))

with sd.RawInputStream(samplerate=rate, blocksize=4000, dtype="int16", channels=1, callback=callback):
    print("Say a command. Press Ctrl + C to stop.")
    while True:
        if rec.AcceptWaveform(heard.get()):
            text = json.loads(rec.Result())["text"]
            if text in COMMANDS and text != "[unk]":
                print("COMMAND:", text)
            elif text:
                print("Not a command:", text)
