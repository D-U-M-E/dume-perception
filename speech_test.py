import json, queue
import sounddevice as sd
from vosk import Model, KaldiRecognizer, SetLogLevel

SetLogLevel(-1)
rate = int(sd.query_devices(kind="input")["default_samplerate"])
heard = queue.Queue()
rec = KaldiRecognizer(Model(lang="en-us"), rate)

def callback(data, frames, time, status):
    heard.put(bytes(data))

with sd.RawInputStream(samplerate=rate, blocksize=8000, dtype="int16", channels=1, callback=callback):
    print("Talk now. Press Ctrl + C to stop.")
    while True:
        if rec.AcceptWaveform(heard.get()):
            text = json.loads(rec.Result())["text"]
            if text:
                print("You said:", text)
