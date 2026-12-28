"""Hears any sentence, then works out what to do and where to go.
Only a test: it prints, it doesn't send anything to ROS."""
import queue
import re
import time

import numpy as np

RATE = 16000        # sound samples per second
BLOCK = 1600        # 0.1 seconds of sound
QUIET_BLOCKS = 8    # 0.8 seconds of quiet means you finished talking
MAX_BLOCKS = 100    # cut off after 10 seconds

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


def main():
    import sounddevice as sd
    from faster_whisper import WhisperModel

    print("Loading. The first time, it downloads about 500 MB...")
    model = WhisperModel("small.en", device="cpu", compute_type="int8")
    sound = queue.Queue()

    def heard(data, frames, when, status):
        sound.put(data[:, 0].copy())

    with sd.InputStream(samplerate=RATE, blocksize=BLOCK, channels=1,
                        dtype="float32", callback=heard):
        print("Stay quiet for 2 seconds...")

        def next_block():
            return sound.get()

        for _ in range(5):
            next_block()
        print("Then talk normally. Press Ctrl + C to stop.\n")
        for audio in sentences(next_block):
            start = time.monotonic()
            parts, _ = model.transcribe(audio, beam_size=5, vad_filter=True,
                                        condition_on_previous_text=False)
            text = " ".join(p.text.strip() for p in parts if p.no_speech_prob < 0.6)
            if not text:
                continue
            result = understand(text)
            print(f'Heard:  "{text}"   ({time.monotonic() - start:.1f}s)')
            print(f"Action: {result['action']}   Place: {result['place'] or '-'}\n")


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\nStopped.")
