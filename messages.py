"""What goes out on /people and /objects. Kept here so tests and the simulation send exactly the
same thing as the cameras.

"degrees" and "meters" are rounded, for people to read. "bearing" and "range" are the same two,
exact, for programs. "age" is how many seconds before "time" it was last really seen: 0 means it's
in this picture. "source" says which camera this is, and "depth" if that camera can measure."""
import json

VERSION = 2


def people_message(taken, people, bearings, words, source="kinect", depth=True):
    """people: list of {"id", "sure", "far", "age", "exact"}. bearings: exact degrees for each."""
    return json.dumps({
        "v": VERSION, "time": taken, "count": len(people), "ids": [p["id"] for p in people],
        "confidence": [p["sure"] for p in people], "where": [words(round(b)) for b in bearings],
        "degrees": [round(b) for b in bearings], "meters": [p["far"] for p in people],
        "ages": [round(p.get("age", 0.0), 2) for p in people],
        "bearings": [round(b, 2) for b in bearings],
        "ranges": [None if p["far"] is None else round(p.get("exact", p["far"]), 3) for p in people],
        "source": source, "depth": depth})


def object_row(name, sure, bearing, far, about=False, age=0.0):
    return {"name": name, "confidence": round(sure, 2), "degrees": round(bearing),
            "meters": None if far is None else round(far, 1), "about": about, "age": round(age, 2),
            "bearing": round(bearing, 2), "range": None if far is None else round(far, 3)}


def objects_message(taken, rows, source="kinect", depth=True):
    return json.dumps({"v": VERSION, "time": taken, "objects": rows, "source": source, "depth": depth})
