"""The camera on the back of the chair. Same as people_node.py, but for what's behind.

It sends on /back/people, /back/objects and /back/camera/image_raw.
"degrees" is from the front of the robot, like everywhere else, so straight behind is 180.
Plus is the robot's left side, minus is its right side.
"meters" is always null, because this camera can't measure distance.
"ids" start at 1001 here, and don't match the front camera's."""
import math
import os
import time

import people_node
from people_node import BACK_CAMERA, NoCamera, PeopleNode, Webcam, find_webcams

ZOOM = 1.15                     # the C270's lens (focal length / picture width), estimated
people_node.SEEN_TIMES = 3      # it looks less often, so it needs fewer sightings


class BackNode(PeopleNode):
    NAME = "back_node"
    TOPICS = "back/"
    CAMERA = "back camera"
    FRAME = "back_camera"
    WINDOW = "D.U.M.E. sees behind"
    EVERY = 0.2                 # 5 times a second, to leave the processor for the rest
    FIRST_ID = 1001
    USE_EXTRAS = False          # the helper model only runs for the front, to save power

    def load_model(self):
        # if the fast model doesn't exist yet, people_node is making it, so wait for it
        for _ in range(120):
            if os.path.exists(os.path.join(people_node.FAST_MODEL, "metadata.yaml")):
                break
            time.sleep(1)
        return super().load_model()

    def start_camera(self):
        if self.cam is not None:
            self.cam.release()
        self.cam = NoCamera()
        reason = f"{BACK_CAMERA} isn't plugged in"
        for address in find_webcams():
            if BACK_CAMERA in address:
                try:
                    self.cam = Webcam(address)
                    self.get_logger().info(f"Using the back camera ({self.cam.setting})")
                    os.environ["KINECT_TRIES"] = "0"
                    return
                except OSError as problem:
                    reason = str(problem)
        self.get_logger().warning(f"No back camera. {reason}")

    def angle(self, x):
        # this camera faces backwards, so its left is the robot's right
        behind = math.degrees(math.atan((0.5 - x) / ZOOM))
        return behind + 180 if behind <= 0 else behind - 180

    def in_words(self, degrees):
        off = 180 - abs(degrees)
        if off < 3:
            return "behind"
        return f"behind, {off} degrees {'left' if degrees > 0 else 'right'}"

    def changed(self, ids, degrees, meters):
        # 179 and -179 are nearly the same direction, so compare from straight behind
        turned = [d - 180 if d > 0 else d + 180 for d in degrees]
        if self.last is None or self.last[2] != ids:
            return True
        before = [d - 180 if d > 0 else d + 180 for d in self.last[0]]
        return any(abs(a - b) >= 5 for a, b in zip(before, turned))


if __name__ == "__main__":
    people_node.main(BackNode)
