import json
import cv2
import rclpy
from rclpy.node import Node
from std_msgs.msg import String
from ultralytics import YOLO

class PeopleNode(Node):
    def __init__(self):
        super().__init__("people_node")
        self.pub = self.create_publisher(String, "people", 10)
        self.model = YOLO("yolo26n.pt")
        self.cam = cv2.VideoCapture(0)
        self.last = None
        self.timer = self.create_timer(0.1, self.look)   # 10 times a second
        self.get_logger().info("Looking for people. Press Ctrl + C to stop.")

    def look(self):
        ok, frame = self.cam.read()
        if not ok:
            self.get_logger().warn("No picture from the camera")
            return
        # class 0 is "person"
        result = self.model(frame, classes=[0], conf=0.5, verbose=False)[0]
        width = frame.shape[1]
        sides = []
        for x, y, w, h in result.boxes.xywh.tolist():
            sides.append("left" if x < width / 3 else "right" if x > width * 2 / 3 else "center")
        text = json.dumps({"count": len(sides), "where": sorted(sides)})
        self.pub.publish(String(data=text))
        if text != self.last:            # only print when something changes
            self.get_logger().info(text)
            self.last = text
        cv2.imshow("D.U.M.E. sees", result.plot())
        cv2.waitKey(1)

rclpy.init()
node = PeopleNode()
try:
    rclpy.spin(node)
except KeyboardInterrupt:
    pass
finally:
    node.cam.release()
    cv2.destroyAllWindows()
