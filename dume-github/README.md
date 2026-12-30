# D.U.M.E. perception

The eyes and ears of D.U.M.E., a power wheelchair we're turning into a self-driving robot.
This part finds people and objects, works out where they are, and understands spoken orders.
It sends everything to the rest of the robot through ROS 2.

![Demo: finding people, spotting objects and hearing orders](media/demo.gif)

*Left: what the camera sees. Right: the Kinect's distance map, where red is close and blue is far.
[Watch the video version](media/demo.mp4).*

## What it does

- **Finds people** and gives their angle and distance, like "20 degrees left, 2.1 m"
- **Finds objects:** big ones like chairs, couches and tables at any distance it can see them, and small ones like cans, bottles and shoes up to about 4 m
- **Watches behind too**, with a second camera on the back of the chair
- **Hears orders** that start with "Hey Dummy", like "Hey Dummy, go to the kitchen"
- **Recovers by itself** if the microphone or camera is unplugged

## See it working

### In front

![The front camera finding a couch, a cat, a backpack, a bottle and two cans, next to the distance map](media/sees-front.jpg)

*A couch, a cat, a backpack, a bottle and two cans, all found at once. The number beside each name is how sure it is, out of 1.
The bottle is about 1.4 m away and the far can is about 2.4 m away.*

### Behind

![The back camera finding two people, with an angle for each](media/sees-behind.jpg)

*The back camera finds both people and gives each one a number and an angle. It can't measure distance, so it shows "? m".*

### Everything at once

![Both camera windows open, with the ROS 2 messages in the terminal below](media/full-screen.jpg)

*Both cameras and the microphone running together, with their messages in the terminal.
This picture is put together from three screenshots taken about a minute apart, so the numbers in the terminal don't match the camera views exactly.*

### People and distance

![Two people with their angle and distance](media/screenshot.jpg)

## The robot

| Where it started | The base | The wiring |
|---|---|---|
| ![The power wheelchair](media/wheelchair.jpg) | ![The wheelchair base with a laptop on top](media/base.jpg) | ![An Arduino wired to the joystick](media/wiring.jpg) |

## What it sends

| Topic | Example |
|---|---|
| `/people` | `{"time": 1798585167.138, "count": 1, "ids": [3], "confidence": [0.91], "where": ["20 degrees left"], "degrees": [20], "meters": [2.1]}` |
| `/objects` | `{"time": 1798585167.138, "objects": [{"name": "can", "confidence": 0.52, "degrees": -12, "meters": 2.4, "about": false, "age": 0.8}]}` |
| `/voice_command` | `{"time": 1798585174.7, "action": "go", "place": "kitchen", "text": "go to the kitchen", "confidence": 0.88}` |
| `/camera/image_raw` | The plain camera picture, 640x480, about 10 a second. For another computer, use `/camera/image_raw/compressed` |
| `/back/people`, `/back/objects`, `/back/camera/image_raw` | The same things from the camera on the back. Straight behind is 180 degrees, `meters` is always `null`, and `ids` start at 1001 |

Every message is a `std_msgs/String` with JSON inside, except the camera pictures.

- **`degrees`:** plus is left, minus is right, from the robot's point of view.
- **`meters`:** `null` means it couldn't measure. The person may be **too close**, so never treat it as "nobody there".
- **`about`:** `true` means the distance is a rough guess, because the Kinect couldn't measure the thing itself.
- **`age`:** how many seconds ago it was last seen. Trust low numbers more, especially while turning.
- **`action`:** `go`, `follow`, `come`, `turn around` or `unknown`. `unknown` means someone spoke to the robot, but it wasn't one of these orders.
- **No messages** means something is wrong, so the robot should stay still.

## Set it up

You need Ubuntu 26.04, ROS 2 Lyrical, an Xbox 360 Kinect with its power adapter, and a microphone.
Without a Kinect, it uses a webcam and can't measure distance.

```bash
sudo apt install -y libfreenect-bin libfreenect-dev portaudio19-dev python3-venv
git clone https://github.com/D-U-M-E/dume-perception.git ~/dume-perception
python3 -m venv --system-site-packages ~/dume-env
source ~/dume-env/bin/activate
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
pip install ultralytics openvino faster-whisper sounddevice
```

Unplug the Kinect's USB and plug it back in after installing.

Plug the Kinect and the Logitech C270 into USB ports with different Bus numbers (check with `lsusb`), or the C270's camera won't start.

## Run it

```bash
~/dume-perception/start.sh
```

The first start downloads the models, so it takes longer. Press Ctrl + C to stop.

To see the messages, open a second terminal:

```bash
source /opt/ros/lyrical/setup.bash
ros2 topic echo /people
```

## Files

| File | What it does |
|---|---|
| `start.sh` | Starts everything |
| `people_node.py` | People, objects, angles and distances (YOLO26 and the Kinect) |
| `extras_worker.py` | Looks for small and far things, like cans and shoes. `people_node.py` starts it |
| `back_node.py` | The same, for the camera on the back of the chair |
| `voice_node.py` | "Hey Dummy" and orders (Whisper) |

## Not done yet

- It doesn't drive the wheelchair. Something still has to turn these messages into movement.
- Rooms need to be saved on a map before "go to the kitchen" can work.
- Orders take about 2 to 3 seconds to go out.
- The camera only sees about 31 degrees to each side.
- YOLO makes mistakes, like calling a backpack a dog.

## Safety

This code must never be the only thing keeping people safe. There is no voice stop.
The robot needs a physical stop button that cuts power to the motors.
