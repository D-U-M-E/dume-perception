#!/bin/bash
# close any old copies first, because only one can use each camera
for old in $(pgrep -f "bash .*start\.sh"); do
  [ "$old" != "$$" ] && kill -9 "$old" 2>/dev/null
done
# ask nicely first, so the Kinect gets closed properly
pkill -INT -f "python (people|back|voice)_node.py"
sleep 3
pkill -9 -f "python (people|back|voice)_node.py"
pkill -9 -f freenect-glview
sleep 1

source /opt/ros/lyrical/setup.bash
source ~/dume-env/bin/activate
cd ~/dume-perception

# if a program crashes, start it again
keep_running() {
  until python "$1"; do
    echo "$1 crashed. Starting it again..."
    sleep 1
  done
}

keep_running voice_node.py &
VOICE=$!
keep_running back_node.py &
BACK=$!
trap 'kill $VOICE $BACK 2>/dev/null; pkill -9 -f "python (voice|back)_node.py"' EXIT

keep_running people_node.py
