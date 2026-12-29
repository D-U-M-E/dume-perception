#!/bin/bash
# close any old copies first, because only one can use the Kinect
pkill -9 -f people_node.py
pkill -9 -f voice_node.py
pkill -9 -f freenect-glview
sleep 2

source /opt/ros/lyrical/setup.bash
source ~/dume-env/bin/activate
cd ~/dume-perception

# if the voice program crashes, start it again
(
  until python voice_node.py; do
    echo "The voice program crashed. Starting it again..."
    sleep 1
  done
) &
VOICE=$!
trap 'kill $VOICE 2>/dev/null; pkill -9 -f voice_node.py' EXIT

python people_node.py
