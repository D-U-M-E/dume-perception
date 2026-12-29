#!/bin/bash
# close any old copies first, because only one can use the Kinect
pkill -9 -f people_node.py
pkill -9 -f voice_node.py
pkill -9 -f freenect-glview
sleep 2

source /opt/ros/lyrical/setup.bash
source ~/dume-env/bin/activate
cd ~/dume-perception

python voice_node.py &
VOICE=$!
trap 'kill $VOICE 2>/dev/null' EXIT

python people_node.py
