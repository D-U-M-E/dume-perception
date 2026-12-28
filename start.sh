#!/bin/bash
source /opt/ros/lyrical/setup.bash
source ~/dume-env/bin/activate
cd ~/dume-perception

python voice_node.py &
VOICE=$!
trap 'kill $VOICE 2>/dev/null' EXIT

python people_node.py
