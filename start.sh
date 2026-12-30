#!/bin/bash
# close any old copies first, because only one can use each camera
pkill -9 -f people_node.py
pkill -9 -f back_node.py
pkill -9 -f voice_node.py
pkill -9 -f freenect-glview
sleep 2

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
trap 'kill $VOICE $BACK 2>/dev/null; pkill -9 -f voice_node.py; pkill -9 -f back_node.py' EXIT

keep_running people_node.py
