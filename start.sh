#!/bin/bash
# Starts the cameras and the voice. Press Ctrl + C to stop everything.
# Works from any folder. If yours are somewhere else: DUME_ENV=~/my-env ROS_SETUP=/opt/ros/x/setup.bash ./start.sh
here=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
env="${DUME_ENV:-$HOME/dume-env}"
ros="${ROS_SETUP:-/opt/ros/lyrical/setup.bash}"
nodes=(voice_node.py back_node.py people_node.py)
[ -r "$ros" ] || { echo "Can't find ROS 2 at $ros. Set ROS_SETUP."; exit 1; }
[ -r "$env/bin/activate" ] || { echo "Can't find the Python environment at $env. Set DUME_ENV."; exit 1; }
cd "$here" || exit 1

# close old copies first, because only one program can use each camera.
# only ones started from THIS folder count, so nothing else gets closed by accident
ours() {
  for pid in $(pgrep -u "$UID" -f "(start\.sh|_node\.py|freenect-glview)"); do
    [ "$pid" = "$$" ] || [ "$pid" = "$BASHPID" ] && continue
    [ "$(readlink "/proc/$pid/cwd" 2>/dev/null)" = "$here" ] || continue
    line=$(cat "/proc/$pid/cmdline" 2>/dev/null | tr '\0' ' ')
    case "$line" in
      *python*people_node.py*|*python*back_node.py*|*python*voice_node.py*|*freenect-glview*) echo "$pid" ;;
      *bash*/start.sh*|*"bash start.sh"*) [ "$1" = all ] && [ "$(ps -o ppid= -p "$pid" | tr -d ' ')" != "$$" ] && echo "$pid" ;;
    esac
  done
}
old=$(ours all)
if [ -n "$old" ]; then
  echo "Closing the copy that was already running..."
  kill -TERM $old 2>/dev/null
  for _ in 1 2 3 4 5 6; do sleep 0.5; [ -z "$(ours all)" ] && break; done
  left=$(ours all); [ -n "$left" ] && kill -KILL $left 2>/dev/null
  sleep 1
fi

source "$ros"
source "$env/bin/activate"

# if a program crashes, start it again. If it keeps crashing, wait longer and longer
keep_running() {
  child=
  # TERM, not INT: programs started in the background ignore INT. ROS closes the camera properly on TERM
  trap '[ -n "$child" ] && kill -TERM "$child" 2>/dev/null; wait "$child" 2>/dev/null; exit 0' TERM INT
  wait_for=1
  while true; do
    began=$SECONDS
    python "$1" & child=$!
    wait "$child" && return
    [ $((SECONDS - began)) -gt 60 ] && wait_for=1
    echo "$1 crashed. Starting it again in $wait_for s..."
    sleep "$wait_for" & child=$!
    wait "$child"
    wait_for=$((wait_for < 16 ? wait_for * 2 : 30))
  done
}

children=()
stop() {
  trap '' INT TERM
  kill -TERM "${children[@]}" 2>/dev/null
  for _ in 1 2 3 4 5 6 7 8; do sleep 0.5; [ -z "$(ours)" ] && break; done
  left=$(ours); [ -n "$left" ] && kill -KILL $left 2>/dev/null
  wait 2>/dev/null
}
trap stop EXIT
trap 'exit 130' INT
trap 'exit 143' TERM
for node in "${nodes[@]}"; do keep_running "$node" & children+=("$!"); done
wait
