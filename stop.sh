#!/bin/bash

echo "======================================="
echo "   	SYSTEM SHUTDOWN"
echo "======================================="

# Kill tmux session

tmux kill-session -t tracker 2>/dev/null

# Kill processes

pkill -f detection.py 2>/dev/null
pkill -f stream_server.py 2>/dev/null
pkill -f "/main" 2>/dev/null

sleep 2

# Remove stale shared memory if still present

rm -f /dev/shm/yolo_shared_mem 2>/dev/null
rm -f /dev/shm/yolo_frame_shm 2>/dev/null

echo ""
echo "All tracking processes stopped."
echo "Shared memory cleaned."
echo "System ready for restart."
