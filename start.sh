#!/bin/bash

PROJECT="$HOME/Desktop/prod"
VENV="$PROJECT/venv/bin/activate"

tmux kill-session -t prod 2>/dev/null

tmux new-session -d -s prod

# Pane 1
tmux send-keys -t prod:0 "
cd $PROJECT
source $VENV
python3 detection/ssh_detection.py
" C-m

# Pane 2
tmux split-window -h -t prod

tmux send-keys -t prod:0.1 "
cd $PROJECT
sleep 10
source $VENV
python3 streaming/new_stream_server.py
" C-m

# Pane 3
tmux split-window -v -t prod:0.1

tmux send-keys -t prod:0.2 "
cd $PROJECT
sleep 25
sudo ./main
" C-m


tmux select-layout tiled

tmux attach -t prod



