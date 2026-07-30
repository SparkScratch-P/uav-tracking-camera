#!/bin/bash
# ============================================================
#  SIMULATION START SCRIPT — Jetson Side
#  Project: Prodyumna / IIT-H Drone Project
#  Run this on Jetson when PC has PX4 SITL + Gazebo running
# ============================================================

PROJECT_DIR="$HOME/Desktop/Prodyumna"

echo "========================================"
echo "  DRONE SIMULATION — Jetson Startup"
echo "  Project: $PROJECT_DIR"
echo "========================================"

# ── Auto-detect Jetson IP ────────────────────────────────────
echo ""
echo "[NET] Detecting Jetson IP..."
JETSON_IP=$(hostname -I | awk '{print $1}')
if [ -z "$JETSON_IP" ]; then
    echo "      ERROR: No network connection found."
    echo "      Connect to WiFi or PC hotspot and try again."
    exit 1
fi
echo "      Jetson IP : $JETSON_IP"

# ── Extract Jetson subnet ────────────────────────────────────
JETSON_SUBNET=$(echo "$JETSON_IP" | cut -d'.' -f1-3)

# ── Ask user: scan or manual ─────────────────────────────────
echo ""
echo "[NET] How do you want to find the PC IP?"
echo "      1) Auto-scan subnet $JETSON_SUBNET.x (takes 10-15 seconds)"
echo "      2) Enter PC IP manually"
echo ""
read -p "      Choose (1 or 2): " IP_CHOICE

PC_IP=""

if [ "$IP_CHOICE" = "1" ]; then
    echo ""
    echo "      Scanning subnet $JETSON_SUBNET.x ..."
    for i in $(seq 1 254); do
        CANDIDATE="$JETSON_SUBNET.$i"
        if [ "$CANDIDATE" = "$JETSON_IP" ]; then
            continue
        fi
        if ping -c 1 -W 1 -q "$CANDIDATE" > /dev/null 2>&1; then
            PC_IP="$CANDIDATE"
            break
        fi
    done

    if [ -z "$PC_IP" ]; then
        echo "      WARNING: Auto-scan found no PC."
        echo "      Falling back to manual entry."
        read -p "      PC IP: " PC_IP
    else
        echo "      ✓  Found PC at: $PC_IP"
    fi

elif [ "$IP_CHOICE" = "2" ]; then
    read -p "      Enter PC IP: " PC_IP
    echo "      PC IP set to: $PC_IP"

else
    echo "      Invalid choice. Enter PC IP manually:"
    read -p "      PC IP: " PC_IP
fi

echo "      PC IP     : $PC_IP"

# ── Subnet check ─────────────────────────────────────────────
PC_SUBNET=$(echo "$PC_IP" | cut -d'.' -f1-3)
echo ""
if [ "$JETSON_SUBNET" != "$PC_SUBNET" ]; then
    echo "========================================"
    echo "  ⚠  WARNING: DIFFERENT SUBNETS DETECTED"
    echo "     Jetson : $JETSON_IP ($JETSON_SUBNET.x)"
    echo "     PC     : $PC_IP ($PC_SUBNET.x)"
    echo ""
    echo "  They may be on different networks."
    echo "  MAVLink might NOT reach the Jetson."
    echo ""
    echo "  FIX OPTIONS:"
    echo "  1. Enable Windows Mobile Hotspot on PC"
    echo "     and connect Jetson WiFi to it."
    echo "  2. Connect both to the same phone hotspot."
    echo "========================================"
    echo ""
    read -p "  Continue anyway? (y/N): " CONT
    if [ "$CONT" != "y" ] && [ "$CONT" != "Y" ]; then
        echo "  Exiting. Fix network and try again."
        exit 1
    fi
else
    echo "  ✓  Both on same subnet ($JETSON_SUBNET.x) — network OK"
fi

# ── Ping check ───────────────────────────────────────────────
echo ""
echo "[NET] Pinging PC at $PC_IP ..."
if ping -c 2 -W 2 -q "$PC_IP" > /dev/null 2>&1; then
    echo "      ✓  PC reachable"
else
    echo "      ✗  PC not reachable at $PC_IP"
    echo "      Check: is PC connected to same network?"
    read -p "  Continue anyway? (y/N): " CONT
    if [ "$CONT" != "y" ] && [ "$CONT" != "Y" ]; then
        exit 1
    fi
fi

# ── Step 1: Kill any leftover processes ──────────────────────
echo ""
echo "[1/6] Cleaning up old processes..."
pkill -f mavproxy    2>/dev/null
pkill -f socat       2>/dev/null
pkill -f main_sim    2>/dev/null
pkill -f detection   2>/dev/null
sleep 1
echo "      Done."

# ── Step 2: Start socat virtual serial pair ──────────────────
echo ""
echo "[2/6] Starting virtual serial pair (socat)..."
socat -d -d pty,raw,echo=0 pty,raw,echo=0 > /tmp/socat_output.txt 2>&1 &
SOCAT_PID=$!
sleep 2

PTS1=$(grep "PTY is" /tmp/socat_output.txt | head -1 | awk '{print $NF}' | sed 's|/dev/pts/||')
PTS2=$(grep "PTY is" /tmp/socat_output.txt | tail -1 | awk '{print $NF}' | sed 's|/dev/pts/||')

if [ -z "$PTS1" ] || [ -z "$PTS2" ]; then
    echo "      ERROR: socat failed."
    echo "      Run: sudo apt install socat"
    exit 1
fi
echo "      Virtual serial: /dev/pts/$PTS1 <-> /dev/pts/$PTS2"

# ── Step 3: Symlink at exact path main.c expects ─────────────
echo ""
echo "[3/6] Creating symlink for main.c..."
sudo mkdir -p /dev/serial/by-id/
sudo ln -sf /dev/pts/$PTS2 \
    "/dev/serial/by-id/usb-ArduPilot_PH4-mini_3E003A000550564241343220-if00"
echo "      Symlink → /dev/pts/$PTS2"

# ── Step 4: Start mavproxy bridge ────────────────────────────
echo ""
echo "[4/6] Starting MAVLink bridge..."
mavproxy.py --master=udp:0.0.0.0:14550 \
    --out=/dev/pts/$PTS1 \
    --non-interactive > /tmp/mavproxy.log 2>&1 &
MAV_PID=$!
sleep 3

if ! kill -0 $MAV_PID 2>/dev/null; then
    echo "      ERROR: mavproxy failed."
    echo "      Run: export PATH=\$PATH:~/.local/bin"
    cat /tmp/mavproxy.log
    exit 1
fi
echo "      MAVLink bridge running (PID $MAV_PID)"

# ── Step 5: Compile if needed ────────────────────────────────
echo ""
echo "[5/6] Checking main_sim binary..."
if [ ! -f "$PROJECT_DIR/main_sim" ] || \
   [ "$PROJECT_DIR/main.c" -nt "$PROJECT_DIR/main_sim" ]; then
    echo "      Recompiling main.c..."
    cd "$PROJECT_DIR"
    gcc main.c -o main_sim -lm -lpthread -I./test_c/c_library_v2
    if [ $? -ne 0 ]; then
        echo "      ERROR: Compilation failed."
        exit 1
    fi
    echo "      Compiled OK."
else
    echo "      main_sim is up to date. Skipping recompilation."
fi

# ── Step 6: Launch detection first, then main_sim ────────────
echo ""
echo "[6/6] Launching programs..."
echo ""
echo "      Starting detection.py first..."
echo "      Waiting 8 seconds for shared memory to initialize..."

gnome-terminal \
    --tab --title="detection" \
        -- bash -c "
            cd $PROJECT_DIR
            echo '=== detection.py starting ==='
            source venv/bin/activate
            python3 detection/detection.py
            exec bash
        " 2>/dev/null

GNOME_OK=$?

sleep 30

echo "      Starting main_sim..."

if [ $GNOME_OK -eq 0 ]; then
    gnome-terminal \
        --tab --title="main_sim" \
            -- bash -c "
                cd $PROJECT_DIR
                echo '=== main_sim starting ==='
                ./main_sim
                exec bash
            " 2>/dev/null
else
    # Fallback if no gnome-terminal
    echo ""
    echo "  Could not open GUI terminals automatically."
    echo "  Run these manually in separate terminals:"
    echo ""
    echo "  Terminal 1 (detection — run this FIRST):"
    echo "    cd $PROJECT_DIR && source venv/bin/activate && python3 detection/detection.py"
    echo ""
    echo "  Terminal 2 (main — run 8 seconds AFTER detection):"
    echo "    cd $PROJECT_DIR && ./main_sim"
fi

# ── Print PC-side instructions ───────────────────────────────
echo ""
echo "========================================"
echo "  SETUP COMPLETE"
echo ""
echo "  Jetson IP : $JETSON_IP"
echo ""
echo "  NOW ON YOUR PC (WSL):"
echo ""
echo "  Pane 1:"
echo "    cd ~/PX4-Autopilot && make px4_sitl gz_x500"
echo ""
echo "  Pane 2 (after pxh> appears):"
echo "    mavproxy.py --master=udp:127.0.0.1:14550 --out=udp:$JETSON_IP:14550"
echo ""
echo "  pxh> prompt:"
echo "    commander takeoff"
echo "========================================"
echo ""
echo "  To stop everything: ./stop.sh"
echo ""
