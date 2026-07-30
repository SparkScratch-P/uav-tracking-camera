import cv2
import numpy as np
import time
import math
from collections import deque
from ultralytics import YOLO

# ─────────────────────────────────────────────
#  CONFIG
# ─────────────────────────────────────────────
MODEL_PATH   = "/home/jetson/Desktop/Prodyumna/runs/obb/train/weights/best.pt"
VIDEO_SRC    = "/dev/video0"
IMGSZ        = 640
CONF         = 0.25
LOCK_FRAMES  = 15        # frames needed to go "locked"
TRAIL_LEN    = 20        # centre-trail history
HUD_GREEN    = (0,   255,  70)
HUD_YELLOW   = (0,   220, 255)
HUD_RED      = (30,   30, 255)
HUD_CYAN     = (255, 220,   0)   # BGR cyan
HUD_DIM      = (0,   160,  40)
FONT         = cv2.FONT_HERSHEY_SIMPLEX

# ─────────────────────────────────────────────
#  HELPERS
# ─────────────────────────────────────────────

def obb_centre(pts):
    """Mean of 4 corners – correct for any rotation."""
    return pts.mean(axis=0).astype(float)


def obb_angle_deg(pts):
    """
    Angle of the OBB long axis. Always uses the LONGER of the two
    adjacent sides so angle is consistent with hw/hh.
    pts: (4,2) float array, YOLO order [p0,p1,p2,p3].
    """
    s01 = np.linalg.norm(pts[1] - pts[0])
    s12 = np.linalg.norm(pts[2] - pts[1])
    if s01 >= s12:
        dx, dy = pts[1][0] - pts[0][0], pts[1][1] - pts[0][1]
    else:
        dx, dy = pts[2][0] - pts[1][0], pts[2][1] - pts[1][1]
    return math.degrees(math.atan2(dy, dx))


def obb_hw_hh(pts):
    """Returns (hw, hh) where hw >= hh, half-lengths of long/short axes."""
    s01 = np.linalg.norm(pts[1] - pts[0])
    s12 = np.linalg.norm(pts[2] - pts[1])
    return max(s01, s12) * 0.5, min(s01, s12) * 0.5


def draw_obb_brackets(img, pts, pad, color, thick=2, gap=0.30):
    """
    Draw military corner-bracket reticle DIRECTLY from the 4 OBB corner
    points.  No angle reconstruction – works in every quadrant.

    For each corner i, we walk gap-fraction along both adjacent edges
    and draw two lines meeting at that corner (L-bracket shape).

    pts : (4,2) float/int array in YOLO order (consecutive = adjacent).
    pad : outward expansion in pixels along each edge normal direction.
    gap : fraction of each side shown as bracket arm (0..1).
    """
    pts = pts.astype(float)

    # Optionally expand outward by 'pad' pixels
    cx, cy = pts.mean(axis=0)
    if pad > 0:
        expanded = []
        for p in pts:
            d = p - np.array([cx, cy])
            n = np.linalg.norm(d)
            expanded.append(p + d / (n + 1e-6) * pad)
        pts = np.array(expanded)

    n = len(pts)  # always 4
    for i in range(n):
        corner = pts[i]
        prev_c = pts[(i - 1) % n]
        next_c = pts[(i + 1) % n]

        # Unit vectors along both edges leaving this corner
        to_prev = prev_c - corner
        to_next = next_c - corner
        len_prev = np.linalg.norm(to_prev) + 1e-6
        len_next = np.linalg.norm(to_next) + 1e-6

        arm_prev = corner + to_prev / len_prev * (len_prev * gap)
        arm_next = corner + to_next / len_next * (len_next * gap)

        c  = tuple(corner.astype(int))
        ap = tuple(arm_prev.astype(int))
        an = tuple(arm_next.astype(int))

        cv2.line(img, ap, c,  color, thick, cv2.LINE_AA)
        cv2.line(img, c,  an, color, thick, cv2.LINE_AA)


def draw_crosshair(img, cx, cy, size, color, thick=1):
    """Small + crosshair."""
    cx, cy = int(cx), int(cy)
    cv2.line(img, (cx-size, cy), (cx+size, cy), color, thick, cv2.LINE_AA)
    cv2.line(img, (cx, cy-size), (cx, cy+size), color, thick, cv2.LINE_AA)


def draw_lead_predictor(img, cx, cy, vx, vy, color, scale=8):
    """Draw + at predicted next position."""
    px, py = int(cx + vx * scale), int(cy + vy * scale)
    draw_crosshair(img, px, py, 6, color, 1)
    cv2.line(img, (int(cx), int(cy)), (px, py), color, 1, cv2.LINE_AA)


def draw_los(img, scx, scy, tx, ty, color):
    """Line-of-sight vector from screen centre to target."""
    cv2.line(img, (scx, scy), (int(tx), int(ty)), color, 1, cv2.LINE_AA)
    # Small diamond at screen centre
    d = 5
    pts = np.array([(scx, scy-d),(scx+d, scy),(scx, scy+d),(scx-d, scy)], np.int32)
    cv2.polylines(img, [pts], True, color, 1, cv2.LINE_AA)


def draw_angular_velocity_arc(img, cx, cy, radius, angle_deg, omega, color):
    """Tiny arc around target showing angular velocity direction."""
    if abs(omega) < 0.3:
        return
    start = int(angle_deg - 30) % 360
    end   = int(angle_deg + 30) % 360
    sweep = int(np.clip(abs(omega) * 5, 5, 60))
    if omega > 0:
        cv2.ellipse(img, (int(cx), int(cy)), (int(radius), int(radius)),
                    0, angle_deg, angle_deg + sweep, color, 1, cv2.LINE_AA)
    else:
        cv2.ellipse(img, (int(cx), int(cy)), (int(radius), int(radius)),
                    0, angle_deg - sweep, angle_deg, color, 1, cv2.LINE_AA)


def draw_compass_tape(img, w, heading_deg):
    """Compass heading tape at top of frame."""
    tape_h = 28
    cv2.rectangle(img, (0, 0), (w, tape_h), (0, 0, 0), -1)
    cv2.rectangle(img, (0, 0), (w, tape_h), HUD_DIM, 1)
    step = 10          # degrees per tick
    px_per_deg = w / 90.0
    for d in range(-90, 91, step):
        hd = int(heading_deg + d) % 360
        x  = int(w // 2 + d * px_per_deg)
        if x < 5 or x > w - 5:
            continue
        tick_h = 8 if hd % 30 == 0 else 4
        cv2.line(img, (x, tape_h - tick_h), (x, tape_h - 1), HUD_DIM, 1)
        if hd % 30 == 0:
            label = f"{hd:03d}"
            lw, _ = cv2.getTextSize(label, FONT, 0.35, 1)[0], None
            cv2.putText(img, label, (x - lw[0]//2, tape_h - 10),
                        FONT, 0.35, HUD_GREEN, 1, cv2.LINE_AA)
    # Centre triangle
    cx2 = w // 2
    tri = np.array([(cx2-5, tape_h),(cx2+5, tape_h),(cx2, tape_h-8)], np.int32)
    cv2.fillPoly(img, [tri], HUD_GREEN)


def draw_artificial_horizon(img, w, h, roll_deg=0.0, pitch_deg=0.0):
    """Artificial horizon bar across centre."""
    mid_y = h // 2
    bar_len = w // 5
    rad = math.radians(roll_deg)
    dx = int(bar_len * math.cos(rad))
    dy = int(bar_len * math.sin(rad))
    # Left arm
    cv2.line(img, (w//2 - bar_len - 30, mid_y),
                  (w//2 - 30, mid_y), HUD_DIM, 1, cv2.LINE_AA)
    # Right arm
    cv2.line(img, (w//2 + 30, mid_y),
                  (w//2 + bar_len + 30, mid_y), HUD_DIM, 1, cv2.LINE_AA)
    # Centre mark
    cv2.rectangle(img, (w//2 - 3, mid_y - 3), (w//2 + 3, mid_y + 3), HUD_DIM, 1)


def draw_scan_animation(img, w, h, t):
    """Animated scan lines when no target found."""
    y = int((math.sin(t * 1.5) * 0.5 + 0.5) * h)
    cv2.line(img, (0, y), (w, y), (0, 80, 0), 1, cv2.LINE_AA)
    # Corner brackets (fixed, screen)
    size = 30
    for px, py in [(0,0),(w,0),(0,h),(w,h)]:
        sx = 1 if px == 0 else -1
        sy = 1 if py == 0 else -1
        cv2.line(img, (px, py), (px + sx*size, py), HUD_DIM, 1)
        cv2.line(img, (px, py), (px, py + sy*size), HUD_DIM, 1)
    cv2.putText(img, "SCANNING...", (w//2 - 60, h//2),
                FONT, 0.55, HUD_DIM, 1, cv2.LINE_AA)


def draw_hud_overlay(img, w, h, fps, t):
    """Static HUD chrome: borders, FPS, timestamps."""
    # Thin frame
    cv2.rectangle(img, (0, 0), (w-1, h-1), HUD_DIM, 1)
    # FPS (top-right)
    cv2.putText(img, f"FPS {fps:05.1f}", (w - 110, 22),
                FONT, 0.45, HUD_GREEN, 1, cv2.LINE_AA)
    # Mode text (bottom-left)
    cv2.putText(img, "MODE: EO/IR  TRACK", (8, h - 10),
                FONT, 0.38, HUD_DIM, 1, cv2.LINE_AA)
    # Timestamp (bottom-right)
    ts = time.strftime("%H:%M:%S")
    cv2.putText(img, ts, (w - 75, h - 10),
                FONT, 0.38, HUD_DIM, 1, cv2.LINE_AA)
    # Blinking REC dot
    if int(t * 2) % 2 == 0:
        cv2.circle(img, (w - 130, h - 14), 4, HUD_RED, -1)
        cv2.putText(img, "REC", (w - 124, h - 9),
                    FONT, 0.35, HUD_RED, 1, cv2.LINE_AA)


# ─────────────────────────────────────────────
#  MAIN
# ─────────────────────────────────────────────

def main():
    model = YOLO(MODEL_PATH)
    print("Classes:", model.names)
    try:
        model.model.half()
        print("FP16 enabled")
    except Exception:
        print("FP16 not available")

    cap = cv2.VideoCapture(VIDEO_SRC, cv2.CAP_V4L2)
    cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*'MJPG'))
    cap.set(cv2.CAP_PROP_FRAME_WIDTH,  640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
    cap.set(cv2.CAP_PROP_FPS, 30)
    if not cap.isOpened():
        print("Could not open webcam")
        return

    W, H = 640, 480
    SCX, SCY = W // 2, H // 2

    # Per-target state  { id : { lock_count, trail, prev_cx, prev_cy, prev_angle } }
    target_state = {}
    prev_time = time.time()
    sim_heading = 0.0   # simulated heading for compass tape demo

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        results = model(frame, imgsz=IMGSZ, conf=CONF, verbose=False, device=0)
        result  = results[0]
        annotated = frame.copy()

        now = time.time()
        dt  = max(now - prev_time, 1e-6)
        fps = 1.0 / dt
        prev_time = now
        t = now  # wall-clock for animations

        sim_heading = (sim_heading + 0.05) % 360  # demo drift

        # ── static HUD chrome ──
        draw_artificial_horizon(annotated, W, H)
        draw_compass_tape(annotated, W, sim_heading)
        draw_hud_overlay(annotated, W, H, fps, t)

        # ── centre-screen reticle ──
        cv2.circle(annotated, (SCX, SCY), 3, HUD_DIM, 1, cv2.LINE_AA)

        detected_ids = set()

        if result.obb is not None and len(result.obb) > 0:
            pts_all  = result.obb.xyxyxyxy.cpu().numpy()
            cls_all  = result.obb.cls.cpu().numpy().astype(int)
            conf_all = result.obb.conf.cpu().numpy()

            for i, (pts, cls_id, conf) in enumerate(zip(pts_all, cls_all, conf_all)):
                pts = pts.reshape(4, 2)

                # ── geometry ──
                cx, cy    = obb_centre(pts)
                angle_deg = obb_angle_deg(pts)
                hw, hh    = obb_hw_hh(pts)

                # pixel range from screen centre
                range_px = math.hypot(cx - SCX, cy - SCY)

                tid = i  # simple per-frame ID (no tracker; swap with SORT if desired)
                detected_ids.add(tid)

                # ── per-target state ──
                if tid not in target_state:
                    target_state[tid] = {
                        "lock": 0,
                        "trail": deque(maxlen=TRAIL_LEN),
                        "prev_cx": cx, "prev_cy": cy,
                        "prev_angle": angle_deg,
                    }
                st = target_state[tid]
                st["lock"] += 1

                vx = (cx - st["prev_cx"]) / dt
                vy = (cy - st["prev_cy"]) / dt
                omega = (angle_deg - st["prev_angle"]) / dt   # deg/s
                st["trail"].append((int(cx), int(cy)))
                st["prev_cx"], st["prev_cy"] = cx, cy
                st["prev_angle"] = angle_deg

                # ── lock colour ──
                lock_ratio = min(st["lock"] / LOCK_FRAMES, 1.0)
                if lock_ratio < 0.5:
                    color = HUD_GREEN
                elif lock_ratio < 1.0:
                    color = HUD_YELLOW
                else:
                    color = HUD_RED

                # ── 1. LOS vector ──
                draw_los(annotated, SCX, SCY, cx, cy, HUD_DIM)

                # ── 2. centre trail ──
                trail = list(st["trail"])
                for k in range(1, len(trail)):
                    alpha = k / len(trail)
                    c = tuple(int(v * alpha) for v in HUD_DIM)
                    cv2.line(annotated, trail[k-1], trail[k], c, 1, cv2.LINE_AA)

                # ── 3. bracket reticle – drawn directly from OBB corners ──
                pad = 6
                draw_obb_brackets(annotated, pts, pad, color, thick=2, gap=0.30)

                # ── 4. raw OBB outline (dim) ──
                cv2.polylines(annotated, [pts.astype(int)],
                              True, HUD_DIM, 1, cv2.LINE_AA)

                # ── 5. centre dot ──
                cv2.circle(annotated, (int(cx), int(cy)), 3, color, -1, cv2.LINE_AA)

                # ── 6. lead predictor ──
                draw_lead_predictor(annotated, cx, cy, vx, vy, HUD_CYAN, scale=0.05)

                # ── 7. angular velocity arc ──
                draw_angular_velocity_arc(annotated, cx, cy,
                                          max(hw, hh) + 16,
                                          angle_deg, omega, HUD_CYAN)

                # ── 8. HUD text labels ──
                label_y = int(cy - hh - pad - 6)

                # Target ID
                cv2.putText(annotated, f"TGT-{tid:02d}",
                            (int(cx) - 24, label_y - 14),
                            FONT, 0.42, color, 1, cv2.LINE_AA)

                # Class + confidence
                cv2.putText(annotated,
                            f"{model.names[cls_id].upper()}  {conf:.2f}",
                            (int(cx) - 30, label_y),
                            FONT, 0.42, color, 1, cv2.LINE_AA)

                # Range
                cv2.putText(annotated, f"RNG {range_px:.0f}px",
                            (int(cx) - 26, label_y + 14),
                            FONT, 0.38, HUD_DIM, 1, cv2.LINE_AA)

                # Angle indicator
                cv2.putText(annotated, f"{angle_deg:+.1f}°",
                            (int(cx) - 18, label_y + 26),
                            FONT, 0.35, HUD_DIM, 1, cv2.LINE_AA)

                # Lock status bar (right side)
                bar_x = int(cx + hw + pad + 8)
                bar_y0 = int(cy - 20)
                bar_y1 = int(cy + 20)
                filled = int((bar_y1 - bar_y0) * lock_ratio)
                cv2.rectangle(annotated, (bar_x, bar_y0), (bar_x+4, bar_y1),
                              HUD_DIM, 1)
                cv2.rectangle(annotated,
                              (bar_x, bar_y1 - filled),
                              (bar_x+4, bar_y1),
                              color, -1)
                if st["lock"] >= LOCK_FRAMES:
                    cv2.putText(annotated, "LOCK",
                                (bar_x - 2, bar_y0 - 4),
                                FONT, 0.35, HUD_RED, 1, cv2.LINE_AA)

        else:
            # No targets – scan animation
            draw_scan_animation(annotated, W, H, t)
            # Clean stale state
            target_state.clear()

        # Remove IDs not detected this frame
        for tid in list(target_state.keys()):
            if tid not in detected_ids:
                del target_state[tid]

        cv2.imshow("HUD TRACKER", annotated)
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()