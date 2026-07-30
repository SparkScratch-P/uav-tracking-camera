import cv2
import numpy as np
import time
import math
from collections import deque
from scipy.optimize import linear_sum_assignment
from ultralytics import YOLO
import struct
import mmap
import posix_ipc
import os
import signal
import sys

# ─────────────────────────────────────────────
#  CONFIG
# ─────────────────────────────────────────────
MODEL_PATH   = "/home/jetson/Desktop/prod/detection/best.pt"
VIDEO_SRC    = "/dev/video0"
IMGSZ        = 640
CONF         = 0.30          # raised slightly to reduce junk detections

LOCK_FRAMES  = 6             # frames to reach LOCKED state
TRAIL_LEN    = 25
MAX_COAST    = 5             # reduced: fast target, stale tracks die quicker
COST_GATE    = 0.72          # Hungarian cost above this = reject match
DIST_GATE    = 180           # px: hard distance gate (raised for fast target)
NMS_DIST     = 40            # px: detections closer than this = same object, keep higher conf
EMA_ALPHA    = 0.20          # shape EMA – low = stable box, doesn't chase flicker

HUD_GREEN    = (0,   255,  70)
HUD_YELLOW   = (0,   220, 255)
HUD_RED      = (30,   30, 255)
HUD_CYAN     = (255, 220,   0)
HUD_DIM      = (0,   140,  35)
FONT         = cv2.FONT_HERSHEY_SIMPLEX

# ─────────────────────────────────────────────
#  SHARED MEMORY CONFIG  (must stay compatible with C reader)
# ─────────────────────────────────────────────
SHM_NAME   = "/yolo_shared_mem"
LABEL_SIZE = 20
SHM_FORMAT = "Iiiii20s"
SHM_SIZE   = struct.calcsize(SHM_FORMAT)   # 40 bytes
assert SHM_SIZE == 40, f"Unexpected SHM_SIZE {SHM_SIZE}"

FRAME_SHM_NAME     = "/yolo_frame_shm"
FRAME_JPEG_QUALITY = 70
FRAME_HEADER_SIZE  = 4                     # uint32: JPEG byte length
FRAME_SHM_CAPACITY = 512 * 1024            # 512 KB payload
FRAME_SHM_SIZE     = FRAME_HEADER_SIZE + FRAME_SHM_CAPACITY

# ─────────────────────────────────────────────
#  SHM HELPERS  (exact from detection.py)
# ─────────────────────────────────────────────

def create_shared_memory(name: str, size: int) -> mmap.mmap:
    try:
        posix_ipc.unlink_shared_memory(name)
    except posix_ipc.ExistentialError:
        pass
    shm    = posix_ipc.SharedMemory(name, posix_ipc.O_CREAT, size=size)
    mapped = mmap.mmap(shm.fd, size)
    os.close(shm.fd)
    return mapped


def write_detection(mapped_mem: mmap.mmap,
                    frame_id: int,
                    x: int, y: int, w: int, h: int,
                    label: str) -> None:
    label_bytes = label.encode("utf-8")[:LABEL_SIZE - 1].ljust(LABEL_SIZE, b'\x00')
    packed = struct.pack(SHM_FORMAT, frame_id & 0xFFFFFFFF,
                         x, y, w, h, label_bytes)
    mapped_mem.seek(0)
    mapped_mem.write(packed)


def write_no_detection(mapped_mem: mmap.mmap, frame_id: int) -> None:
    write_detection(mapped_mem, frame_id, 0, 0, 0, 0, "none")


def write_frame(frame_mem: mmap.mmap, annotated_frame) -> None:
    ok, buf = cv2.imencode(".jpg", annotated_frame,
                           [cv2.IMWRITE_JPEG_QUALITY, FRAME_JPEG_QUALITY])
    if not ok:
        return
    jpeg_bytes = buf.tobytes()
    jpeg_size  = len(jpeg_bytes)
    if jpeg_size > FRAME_SHM_CAPACITY:
        return
    frame_mem.seek(0)
    frame_mem.write(struct.pack("I", jpeg_size))
    frame_mem.write(jpeg_bytes)


# ─────────────────────────────────────────────
#  GLOBALS FOR CLEANUP
# ─────────────────────────────────────────────
_mapped_mem = None
_frame_mem  = None
_frame_id   = 0


def _cleanup(sig=None, frame=None) -> None:
    global _mapped_mem, _frame_mem, _frame_id
    print("\n[INFO] Shutting down...")
    if _mapped_mem:
        try:
            _frame_id += 1
            write_no_detection(_mapped_mem, _frame_id)
            _mapped_mem.close()
        except Exception:
            pass
    try:
        posix_ipc.unlink_shared_memory(SHM_NAME)
        print("[INFO] Telemetry SHM unlinked.")
    except posix_ipc.ExistentialError:
        pass
    if _frame_mem:
        try:
            _frame_mem.close()
        except Exception:
            pass
    try:
        posix_ipc.unlink_shared_memory(FRAME_SHM_NAME)
        print("[INFO] Frame SHM unlinked.")
    except posix_ipc.ExistentialError:
        pass
    sys.exit(0)


signal.signal(signal.SIGINT,  _cleanup)
signal.signal(signal.SIGTERM, _cleanup)

# ─────────────────────────────────────────────
#  OBB GEOMETRY
# ─────────────────────────────────────────────

def obb_geometry(pts):
    """
    Returns (cx, cy, angle_deg, hw, hh).
    angle_deg is CANONICALISED to [0, 180) — eliminates 180-degree flip ambiguity
    that causes EMA to roll the box when YOLO flips the edge direction.
    """
    s01 = np.linalg.norm(pts[1] - pts[0])
    s12 = np.linalg.norm(pts[2] - pts[1])
    if s01 >= s12:
        dx, dy = pts[1][0]-pts[0][0], pts[1][1]-pts[0][1]
        hw, hh = s01*0.5, s12*0.5
    else:
        dx, dy = pts[2][0]-pts[1][0], pts[2][1]-pts[1][1]
        hw, hh = s12*0.5, s01*0.5
    cx, cy = pts.mean(axis=0)
    angle = math.degrees(math.atan2(dy, dx)) % 180   # ← canonical [0,180)
    return float(cx), float(cy), angle, float(hw), float(hh)


def aabb_from_state(cx, cy, hw, hh):
    return np.array([cx-hw, cy-hh, cx+hw, cy+hh], dtype=float)


def aabb_from_pts(pts):
    x1,y1 = pts.min(axis=0); x2,y2 = pts.max(axis=0)
    return np.array([x1,y1,x2,y2], dtype=float)


def iou_aabb(a, b):
    ix1=max(a[0],b[0]); iy1=max(a[1],b[1])
    ix2=min(a[2],b[2]); iy2=min(a[3],b[3])
    iw=max(0,ix2-ix1); ih=max(0,iy2-iy1)
    inter=iw*ih
    if inter==0: return 0.0
    return inter/((a[2]-a[0])*(a[3]-a[1])+(b[2]-b[0])*(b[3]-b[1])-inter+1e-6)


def nms_detections(detections):
    """
    Suppress duplicate detections of the same object.
    Two detections are the same if their centres are within NMS_DIST px.
    Keep the one with higher confidence.
    """
    if len(detections) <= 1:
        return detections
    keep = []
    used = [False]*len(detections)
    # sort by conf descending
    order = sorted(range(len(detections)), key=lambda i: detections[i][2], reverse=True)
    for i in order:
        if used[i]: continue
        pts_i, cls_i, conf_i = detections[i]
        cx_i, cy_i = pts_i.mean(axis=0)
        keep.append(detections[i])
        for j in order:
            if used[j] or j==i: continue
            pts_j, _, _ = detections[j]
            cx_j, cy_j = pts_j.mean(axis=0)
            if math.hypot(cx_i-cx_j, cy_i-cy_j) < NMS_DIST:
                used[j] = True
        used[i] = True
    return keep


# ─────────────────────────────────────────────
#  KALMAN TRACK  state = [cx,cy,vx,vy,ax,ay]
# ─────────────────────────────────────────────
class KalmanTrack:
    _id_counter = 0

    def __init__(self, cx, cy, angle, hw, hh, cls_id, conf):
        KalmanTrack._id_counter += 1
        self.tid    = KalmanTrack._id_counter
        self.cls_id = cls_id
        self.conf   = conf
        self.coast  = 0
        self.lock   = 1
        self.trail  = deque(maxlen=TRAIL_LEN)
        self.angle  = angle    # canonical [0,180)
        self.hw     = hw
        self.hh     = hh

        self.kf = cv2.KalmanFilter(6, 2)
        self.kf.measurementMatrix   = np.array([[1,0,0,0,0,0],
                                                 [0,1,0,0,0,0]], dtype=np.float32)
        # Higher process noise on velocity/accel for fast targets
        self.kf.processNoiseCov     = np.diag([3, 3, 60, 60, 30, 30]).astype(np.float32)
        self.kf.measurementNoiseCov = np.diag([8, 8]).astype(np.float32)
        self.kf.errorCovPost        = np.eye(6, dtype=np.float32) * 15
        self.kf.statePost = np.array([[cx],[cy],[0],[0],[0],[0]], dtype=np.float32)

    def _F(self, dt):
        F = np.eye(6, dtype=np.float32)
        F[0,2]=dt; F[1,3]=dt
        F[0,4]=0.5*dt*dt; F[1,5]=0.5*dt*dt
        F[2,4]=dt; F[3,5]=dt
        return F

    def predict(self, dt):
        self.kf.transitionMatrix = self._F(dt)
        self.kf.predict()
        self.coast += 1
        s = self.kf.statePre.flatten()
        self.trail.append((int(np.clip(s[0],0,9999)), int(np.clip(s[1],0,9999))))

    def update(self, cx, cy, angle, hw, hh, cls_id, conf):
        self.kf.correct(np.array([[cx],[cy]], dtype=np.float32))
        a = EMA_ALPHA
        # Wrap-safe EMA on canonical [0,180) angle
        diff = angle - self.angle
        # Wrap into [-90, 90] since domain is [0,180) with period 180
        diff = (diff + 90) % 180 - 90
        self.angle  = (self.angle + a*diff) % 180
        self.hw     = a*hw  + (1-a)*self.hw
        self.hh     = a*hh  + (1-a)*self.hh
        self.cls_id = cls_id
        self.conf   = conf*0.4 + self.conf*0.6
        self.coast  = 0
        self.lock  += 1

    @property
    def pos(self):
        s = self.kf.statePost.flatten(); return s[0], s[1]

    @property
    def vel(self):
        s = self.kf.statePost.flatten(); return s[2], s[3]

    @property
    def alive(self): return self.coast <= MAX_COAST

    @property
    def coasting(self): return self.coast > 0


# ─────────────────────────────────────────────
#  TRACKER
# ─────────────────────────────────────────────
class OBBTracker:
    def __init__(self):
        self.tracks = []

    def update(self, detections, dt):
        # NMS first – kills duplicate detections of same object
        detections = nms_detections(detections)

        for t in self.tracks:
            t.predict(dt)

        if not detections:
            self.tracks = [t for t in self.tracks if t.alive]
            return self.tracks

        det_geom = [obb_geometry(d[0]) for d in detections]   # (cx,cy,ang,hw,hh)

        n_t, n_d = len(self.tracks), len(detections)
        # Cost matrix: composite distance + (1-IoU), gated by DIST_GATE
        cost = np.full((n_t, n_d), 1e9, dtype=float)
        for ti, trk in enumerate(self.tracks):
            tcx, tcy = trk.pos
            ta = aabb_from_state(tcx, tcy, trk.hw, trk.hh)
            for di, (dcx, dcy, *_) in enumerate(det_geom):
                dist = math.hypot(tcx-dcx, tcy-dcy)
                if dist > DIST_GATE: continue
                da   = aabb_from_pts(detections[di][0])
                iou  = iou_aabb(ta, da)
                # normalised: 0=perfect match, 1=worst within gate
                cost[ti, di] = (dist/DIST_GATE)*0.5 + (1.0-iou)*0.5

        row_idx, col_idx = linear_sum_assignment(cost)

        matched_trk, matched_det = set(), set()
        for ri, ci in zip(row_idx, col_idx):
            if cost[ri, ci] >= COST_GATE:
                continue
            dcx, dcy, ang, hw2, hh2 = det_geom[ci]
            self.tracks[ri].update(dcx, dcy, ang, hw2, hh2,
                                   detections[ci][1], detections[ci][2])
            matched_trk.add(ri); matched_det.add(ci)

        # Spawn new tracks for unmatched detections
        for di in range(n_d):
            if di not in matched_det:
                dcx, dcy, ang, hw2, hh2 = det_geom[di]
                self.tracks.append(
                    KalmanTrack(dcx, dcy, ang, hw2, hh2,
                                detections[di][1], detections[di][2]))

        self.tracks = [t for t in self.tracks if t.alive]
        return self.tracks


# ─────────────────────────────────────────────
#  DRAW HELPERS
# ─────────────────────────────────────────────

def draw_obb_brackets(img, cx, cy, angle_deg, hw, hh, pad, color, thick=2, gap=0.28):
    """Builds corners analytically from Kalman state → no quadrant issues."""
    rad = math.radians(angle_deg)
    ca, sa = math.cos(rad), math.sin(rad)
    hw2, hh2 = hw+pad, hh+pad
    offsets = [(-hw2,-hh2),(hw2,-hh2),(hw2,hh2),(-hw2,hh2)]
    pts = np.array([(cx+ox*ca-oy*sa, cy+ox*sa+oy*ca) for ox,oy in offsets])
    for i in range(4):
        c  = pts[i]
        pc = pts[(i-1)%4]; nc = pts[(i+1)%4]
        tp = pc-c; tn = nc-c
        lp = np.linalg.norm(tp)+1e-6; ln = np.linalg.norm(tn)+1e-6
        ap = c + tp/lp*(lp*gap); an = c + tn/ln*(ln*gap)
        cv2.line(img,tuple(ap.astype(int)),tuple(c.astype(int)),color,thick,cv2.LINE_AA)
        cv2.line(img,tuple(c.astype(int)),tuple(an.astype(int)),color,thick,cv2.LINE_AA)


def draw_crosshair(img, cx, cy, size, color, thick=1):
    if(0):print("..")
    #cx,cy=int(cx),int(cy)
    #cv2.line(img,(cx-size,cy),(cx+size,cy),color,thick,cv2.LINE_AA)
    #cv2.line(img,(cx,cy-size),(cx,cy+size),color,thick,cv2.LINE_AA)


def draw_lead_predictor(img, cx, cy, vx, vy, color, lookahead=5):
    if(0):print("..")
    #px,py = int(cx+vx*lookahead), int(cy+vy*lookahead)
    #draw_crosshair(img,px,py,7,color,1)
    #cv2.line(img,(int(cx),int(cy)),(px,py),color,1,cv2.LINE_AA)


def draw_los(img, scx, scy, tx, ty, color):
    if(0):print("..")
    #cv2.line(img,(scx,scy),(int(tx),int(ty)),color,1,cv2.LINE_AA)
    #d=5
    #cv2.polylines(img,[np.array([(scx,scy-d),(scx+d,scy),(scx,scy+d),(scx-d,scy)],np.int32)],
    #              True,color,1,cv2.LINE_AA)


def draw_angular_velocity_arc(img, cx, cy, radius, angle_deg, omega, color):
    if(0):print("..")
    #if abs(omega) < 0.5: return
    #sweep = int(np.clip(abs(omega)*4, 5, 55))
    #if omega > 0:
    #    cv2.ellipse(img,(int(cx),int(cy)),(int(radius),int(radius)),
    #                0,angle_deg,angle_deg+sweep,color,1,cv2.LINE_AA)
    #else:
    #    cv2.ellipse(img,(int(cx),int(cy)),(int(radius),int(radius)),
     #               0,angle_deg-sweep,angle_deg,color,1,cv2.LINE_AA)


def draw_compass_tape(img, w, heading_deg):
   if(0):print("..")
    #tape_h=28
    ##cv2.rectangle(img,(0,0),(w,tape_h),(0,0,0),-1)
    #cv2.rectangle(img,(0,0),(w,tape_h),HUD_DIM,1)
   # px_per_deg = w/90.0
   # for d in range(-90,91,10):
   #     hd=int(heading_deg+d)%360
     #   x=int(w//2+d*px_per_deg)
       # if x<5 or x>w-5: continue
       # tick_h=8 if hd%30==0 else 4
       # cv2.line(img,(x,tape_h-tick_h),(x,tape_h-1),HUD_DIM,1)
       # if hd%30==0:
       #     lw=cv2.getTextSize(f"{hd:03d}",FONT,0.35,1)[0][0]
       #     cv2.putText(img,f"{hd:03d}",(x-lw//2,tape_h-10),FONT,0.35,HUD_GREEN,1,cv2.LINE_AA)
    #cx2=w//2
    #cv2.fillPoly(img,[np.array([(cx2-5,tape_h),(cx2+5,tape_h),(cx2,tape_h-8)],np.int32)],HUD_GREEN)


def draw_artificial_horizon(img, w, h):
    if(0):print("..")
    #my=h//2; bl=w//5
    #cv2.line(img,(w//2-bl-30,my),(w//2-30,my),HUD_DIM,1,cv2.LINE_AA)
    #cv2.line(img,(w//2+30,my),(w//2+bl+30,my),HUD_DIM,1,cv2.LINE_AA)
    #cv2.rectangle(img,(w//2-3,my-3),(w//2+3,my+3),HUD_DIM,1)


def draw_scan_animation(img, w, h, t):
    if(0):print("..")
    #y=int((math.sin(t*1.5)*0.5+0.5)*h)
    #cv2.line(img,(0,y),(w,y),(0,80,0),1,cv2.LINE_AA)
    #size=30
    #for px,py in [(0,0),(w,0),(0,h),(w,h)]:
    #    sx=1 if px==0 else -1; sy=1 if py==0 else -1
    #    cv2.line(img,(px,py),(px+sx*size,py),HUD_DIM,1)
    #    cv2.line(img,(px,py),(px,py+sy*size),HUD_DIM,1)
    #cv2.putText(img,"SCANNING...",(w//2-60,h//2),FONT,0.55,HUD_DIM,1,cv2.LINE_AA)


def draw_hud_overlay(img, w, h, fps, t, n_tracks):
    if(0):print("..")
    #cv2.rectangle(img,(0,0),(w-1,h-1),HUD_DIM,1)
    #cv2.putText(img,f"FPS {fps:05.1f}",(w-110,22),FONT,0.45,HUD_GREEN,1,cv2.LINE_AA)
    ###cv2.putText(img,"MODE: EO/IR  TRACK",(8,h-10),FONT,0.38,HUD_DIM,1,cv2.LINE_AA)
    #cv2.putText(img,f"TRK:{n_tracks:02d}",(w-185,h-10),FONT,0.38,HUD_DIM,1,cv2.LINE_AA)
   # cv2.putText(img,time.strftime("%H:%M:%S"),(w-75,h-10),FONT,0.38,HUD_DIM,1,cv2.LINE_AA)
    #if int(t*2)%2==0:
     #   cv2.circle(img,(w-130,h-14),4,HUD_RED,-1)
      #  cv2.putText(img,"REC",(w-124,h-9),FONT,0.35,HUD_RED,1,cv2.LINE_AA)


# ─────────────────────────────────────────────
#  MAIN
# ─────────────────────────────────────────────
def main():
    global _mapped_mem, _frame_mem, _frame_id

    print(f"[SHM]   Creating shared memory '{SHM_NAME}' ({SHM_SIZE} bytes)")
    _mapped_mem = create_shared_memory(SHM_NAME, SHM_SIZE)
    write_no_detection(_mapped_mem, _frame_id)
    print("[SHM]   Telemetry SHM ready. C reader can now connect.")

    print(f"[SHM]   Creating frame SHM '{FRAME_SHM_NAME}' ({FRAME_SHM_SIZE} bytes)")
    _frame_mem = create_shared_memory(FRAME_SHM_NAME, FRAME_SHM_SIZE)
    print("[SHM]   Frame SHM ready.")

    model = YOLO(MODEL_PATH)
    print("Classes:", model.names)
    try:
        model.model.half(); print("FP16 enabled")
    except Exception:
        print("FP16 not available")

    cap = cv2.VideoCapture(VIDEO_SRC, cv2.CAP_V4L2)
    cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*'MJPG'))
    cap.set(cv2.CAP_PROP_FRAME_WIDTH,  640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
    cap.set(cv2.CAP_PROP_FPS, 30)
    if not cap.isOpened():
        print("Could not open webcam"); return

    W, H   = 640, 480
    SCX, SCY = W//2, H//2
    tracker     = OBBTracker()
    prev_time   = time.time()
    sim_heading = 0.0
    prev_omega  = {}

    while True:
        ret, frame = cap.read()
        if not ret: break

        results   = model(frame, imgsz=IMGSZ, conf=CONF, verbose=False, device=0)
        result    = results[0]
        annotated = frame.copy()

        now = time.time()
        dt  = max(now - prev_time, 1e-3)
        fps = 1.0 / dt
        prev_time = now
        t   = now
        sim_heading = (sim_heading + 0.05) % 360

        detections = []
        if result.obb is not None and len(result.obb) > 0:
            for pts_raw, cls_id, conf in zip(
                result.obb.xyxyxyxy.cpu().numpy(),
                result.obb.cls.cpu().numpy().astype(int),
                result.obb.conf.cpu().numpy()
            ):
                detections.append((pts_raw.reshape(4,2), int(cls_id), float(conf)))

        tracks = tracker.update(detections, dt)

        draw_artificial_horizon(annotated, W, H)
        draw_compass_tape(annotated, W, sim_heading)
        draw_hud_overlay(annotated, W, H, fps, t, len(tracks))
        cv2.circle(annotated,(SCX,SCY),3,HUD_DIM,1,cv2.LINE_AA)

        if not tracks:
            draw_scan_animation(annotated, W, H, t)
        else:
            for trk in tracks:
                cx, cy   = trk.pos
                vx, vy   = trk.vel
                angle    = trk.angle
                hw, hh   = trk.hw, trk.hh
                range_px = math.hypot(cx-SCX, cy-SCY)

                prev_a  = prev_omega.get(trk.tid, angle)
                omega   = ((angle - prev_a + 90) % 180 - 90) / dt
                prev_omega[trk.tid] = angle

                lock_ratio = min(trk.lock / LOCK_FRAMES, 1.0)
                if lock_ratio < 0.5:   color = HUD_GREEN
                elif lock_ratio < 1.0: color = HUD_YELLOW
                else:                  color = HUD_RED

                thick = 1 if trk.coasting else 2
                pad   = 6

                draw_los(annotated, SCX, SCY, cx, cy, HUD_DIM)

                trail = list(trk.trail)
                for k in range(1, len(trail)):
                    alpha = k/len(trail)
                    c = tuple(int(v*alpha) for v in HUD_DIM)
                    cv2.line(annotated, trail[k-1], trail[k], c, 1, cv2.LINE_AA)

                draw_obb_brackets(annotated, cx, cy, angle, hw, hh, pad, color, thick=thick)
                cv2.circle(annotated,(int(cx),int(cy)),3,color,-1,cv2.LINE_AA)
                draw_lead_predictor(annotated, cx, cy, vx, vy, HUD_CYAN, lookahead=5)
                draw_angular_velocity_arc(annotated, cx, cy,
                                          max(hw,hh)+16, angle, omega, HUD_CYAN)

                label_y = int(cy - hh - pad - 6)
                cv2.putText(annotated,f"TGT-{trk.tid:02d}",
                            (int(cx)-24,label_y-14),FONT,0.42,color,1,cv2.LINE_AA)
                cv2.putText(annotated,
                            f"{model.names[trk.cls_id].upper()}  {trk.conf:.2f}",
                            (int(cx)-30,label_y),FONT,0.42,color,1,cv2.LINE_AA)
                cv2.putText(annotated,f"RNG {range_px:.0f}px",
                            (int(cx)-26,label_y+14),FONT,0.38,HUD_DIM,1,cv2.LINE_AA)
                cv2.putText(annotated,f"{angle:+.1f}deg",
                            (int(cx)-18,label_y+26),FONT,0.35,HUD_DIM,1,cv2.LINE_AA)
                if trk.coasting:
                    cv2.putText(annotated,"COAST",
                                (int(cx)-20,label_y-28),FONT,0.38,HUD_YELLOW,1,cv2.LINE_AA)

                bar_x =int(cx+hw+pad+8); bar_y0=int(cy-20); bar_y1=int(cy+20)
                filled=int((bar_y1-bar_y0)*lock_ratio)
                cv2.rectangle(annotated,(bar_x,bar_y0),(bar_x+4,bar_y1),HUD_DIM,1)
                cv2.rectangle(annotated,(bar_x,bar_y1-filled),(bar_x+4,bar_y1),color,-1)
                if trk.lock >= LOCK_FRAMES and not trk.coasting:
                    cv2.putText(annotated,"LOCK",
                                (bar_x-2,bar_y0-4),FONT,0.35,HUD_RED,1,cv2.LINE_AA)

        alive_ids = {t.tid for t in tracks}
        for tid in list(prev_omega.keys()):
            if tid not in alive_ids: del prev_omega[tid]

        # ── SHM write ──────────────────────────────────────────
        # Pick primary track = highest lock count, not coasting
        _frame_id += 1
        primary = None
        for trk in tracks:
            if not trk.coasting:
                if primary is None or trk.lock > primary.lock:
                    primary = trk

        if primary is not None:
            # x, y are centre-relative offsets (same convention as detection.py)
            shm_cx, shm_cy = primary.pos
            shm_x = int(shm_cx - SCX)          # positive = right of centre
            shm_y = int(SCY - shm_cy)          # positive = above centre
            shm_w = int(primary.hw * 2)
            shm_h = int(primary.hh * 2)
            shm_label = model.names[primary.cls_id]
            write_detection(_mapped_mem, _frame_id,
                            shm_x, shm_y, shm_w, shm_h, shm_label)
        else:
            write_no_detection(_mapped_mem, _frame_id)

        write_frame(_frame_mem, annotated)
        # ───────────────────────────────────────────────────────

        # cv2.imshow("HUD TRACKER", annotated)
        # if cv2.waitKey(1) & 0xFF == ord('q'):
        #     break

    cap.release()
    # cv2.destroyAllWindows()
    _cleanup()


if __name__ == "__main__":
    main()
