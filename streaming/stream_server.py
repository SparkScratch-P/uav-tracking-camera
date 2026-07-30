"""
stream_server.py  —  Jetson Nano WebRTC Ground-Station Streamer  (v6)
=====================================================================
v6 — Robust signalling + cache busting
───────────────────────────────────────
  Root problem in v5:  the browser had a cached index.html calling
  GET /negotiate, but v5 only served POST /offer → 404 forever.

  v6 fixes this permanently:
    1. Supports BOTH signalling flows so any index.html version works:
         POST /offer       (browser offers — avahi resolves .local)
         GET  /negotiate   (Jetson offers — plain IP candidates)
         POST /answer      (answer for the /negotiate flow)
    2. index.html is served with no-cache headers so the browser
       ALWAYS fetches the current version — no more stale HTML.
    3. Clean shutdown — SSE writers exit quietly on GracefulExit.

  No camera access — detection.py owns /dev/video0 exclusively.
  Frames via /yolo_frame_shm (JPEG + 4-byte length prefix).
  Metadata via /yolo_shared_mem (40 bytes, unchanged).

Startup order
─────────────
  1. python3 detection.py        ← SHM + camera + YOLO
  2. python3 stream_server.py    ← reads SHM, serves WebRTC
  3. Browser → http://192.168.65.183:8080  (hard-refresh once: Ctrl+Shift+R)
"""

import asyncio
import json
import logging
import mmap
import os
import secrets
import socket
import struct
import time

import numpy as np
import posix_ipc
from aiohttp import web
from aiortc import (
    RTCConfiguration,
    RTCIceServer,
    RTCPeerConnection,
    RTCSessionDescription,
    VideoStreamTrack,
)
from aiortc.contrib.media import MediaRelay
from av import VideoFrame

# ─────────────────────────────────────────────
# Logging
# ─────────────────────────────────────────────
logging.basicConfig(
    level=logging.INFO,
    format="[%(asctime)s] %(levelname)s  %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger("streamer")

# ─────────────────────────────────────────────
# Config
# ─────────────────────────────────────────────
HOST       = "0.0.0.0"
PORT       = 8080
STREAM_FPS = 15
SSE_FPS    = 10

SHM_NAME   = "/yolo_shared_mem"
SHM_FORMAT = "Iiiii20s"
SHM_SIZE   = struct.calcsize(SHM_FORMAT)   # 40 bytes

FRAME_SHM_NAME     = "/yolo_frame_shm"
FRAME_HEADER_SIZE  = 4
FRAME_SHM_CAPACITY = 512 * 1024
FRAME_SHM_SIZE     = FRAME_HEADER_SIZE + FRAME_SHM_CAPACITY
BLANK_W, BLANK_H   = 640, 480


# ─────────────────────────────────────────────
# LAN IP detection
# ─────────────────────────────────────────────
def get_lan_ip() -> str:
    try:
        s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        s.connect(("8.8.8.8", 80))
        ip = s.getsockname()[0]
        s.close()
        return ip
    except Exception:
        return "0.0.0.0"

LAN_IP = get_lan_ip()

# NO STUN on a trusted LAN.
# STUN injects a public srflx candidate (e.g. 103.x.x.x) that the
# laptop can never reach for a same-subnet connection, and it crowds
# out the direct host candidate that actually works.
# Empty iceServers = host candidates only = direct LAN path.
RTC_CONFIG = RTCConfiguration(iceServers=[])


# ─────────────────────────────────────────────
# Detection Metadata SHM Reader
# ─────────────────────────────────────────────
class SHMReader:
    def __init__(self):
        self._mem: mmap.mmap | None = None
        self._last_frame_id = 0xFFFFFFFF
        self.latest: dict = {}

    def _connect(self):
        try:
            shm = posix_ipc.SharedMemory(SHM_NAME, flags=0)
            self._mem = mmap.mmap(shm.fd, SHM_SIZE, access=mmap.ACCESS_READ)
            os.close(shm.fd)
            log.info("SHM: connected to %s", SHM_NAME)
        except posix_ipc.ExistentialError:
            pass

    def read(self) -> dict | None:
        if self._mem is None:
            self._connect()
            return None
        try:
            self._mem.seek(0)
            raw = self._mem.read(SHM_SIZE)
        except (ValueError, OSError):
            self._mem = None
            return None
        frame_id, x, y, w, h, label_b = struct.unpack(SHM_FORMAT, raw)
        if frame_id == self._last_frame_id:
            return None
        self._last_frame_id = frame_id
        label = label_b.rstrip(b"\x00").decode("utf-8", errors="replace")
        has   = bool(label and label != "none")
        self.latest = {
            "frame_id": frame_id, "x": x, "y": y, "w": w, "h": h,
            "conf": 0.0, "label": label if has else "",
            "has_detection": has, "ts": time.time(),
        }
        return self.latest


# ─────────────────────────────────────────────
# Annotated Frame SHM Reader
# ─────────────────────────────────────────────
class FrameSHMReader:
    def __init__(self):
        self._mem: mmap.mmap | None = None
        self._blank = self._make_blank()

    @staticmethod
    def _make_blank() -> np.ndarray:
        import cv2
        img = np.zeros((BLANK_H, BLANK_W, 3), dtype=np.uint8)
        cv2.putText(img, "Waiting for detection.py...",
                    (50, BLANK_H // 2), cv2.FONT_HERSHEY_SIMPLEX,
                    0.8, (80, 200, 80), 2, cv2.LINE_AA)
        return img

    def _connect(self):
        try:
            shm = posix_ipc.SharedMemory(FRAME_SHM_NAME, flags=0)
            self._mem = mmap.mmap(shm.fd, FRAME_SHM_SIZE, access=mmap.ACCESS_READ)
            os.close(shm.fd)
            log.info("Frame SHM: connected to %s", FRAME_SHM_NAME)
        except posix_ipc.ExistentialError:
            pass

    def read_bgr(self) -> np.ndarray:
        if self._mem is None:
            self._connect()
            return self._blank
        try:
            self._mem.seek(0)
            n = struct.unpack("I", self._mem.read(4))[0]
            if n == 0 or n > FRAME_SHM_CAPACITY:
                return self._blank
            jpeg_bytes = self._mem.read(n)
        except (ValueError, OSError, struct.error):
            self._mem = None
            return self._blank
        import cv2
        arr   = np.frombuffer(jpeg_bytes, dtype=np.uint8)
        frame = cv2.imdecode(arr, cv2.IMREAD_COLOR)
        return frame if frame is not None else self._blank

    def read_jpeg(self) -> bytes | None:
        """
        Return the raw JPEG bytes straight from SHM — no decode/re-encode.
        Used by the MJPEG fallback stream. Returns None if no frame ready.
        """
        if self._mem is None:
            self._connect()
            return None
        try:
            self._mem.seek(0)
            n = struct.unpack("I", self._mem.read(4))[0]
            if n == 0 or n > FRAME_SHM_CAPACITY:
                return None
            return self._mem.read(n)
        except (ValueError, OSError, struct.error):
            self._mem = None
            return None

    def blank_jpeg(self) -> bytes:
        """JPEG-encoded blank frame for when detection.py isn't up yet."""
        import cv2
        ok, buf = cv2.imencode(".jpg", self._blank)
        return buf.tobytes() if ok else b""


# ─────────────────────────────────────────────
# WebRTC Video Track
# ─────────────────────────────────────────────
class FrameSHMTrack(VideoStreamTrack):
    kind = "video"

    def __init__(self, frame_reader: FrameSHMReader):
        super().__init__()
        self._reader   = frame_reader
        self._interval = 1.0 / STREAM_FPS

    async def recv(self) -> VideoFrame:
        pts, time_base = await self.next_timestamp()
        await asyncio.sleep(self._interval)
        bgr      = self._reader.read_bgr()
        av_frame = VideoFrame.from_ndarray(bgr, format="bgr24")
        av_frame.pts       = pts
        av_frame.time_base = time_base
        return av_frame


# ─────────────────────────────────────────────
# SSE Detection Broadcast
# ─────────────────────────────────────────────
_sse_queues: list[asyncio.Queue] = []


async def sse_handler(request: web.Request) -> web.StreamResponse:
    resp = web.StreamResponse(headers={
        "Content-Type":      "text/event-stream",
        "Cache-Control":     "no-cache",
        "X-Accel-Buffering": "no",
    })
    await resp.prepare(request)
    q: asyncio.Queue = asyncio.Queue(maxsize=30)
    _sse_queues.append(q)
    log.info("SSE client connected  (total: %d)", len(_sse_queues))
    try:
        while True:
            data = await q.get()
            await resp.write(f"data: {data}\n\n".encode())
    except (ConnectionResetError, asyncio.CancelledError, asyncio.TimeoutError):
        pass
    except Exception:
        pass   # swallow GracefulExit-related write errors on shutdown
    finally:
        if q in _sse_queues:
            _sse_queues.remove(q)
        log.info("SSE client disconnected  (total: %d)", len(_sse_queues))
    return resp


async def _shm_broadcast_loop(shm: SHMReader):
    interval = 1.0 / SSE_FPS
    log.info("SHM broadcast: %d Hz", SSE_FPS)
    while True:
        det = shm.read()
        if det and _sse_queues:
            payload = json.dumps(det)
            for q in list(_sse_queues):
                try:
                    q.put_nowait(payload)
                except asyncio.QueueFull:
                    pass
        await asyncio.sleep(interval)


# ─────────────────────────────────────────────
# Shared helpers for signalling
# ─────────────────────────────────────────────
_peer_connections: set[RTCPeerConnection] = set()
_relay  = MediaRelay()
_pc_map: dict[str, RTCPeerConnection] = {}


def _register_pc(pc: RTCPeerConnection, label: str):
    _peer_connections.add(pc)

    @pc.on("connectionstatechange")
    async def on_state():
        log.info("WebRTC [%s] state: %s", label, pc.connectionState)
        if pc.connectionState in ("failed", "closed", "disconnected"):
            await pc.close()
            _peer_connections.discard(pc)
            _pc_map.pop(label, None)

    @pc.on("iceconnectionstatechange")
    async def on_ice():
        log.info("WebRTC [%s] ICE: %s", label, pc.iceConnectionState)


async def _wait_ice(pc: RTCPeerConnection, label: str):
    ice_done = asyncio.Event()

    @pc.on("icegatheringstatechange")
    def _g():
        if pc.iceGatheringState == "complete":
            ice_done.set()

    if pc.iceGatheringState == "complete":
        ice_done.set()
    try:
        await asyncio.wait_for(ice_done.wait(), timeout=5.0)
    except asyncio.TimeoutError:
        log.warning("WebRTC [%s] ICE gathering timed out", label)

    cands = [l for l in pc.localDescription.sdp.splitlines()
             if l.startswith("a=candidate")]
    log.info("WebRTC [%s] %d ICE candidate(s):", label, len(cands))
    for c in cands:
        log.info("  %s", c)


# ─────────────────────────────────────────────
# Flow A — Browser offers  (POST /offer)
# avahi resolves Chrome .local candidates
# ─────────────────────────────────────────────
async def offer_handler(request: web.Request) -> web.Response:
    params = await request.json()
    offer  = RTCSessionDescription(sdp=params["sdp"], type=params["type"])
    pc     = RTCPeerConnection(configuration=RTC_CONFIG)
    label  = "offer-" + secrets.token_hex(3)

    _register_pc(pc, label)
    log.info("WebRTC: new peer [%s]  (total: %d)", label, len(_peer_connections))

    pc.addTrack(_relay.subscribe(request.app["track"]))

    await pc.setRemoteDescription(offer)
    answer = await pc.createAnswer()
    await pc.setLocalDescription(answer)
    await _wait_ice(pc, label)

    return web.json_response({
        "sdp":  pc.localDescription.sdp,
        "type": pc.localDescription.type,
    })


# ─────────────────────────────────────────────
# Flow B — Jetson offers  (GET /negotiate + POST /answer)
# plain IP candidates, no mDNS needed
# ─────────────────────────────────────────────
async def negotiate_handler(request: web.Request) -> web.Response:
    pc    = RTCPeerConnection(configuration=RTC_CONFIG)
    token = secrets.token_hex(8)

    _pc_map[token] = pc
    _register_pc(pc, token)
    log.info("WebRTC: new peer [%s]  (total: %d)", token, len(_peer_connections))

    pc.addTrack(_relay.subscribe(request.app["track"]))

    offer = await pc.createOffer()
    await pc.setLocalDescription(offer)
    await _wait_ice(pc, token)

    return web.json_response({
        "token": token,
        "sdp":   pc.localDescription.sdp,
        "type":  pc.localDescription.type,
    })


async def answer_handler(request: web.Request) -> web.Response:
    params = await request.json()
    token  = params.get("token", "")
    pc     = _pc_map.get(token)
    if pc is None:
        return web.Response(status=404, text="Unknown session token")
    answer = RTCSessionDescription(sdp=params["sdp"], type=params["type"])
    await pc.setRemoteDescription(answer)
    log.info("WebRTC [%s]: remote answer set", token)
    return web.json_response({"status": "ok"})


# ─────────────────────────────────────────────
# MJPEG Fallback Stream  (plain HTTP/TCP — no WebRTC, no ICE)
# ─────────────────────────────────────────────
# This streams over the SAME TCP connection that serves the web page.
# If the page loads, this video loads. No UDP, no STUN, no ICE candidates.
# Higher latency than WebRTC but bulletproof on any network.
async def mjpeg_handler(request: web.Request) -> web.StreamResponse:
    boundary = "frameboundary"
    resp = web.StreamResponse(status=200, headers={
        "Content-Type": f"multipart/x-mixed-replace; boundary={boundary}",
        "Cache-Control": "no-cache, no-store, must-revalidate",
        "Pragma": "no-cache",
        "Connection": "close",
    })
    await resp.prepare(request)
    log.info("MJPEG client connected from %s", request.remote)

    reader: FrameSHMReader = request.app["frame_reader"]
    interval = 1.0 / STREAM_FPS

    try:
        while True:
            jpeg = reader.read_jpeg()
            if jpeg is None:
                jpeg = reader.blank_jpeg()
            if jpeg:
                await resp.write(
                    b"--" + boundary.encode() + b"\r\n"
                    b"Content-Type: image/jpeg\r\n"
                    b"Content-Length: " + str(len(jpeg)).encode() + b"\r\n\r\n"
                    + jpeg + b"\r\n"
                )
            await asyncio.sleep(interval)
    except (ConnectionResetError, asyncio.CancelledError):
        pass
    except Exception as e:
        log.info("MJPEG client closed: %s", type(e).__name__)
    finally:
        log.info("MJPEG client disconnected from %s", request.remote)
    return resp


# ─────────────────────────────────────────────
# Static UI  (no-cache so browser always gets fresh HTML)
# ─────────────────────────────────────────────
STATIC_DIR = os.path.join(os.path.dirname(__file__), "static")


async def index_handler(request: web.Request) -> web.Response:
    path = os.path.join(STATIC_DIR, "index.html")
    with open(path, "r", encoding="utf-8") as f:
        html = f.read()
    return web.Response(
        text=html,
        content_type="text/html",
        headers={
            "Cache-Control": "no-cache, no-store, must-revalidate",
            "Pragma":        "no-cache",
            "Expires":       "0",
        },
    )


async def favicon_handler(request: web.Request) -> web.Response:
    return web.Response(status=204)   # silence favicon 404


# ─────────────────────────────────────────────
# App Lifecycle
# ─────────────────────────────────────────────
async def on_startup(app: web.Application):
    shm          = SHMReader()
    frame_reader = FrameSHMReader()
    track        = FrameSHMTrack(frame_reader)

    app["shm"]            = shm
    app["frame_reader"]   = frame_reader
    app["track"]          = track
    app["broadcast_task"] = asyncio.create_task(_shm_broadcast_loop(shm))

    log.info("Jetson LAN IP : %s", LAN_IP)
    log.info("Signalling    : POST /offer  AND  GET /negotiate (both supported)")
    log.info("Open in browser → http://%s:%d   (hard-refresh: Ctrl+Shift+R)", LAN_IP, PORT)


async def on_shutdown(app: web.Application):
    task = app.get("broadcast_task")
    if task:
        task.cancel()
    for pc in list(_peer_connections):
        await pc.close()
    _peer_connections.clear()
    _pc_map.clear()
    log.info("Shutdown complete")


# ─────────────────────────────────────────────
# Entry Point
# ─────────────────────────────────────────────
def main():
    app = web.Application()
    app.on_startup.append(on_startup)
    app.on_shutdown.append(on_shutdown)

    app.router.add_get("/",            index_handler)
    app.router.add_get("/favicon.ico", favicon_handler)
    app.router.add_get("/mjpeg",       mjpeg_handler)
    app.router.add_post("/offer",      offer_handler)
    app.router.add_get("/negotiate",   negotiate_handler)
    app.router.add_post("/answer",     answer_handler)
    app.router.add_get("/detections",  sse_handler)
    app.router.add_static("/static",   STATIC_DIR)

    log.info("Starting on %s:%d", HOST, PORT)
    web.run_app(app, host=HOST, port=PORT, access_log=None)


if __name__ == "__main__":
    main()
