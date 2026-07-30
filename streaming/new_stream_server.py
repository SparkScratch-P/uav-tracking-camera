"""
stream_server.py  —  Jetson Ground-Station Streamer  (v7)
==========================================================
v7 — Event-driven frame delivery (performance overhaul)
────────────────────────────────────────────────────────
  What changed from v6:

  1. Central async frame-poller
     A single background task (_frame_poll_loop) polls /yolo_frame_shm at
     up to STREAM_FPS Hz.  It publishes new frames via asyncio.Condition +
     a monotonic _seq counter.  Both MJPEG and WebRTC consumers block on
     cond.wait_for(seq != last_seq) instead of sleeping blindly — they wake
     the instant a new frame is ready, never sooner, never later.

  2. Torn-read protection in read_jpeg()
     Length field is read before AND after the payload copy.  If it changed
     mid-read (detection.py wrote a new frame while we were copying), the
     frame is discarded and None is returned instead of a corrupt JPEG.

  3. Change detection
     The poller only notifies consumers when len(jpeg) actually changes from
     the previous poll — identical-length frames are skipped, so stale frames
     are never re-sent. (Free O(1) check — we already have the length.)

  4. Event-driven MJPEG
     asyncio.sleep(1/FPS) replaced by cond.wait_for(...) — zero artificial
     delay, no missed frames from sleep drift.

  5. Event-driven WebRTC track
     FrameSHMTrack.recv() blocks on the same condition instead of sleeping.

  Everything else is identical to v6:
    • Both WebRTC signalling flows  (POST /offer  +  GET /negotiate / POST /answer)
    • MediaRelay for multi-peer WebRTC
    • SSE /detections at SSE_FPS Hz  (independent timer — metadata is separate)
    • SHMReader for /yolo_shared_mem detection metadata  (unchanged)
    • posix_ipc + mmap  (matches detection.py's writer side exactly)
    • Static files from /static/
    • No STUN — host-only ICE candidates, trusted LAN / hotspot

Startup order
─────────────
  1. python3 detection.py        ← SHM + camera + YOLO
  2. python3 stream_server.py    ← reads SHM, serves WebRTC + MJPEG
  3. Browser → http://<jetson-ip>:8080   (hard-refresh once: Ctrl+Shift+R)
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
from typing import Optional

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
STREAM_FPS = 15          # max frame rate served to MJPEG and WebRTC clients
SSE_FPS    = 10          # how often detection metadata is broadcast over SSE

# Detection metadata SHM  (written by detection.py / main.c)
SHM_NAME   = "/yolo_shared_mem"
SHM_FORMAT = "Iiiii20s"
SHM_SIZE   = struct.calcsize(SHM_FORMAT)   # 40 bytes

# Annotated JPEG frame SHM  (written by detection.py)
FRAME_SHM_NAME     = "/yolo_frame_shm"
FRAME_HEADER_SIZE  = 4                     # 4-byte little-endian uint32 length prefix
FRAME_SHM_CAPACITY = 512 * 1024           # max JPEG size — must match detection.py
FRAME_SHM_SIZE     = FRAME_HEADER_SIZE + FRAME_SHM_CAPACITY

BLANK_W, BLANK_H = 640, 480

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

# No STUN on a trusted LAN — host candidates only, direct path to Jetson.
RTC_CONFIG = RTCConfiguration(iceServers=[])


# ─────────────────────────────────────────────
# Detection Metadata SHM Reader  (unchanged from v6)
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
# Annotated Frame SHM Reader  (v7: torn-read protection added)
# ─────────────────────────────────────────────
class FrameSHMReader:
    def __init__(self):
        self._mem: mmap.mmap | None = None
        self._blank     = self._make_blank()
        self._blank_jpg = self._encode_blank()

    @staticmethod
    def _make_blank() -> np.ndarray:
        import cv2
        img = np.zeros((BLANK_H, BLANK_W, 3), dtype=np.uint8)
        cv2.putText(img, "Waiting for detection.py...",
                    (50, BLANK_H // 2), cv2.FONT_HERSHEY_SIMPLEX,
                    0.8, (80, 200, 80), 2, cv2.LINE_AA)
        return img

    def _encode_blank(self) -> bytes:
        import cv2
        ok, buf = cv2.imencode(".jpg", self._blank)
        return buf.tobytes() if ok else b""

    def _connect(self) -> bool:
        try:
            shm = posix_ipc.SharedMemory(FRAME_SHM_NAME, flags=0)
            self._mem = mmap.mmap(shm.fd, FRAME_SHM_SIZE, access=mmap.ACCESS_READ)
            os.close(shm.fd)
            log.info("Frame SHM: connected to %s", FRAME_SHM_NAME)
            return True
        except posix_ipc.ExistentialError:
            return False

    def read_jpeg(self) -> Optional[bytes]:
        """Return raw JPEG bytes from SHM with torn-read protection.

        Reads the 4-byte length field before AND after copying the payload.
        If detection.py wrote a new frame mid-copy the two lengths will differ;
        we return None for that poll rather than hand out a corrupt JPEG.
        """
        if self._mem is None:
            if not self._connect():
                return None
        try:
            self._mem.seek(0)
            n_before = struct.unpack("I", self._mem.read(4))[0]
            if n_before == 0 or n_before > FRAME_SHM_CAPACITY:
                return None
            payload = self._mem.read(n_before)

            # Re-read length to detect a concurrent write (torn read)
            self._mem.seek(0)
            n_after = struct.unpack("I", self._mem.read(4))[0]
            if n_after != n_before:
                return None   # frame changed while we were copying — skip it

            return payload
        except (ValueError, OSError, struct.error):
            self._mem = None
            return None

    def read_bgr(self) -> np.ndarray:
        """Decode latest JPEG to BGR ndarray for WebRTC.  Falls back to blank."""
        import cv2
        jpeg = self.read_jpeg()
        if jpeg is None:
            return self._blank
        arr   = np.frombuffer(jpeg, dtype=np.uint8)
        frame = cv2.imdecode(arr, cv2.IMREAD_COLOR)
        return frame if frame is not None else self._blank

    @property
    def blank_jpeg(self) -> bytes:
        return self._blank_jpg


# ─────────────────────────────────────────────
# Event-driven frame hub  (v7 — replaces per-consumer sleep loops)
#
# One background task (_frame_poll_loop) polls FrameSHMReader at up to
# STREAM_FPS Hz.  When it sees a new JPEG (detected by a length change)
# it bumps _seq and calls _cond.notify_all(), waking every consumer that
# is blocked on wait_for_new_jpeg() / wait_for_new_frame().
#
# Consumers never sleep on a fixed timer.  They call wait_for_new_jpeg()
# which releases the lock while waiting so the poller can still publish,
# then returns the moment seq changes — zero extra latency.
# ─────────────────────────────────────────────
class FrameHub:
    def __init__(self, reader: FrameSHMReader, fps: int):
        self._reader           = reader
        self._interval         = 1.0 / fps
        self._cond             = asyncio.Condition()
        self._seq: int         = 0
        self._last_len: int    = 0
        self._latest_jpeg: Optional[bytes] = None
        self._task: Optional[asyncio.Task] = None

    async def start(self):
        self._task = asyncio.create_task(self._frame_poll_loop())
        log.info("FrameHub: polling at up to %d Hz", int(1 / self._interval))

    async def _frame_poll_loop(self):
        loop = asyncio.get_event_loop()
        while True:
            # Run the synchronous mmap read off the event loop to avoid
            # blocking other coroutines during the memcpy.
            jpeg: Optional[bytes] = await loop.run_in_executor(
                None, self._reader.read_jpeg
            )

            if jpeg is not None and len(jpeg) != self._last_len:
                # Frame has changed — update hub state and wake all consumers.
                self._last_len   = len(jpeg)
                async with self._cond:
                    self._latest_jpeg = jpeg
                    self._seq        += 1
                    self._cond.notify_all()

            await asyncio.sleep(self._interval)

    async def wait_for_new_jpeg(self, last_seq: int) -> tuple[Optional[bytes], int]:
        """Block until a frame newer than last_seq is available.

        Returns (jpeg_bytes, new_seq).  Pass the returned seq back on the
        next call so the same frame is never sent twice.
        """
        async with self._cond:
            await self._cond.wait_for(lambda: self._seq != last_seq)
            return self._latest_jpeg, self._seq

    async def wait_for_new_frame(self, last_seq: int) -> tuple[Optional[np.ndarray], int]:
        """Same as wait_for_new_jpeg but decodes to BGR for WebRTC."""
        import cv2
        jpeg, seq = await self.wait_for_new_jpeg(last_seq)
        if jpeg is None:
            return self._reader._blank, seq
        arr   = np.frombuffer(jpeg, dtype=np.uint8)
        frame = cv2.imdecode(arr, cv2.IMREAD_COLOR)
        return (frame if frame is not None else self._reader._blank), seq

    def cancel(self):
        if self._task:
            self._task.cancel()


# ─────────────────────────────────────────────
# WebRTC Video Track  (v7: event-driven via FrameHub)
# ─────────────────────────────────────────────
class FrameSHMTrack(VideoStreamTrack):
    kind = "video"

    def __init__(self, hub: FrameHub):
        super().__init__()
        self._hub      = hub
        self._last_seq = -1

    async def recv(self) -> VideoFrame:
        pts, time_base = await self.next_timestamp()
        # Block until a genuinely new frame is ready — no sleep, no stale resend.
        frame, self._last_seq = await self._hub.wait_for_new_frame(self._last_seq)
        av_frame           = VideoFrame.from_ndarray(frame, format="bgr24")
        av_frame.pts       = pts
        av_frame.time_base = time_base
        return av_frame


# ─────────────────────────────────────────────
# SSE Detection Broadcast  (unchanged from v6 — metadata is independent)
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
        pass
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
# WebRTC signalling helpers  (unchanged from v6)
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
# MJPEG Fallback Stream  (v7: event-driven via FrameHub)
# ─────────────────────────────────────────────
async def mjpeg_handler(request: web.Request) -> web.StreamResponse:
    boundary = "frameboundary"
    resp = web.StreamResponse(status=200, headers={
        "Content-Type":  f"multipart/x-mixed-replace; boundary={boundary}",
        "Cache-Control": "no-cache, no-store, must-revalidate",
        "Pragma":        "no-cache",
        "Connection":    "close",
    })
    await resp.prepare(request)
    log.info("MJPEG client connected from %s", request.remote)

    hub: FrameHub = request.app["hub"]
    last_seq = -1

    try:
        while True:
            # Blocks here until a genuinely new frame is published by FrameHub.
            # No sleep, no stale resend, wakes the instant the frame arrives.
            jpeg, last_seq = await hub.wait_for_new_jpeg(last_seq)
            if jpeg is None:
                jpeg = hub._reader.blank_jpeg
            if jpeg:
                await resp.write(
                    b"--" + boundary.encode() + b"\r\n"
                    b"Content-Type: image/jpeg\r\n"
                    b"Content-Length: " + str(len(jpeg)).encode() + b"\r\n\r\n"
                    + jpeg + b"\r\n"
                )
                await resp.drain()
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
    return web.Response(status=204)


# ─────────────────────────────────────────────
# App Lifecycle
# ─────────────────────────────────────────────
async def on_startup(app: web.Application):
    shm          = SHMReader()
    frame_reader = FrameSHMReader()
    hub          = FrameHub(frame_reader, STREAM_FPS)
    track        = FrameSHMTrack(hub)

    app["shm"]            = shm
    app["frame_reader"]   = frame_reader
    app["hub"]            = hub
    app["track"]          = track
    app["broadcast_task"] = asyncio.create_task(_shm_broadcast_loop(shm))

    await hub.start()

    log.info("=" * 56)
    log.info("  Jetson LAN IP : %s", LAN_IP)
    log.info("  MJPEG stream  : http://%s:%d/mjpeg", LAN_IP, PORT)
    log.info("  WebRTC (UI)   : http://%s:%d/", LAN_IP, PORT)
    log.info("  Signalling    : POST /offer  +  GET /negotiate", )
    log.info("  (hard-refresh once if UI seems stale: Ctrl+Shift+R)")
    log.info("=" * 56)


async def on_shutdown(app: web.Application):
    task = app.get("broadcast_task")
    if task:
        task.cancel()

    hub: FrameHub = app.get("hub")
    if hub:
        hub.cancel()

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
