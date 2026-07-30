#!/usr/bin/env python3
"""
stream_server.py
==================
Ground-station VIDEO-ONLY streaming server for the AprilTag gimbal project.

This server does NOT open the camera. The camera is owned exclusively by
apriltagread.py, which publishes the latest annotated (AR overlay) JPEG
frame into the POSIX shared-memory segment /apriltag_frame_shm. This
server only attaches to that segment, read-only, and re-serves whatever
frame is already there.

apriltagread.py also separately writes flight-control telemetry to
/apriltag_shm (read by control.c) — that's a different segment, with a
different layout, and this server never touches it.

Serves:
  GET  /            -> index.html (ground-station UI)
  GET  /mjpeg        -> MJPEG stream (simple, works everywhere)
  GET  /negotiate     -> WebRTC offer (server-offers flow)
  POST /answer        -> WebRTC answer from browser

Shared memory protocol (must match apriltagread.py's writer side)
-------------------------------------------------------------------
Segment name : /apriltag_frame_shm
Layout       : [4-byte little-endian uint32 length][JPEG bytes ...]
apriltagread.py's publish_frame_to_shm():
  1. JPEG-encodes the annotated frame
  2. zeroes the length field first (invalidates any in-progress read)
  3. writes the JPEG bytes starting at offset 4
  4. writes the real length last, at offset 0

read_latest_jpeg_sync() below re-reads the length before and after the
payload copy and discards the frame if it changed mid-read, so a torn
read is detected and retried rather than served as a corrupt frame.

Install
-------
pip3 install -r requirements.txt

Run
---
python3 stream_server.py
"""

import asyncio
import logging
import os
import socket
import struct
from fractions import Fraction
from multiprocessing import shared_memory
from typing import Optional

import cv2
import numpy as np
from aiohttp import web
from aiortc import RTCPeerConnection, RTCSessionDescription, VideoStreamTrack
from av import VideoFrame

logging.basicConfig(level=logging.INFO, format="[%(levelname)s] %(message)s")
log = logging.getLogger("stream_server")

# ──────────────────────────────────────────────────────────────────────────
# Configuration
# ──────────────────────────────────────────────────────────────────────────
HOST = "0.0.0.0"        # binds to all interfaces — fine, not the issue
PORT = 8080

# This server no longer owns a camera device. apriltagread.py is the only
# process that touches /dev/video*; we just poll the annotated frame it
# publishes.
SHM_NAME      = "apriltag_frame_shm"  # multiprocessing.shared_memory adds the
                                       # leading "/" itself, so don't include it
SHM_MAX_BYTES = 2 * 1024 * 1024    # must match SHM_FRAME_SIZE in apriltagread.py
HEADER_SIZE   = 4                  # 4-byte little-endian uint32 length prefix

POLL_HZ   = 30             # how often we check shared memory for a new frame
FRAME_FPS = 30              # used for MJPEG pacing / WebRTC pts only — no
                             # capture happens here anymore

INDEX_HTML_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "index.html")


def get_lan_ip() -> str:
    """
    Best-effort detection of this machine's LAN IP — the address other
    devices on the same wifi/hotspot would use to reach it. Doesn't
    actually send any traffic; just asks the OS which interface/IP it
    would pick to route toward an external address.
    """
    s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    try:
        s.connect(("8.8.8.8", 80))   # no packets sent, UDP connect is local-only
        ip = s.getsockname()[0]
    except Exception:
        ip = "127.0.0.1"
    finally:
        s.close()
    return ip


# ──────────────────────────────────────────────────────────────────────────
# Shared-memory frame source
# Replaces the old camera-owning SharedCamera. We never call
# cv2.VideoCapture here — apriltagread.py owns the camera and writes the
# latest annotated JPEG into /apriltag_frame_shm; we just poll and re-publish
# whatever is there to MJPEG/WebRTC clients.
# ──────────────────────────────────────────────────────────────────────────
class SharedMemoryFrameSource:
    def __init__(self, shm_name: str, max_bytes: int, poll_hz: int):
        self.shm_name = shm_name
        self.max_bytes = max_bytes
        self.poll_hz = poll_hz
        self.shm: Optional[shared_memory.SharedMemory] = None
        self.latest_jpeg: Optional[bytes] = None
        self.latest_frame: Optional[np.ndarray] = None
        self._task: Optional[asyncio.Task] = None

        # Condition replaces the plain Lock.
        # _poll_loop calls notify_all() only when the frame actually changes,
        # so MJPEG/WebRTC consumers wake immediately on a new frame and never
        # spin on a fixed sleep timer.
        self._cond = asyncio.Condition()

        # Monotonic counter incremented on every new frame.  Consumers keep
        # their own copy of the last seq they sent; if the current seq equals
        # theirs they just wait instead of re-sending the identical bytes.
        self._seq: int = 0

        # Cache the last SHM length we saw so we can detect frame changes
        # without decoding or comparing pixel data — O(1), zero extra work.
        self._last_shm_length: int = 0

    def _attach(self):
        """Attach to the shared memory segment created by apriltagread.py.

        We never create=True here — this server must never be the one
        that owns/creates the segment; if apriltagread.py isn't running
        yet, attaching will fail and we'll retry on a timer instead of
        crashing the whole server.
        """
        self.shm = shared_memory.SharedMemory(name=self.shm_name, create=False)
        log.info(f"[SHM] attached to /{self.shm_name} ({self.shm.size} bytes)")

    def _read_latest_jpeg_sync(self) -> Optional[bytes]:
        """Read the current frame out of shared memory.

        Re-checks the length before and after the payload copy so a
        write happening concurrently with our read is detected (torn
        read) and we just return None for that poll instead of handing
        out a corrupt JPEG.
        """
        if self.shm is None:
            return None
        buf = self.shm.buf
        length_before = struct.unpack_from("<I", buf, 0)[0]
        if length_before == 0 or HEADER_SIZE + length_before > self.shm.size:
            return None
        payload = bytes(buf[HEADER_SIZE:HEADER_SIZE + length_before])
        length_after = struct.unpack_from("<I", buf, 0)[0]
        if length_after != length_before:
            return None  # apriltagread.py wrote a new frame mid-read, skip it
        return payload

    async def start(self):
        self._task = asyncio.create_task(self._poll_loop())

    async def _poll_loop(self):
        interval = 1.0 / self.poll_hz
        while True:
            if self.shm is None:
                try:
                    self._attach()
                except FileNotFoundError:
                    log.warning(
                        f"[SHM] /{self.shm_name} not found yet — "
                        f"is apriltagread.py running? retrying..."
                    )
                    await asyncio.sleep(1.0)
                    continue

            try:
                jpeg = await asyncio.get_event_loop().run_in_executor(
                    None, self._read_latest_jpeg_sync
                )
            except Exception as e:
                log.warning(f"[SHM] read failed ({e}), will retry")
                jpeg = None

            if jpeg:
                # Only update + wake consumers when the frame has actually
                # changed.  We already read the SHM length field in
                # _read_latest_jpeg_sync(); compare len(jpeg) as a free
                # proxy for "is this a new frame" — same cost as before,
                # no extra work added.
                if len(jpeg) != self._last_shm_length:
                    self._last_shm_length = len(jpeg)
                    async with self._cond:
                        self.latest_jpeg = jpeg
                        self._seq += 1
                        self._cond.notify_all()   # wake all waiting consumers

            await asyncio.sleep(interval)

    async def get_jpeg(self) -> Optional[bytes]:
        """Non-blocking snapshot — returns whatever is latest right now."""
        async with self._cond:
            return self.latest_jpeg

    async def wait_for_new_jpeg(self, last_seq: int) -> tuple[Optional[bytes], int]:
        """Block until a frame newer than last_seq is available, then return
        (jpeg_bytes, new_seq).  Consumers pass back the returned seq on the
        next call so they never re-send the same frame twice.
        This replaces the fixed asyncio.sleep() in the MJPEG/WebRTC loops —
        no busy wait, no artificial delay."""
        async with self._cond:
            # wait() releases the lock while sleeping, so _poll_loop can still
            # acquire it to publish new frames.
            await self._cond.wait_for(lambda: self._seq != last_seq)
            return self.latest_jpeg, self._seq

    async def get_frame(self) -> Optional[np.ndarray]:
        """Decode the latest JPEG to a BGR ndarray, only needed by the
        WebRTC path (MJPEG re-serves the raw JPEG bytes directly)."""
        jpeg = await self.get_jpeg()
        if jpeg is None:
            return None
        # np.frombuffer is zero-copy — no extra allocation beyond the decode
        arr = np.frombuffer(jpeg, dtype=np.uint8)
        frame = cv2.imdecode(arr, cv2.IMREAD_COLOR)
        return frame

    async def wait_for_new_frame(self, last_seq: int) -> tuple[Optional[np.ndarray], int]:
        """Same as wait_for_new_jpeg but decodes to BGR for WebRTC."""
        jpeg, seq = await self.wait_for_new_jpeg(last_seq)
        if jpeg is None:
            return None, seq
        arr = np.frombuffer(jpeg, dtype=np.uint8)
        return cv2.imdecode(arr, cv2.IMREAD_COLOR), seq

    def release(self):
        if self.shm is not None:
            self.shm.close()  # close only — do NOT unlink, we don't own it


camera = SharedMemoryFrameSource(SHM_NAME, SHM_MAX_BYTES, POLL_HZ)


# ──────────────────────────────────────────────────────────────────────────
# WebRTC video track — pulls the latest shared frame, no second capture
# ──────────────────────────────────────────────────────────────────────────
class SharedCameraTrack(VideoStreamTrack):
    kind = "video"

    def __init__(self, cam: SharedMemoryFrameSource):
        super().__init__()
        self.cam = cam
        self._timestamp = 0
        self._last_seq = -1   # tracks which frame we last sent to this peer
        self._fallback_shape = (480, 640, 3)

    async def recv(self):
        # Block until a frame newer than _last_seq arrives — no fixed sleep,
        # so the WebRTC encoder gets the frame the instant it's published.
        frame, self._last_seq = await self.cam.wait_for_new_frame(self._last_seq)
        if frame is None:
            frame = np.zeros(self._fallback_shape, dtype=np.uint8)

        video_frame = VideoFrame.from_ndarray(frame, format="bgr24")
        pts, time_base = self._next_pts()
        video_frame.pts = pts
        video_frame.time_base = time_base
        return video_frame

    def _next_pts(self):
        rate = 90000   # 90kHz clock is the RTP convention for video
        self._timestamp += int(rate / FRAME_FPS)
        return self._timestamp, Fraction(1, rate)


# ──────────────────────────────────────────────────────────────────────────
# WebRTC signalling — server-offers flow, no STUN (trusted LAN/hotspot)
# ──────────────────────────────────────────────────────────────────────────
pending_offers: dict[str, RTCPeerConnection] = {}
active_pcs: set[RTCPeerConnection] = set()


async def negotiate(request: web.Request) -> web.Response:
    """Jetson creates the offer; browser will answer at POST /answer."""
    pc = RTCPeerConnection()
    pc.addTrack(SharedCameraTrack(camera))

    @pc.on("connectionstatechange")
    async def on_state_change():
        log.info(f"[WEBRTC] connection state: {pc.connectionState}")
        if pc.connectionState in ("failed", "closed", "disconnected"):
            active_pcs.discard(pc)
            await pc.close()

    offer = await pc.createOffer()
    await pc.setLocalDescription(offer)

    import uuid
    token = str(uuid.uuid4())
    pending_offers[token] = pc

    return web.json_response({
        "token": token,
        "sdp": pc.localDescription.sdp,
        "type": pc.localDescription.type,
    })


async def answer(request: web.Request) -> web.Response:
    body = await request.json()
    token = body.get("token")
    pc = pending_offers.pop(token, None)
    if pc is None:
        return web.json_response({"error": "unknown or expired token"}, status=400)

    desc = RTCSessionDescription(sdp=body["sdp"], type=body["type"])
    await pc.setRemoteDescription(desc)
    active_pcs.add(pc)

    return web.json_response({"ok": True})


# ──────────────────────────────────────────────────────────────────────────
# MJPEG endpoint
# ──────────────────────────────────────────────────────────────────────────
async def mjpeg(request: web.Request) -> web.StreamResponse:
    boundary = "frame"
    response = web.StreamResponse(
        status=200,
        reason="OK",
        headers={
            "Content-Type": f"multipart/x-mixed-replace; boundary={boundary}",
            "Cache-Control": "no-cache, private",
            "Pragma": "no-cache",
        },
    )
    await response.prepare(request)

    last_seq = -1   # last frame sequence number sent to this client
    try:
        while True:
            # wait_for_new_jpeg blocks until the poll loop publishes a frame
            # with a higher seq number — no sleep, no stale-frame re-sends.
            jpeg, last_seq = await camera.wait_for_new_jpeg(last_seq)
            if jpeg is not None:
                chunk = (
                    f"--{boundary}\r\n"
                    f"Content-Type: image/jpeg\r\n"
                    f"Content-Length: {len(jpeg)}\r\n\r\n"
                ).encode() + jpeg + b"\r\n"
                # drain() flushes immediately rather than letting aiohttp
                # buffer multiple frames and deliver them in a burst.
                await response.write(chunk)
                await response.drain()
    except (ConnectionResetError, asyncio.CancelledError):
        pass
    return response


# ──────────────────────────────────────────────────────────────────────────
# Static index
# ──────────────────────────────────────────────────────────────────────────
async def index(request: web.Request) -> web.Response:
    if os.path.exists(INDEX_HTML_PATH):
        return web.FileResponse(INDEX_HTML_PATH)
    return web.Response(text="index.html not found next to stream_server.py", status=404)


# ──────────────────────────────────────────────────────────────────────────
# App lifecycle
# ──────────────────────────────────────────────────────────────────────────
async def on_startup(app: web.Application):
    await camera.start()


async def on_cleanup(app: web.Application):
    for pc in list(active_pcs):
        await pc.close()
    for pc in list(pending_offers.values()):
        await pc.close()
    camera.release()


def build_app() -> web.Application:
    app = web.Application()
    app.router.add_get("/", index)
    app.router.add_get("/mjpeg", mjpeg)
    app.router.add_get("/negotiate", negotiate)
    app.router.add_post("/answer", answer)
    app.on_startup.append(on_startup)
    app.on_cleanup.append(on_cleanup)
    return app


if __name__ == "__main__":
    app = build_app()
    lan_ip = get_lan_ip()
    log.info(f"[SERVER] listening on http://{HOST}:{PORT}")
    log.info("=" * 56)
    log.info(f"  Open in browser (MJPEG)  : http://{lan_ip}:{PORT}/")
    log.info(f"  Open in browser (WebRTC) : http://{lan_ip}:{PORT}/?mode=webrtc")
    log.info("=" * 56)
    log.info("  (Laptop must be on the same wifi/hotspot as this Jetson)")
    web.run_app(app, host=HOST, port=PORT)
