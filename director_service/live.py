#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026 Elyan Labs LLC
"""Live viewer injection wire protocol and WebSocket pub/sub hub.

Kept deliberately free of torch, ardy, and viser imports (like web.py) so the
binary motion framing, progressive choreography buffer, and thread-to-asyncio
fan-out can be unit-tested on any machine without a GPU or ARDY checkout.

Why binary .npz packets instead of JSON:
  ARDY's viser Character.set_pose() needs both `posed_joints` (T, J, 3) and
  `global_rot_mats` (T, J, 3, 3) (or `local_rot_mats` + `root_positions` for FK)
  to run Linear Blend Skinning and update `skinned_mesh.vertices` on the
  colored avatar skin. Packing float32 arrays into an in-memory `np.savez`
  buffer avoids any disk round-trip, avoids JSON float bloat, and decodes
  safely with `allow_pickle=False` in sub-millisecond time.
"""
import asyncio
import io
import os
import threading
import time
from urllib.parse import urlparse, urlunparse

import numpy as np

MOTION_ARRAY_KEYS = (
    "posed_joints",
    "global_rot_mats",
    "local_rot_mats",
    "root_positions",
    "foot_contacts",
    "global_root_heading",
)


def normalize_live_ws_url(url: str, replay_last: bool = False) -> str:
    """Turn a Director HTTP or WS base URL into the `/live` WebSocket endpoint URL.

    Accepts `http://host:9600`, `https://host`, `ws://host:9600`, or an explicit
    `ws://host:9600/live`, so users can pass the same `DIRECTOR_URL` they use
    for the MCP bridge.
    """
    raw = (url or "").strip()
    if not raw:
        raw = "ws://localhost:9600/live"
    if "://" not in raw:
        raw = f"ws://{raw}"
    parsed = urlparse(raw)
    scheme_map = {"http": "ws", "https": "wss", "ws": "ws", "wss": "wss"}
    scheme = scheme_map.get(parsed.scheme.lower())
    if scheme is None:
        raise ValueError(f"unsupported URL scheme in {url!r}")
    path = parsed.path.rstrip("/")
    if not path:
        path = "/live"
    elif not path.endswith("/live"):
        path = f"{path}/live"
    query = parsed.query
    if replay_last and "replay_last=" not in query:
        query = f"{query}&replay_last=1" if query else "replay_last=1"
    return urlunparse((scheme, parsed.netloc, path, "", query, ""))


def _validate_and_cast_arrays(motion: dict) -> tuple[dict[str, np.ndarray], int, int]:
    """Validate motion arrays and cast numeric tensors to contiguous float32 numpy arrays."""
    if not isinstance(motion, dict):
        raise ValueError("motion must be a dict of numpy arrays")

    arrays: dict[str, np.ndarray] = {}
    for key in MOTION_ARRAY_KEYS:
        if key in motion and motion[key] is not None:
            arrays[key] = np.ascontiguousarray(np.asarray(motion[key], dtype=np.float32))

    has_posed = "posed_joints" in arrays
    has_fk_inputs = "local_rot_mats" in arrays and "root_positions" in arrays
    if not has_posed and not has_fk_inputs:
        raise ValueError(
            "live motion requires 'posed_joints' or ('local_rot_mats' + 'root_positions'); "
            "robot qpos clips without avatar joints cannot drive Character.set_pose"
        )

    if has_posed:
        pj = arrays["posed_joints"]
        if pj.ndim != 3 or pj.shape[0] < 1 or pj.shape[2] != 3:
            raise ValueError(f"unexpected posed_joints shape {pj.shape}; expected (T, J, 3)")
        num_frames, nbjoints = int(pj.shape[0]), int(pj.shape[1])
    else:
        lr = arrays["local_rot_mats"]
        if lr.ndim != 4 or lr.shape[0] < 1 or lr.shape[2:] != (3, 3):
            raise ValueError(f"unexpected local_rot_mats shape {lr.shape}; expected (T, J, 3, 3)")
        num_frames, nbjoints = int(lr.shape[0]), int(lr.shape[1])

    if "global_rot_mats" in arrays:
        gr = arrays["global_rot_mats"]
        if gr.shape != (num_frames, nbjoints, 3, 3):
            raise ValueError(
                f"global_rot_mats shape {gr.shape} does not match ({num_frames}, {nbjoints}, 3, 3)"
            )
    if "local_rot_mats" in arrays:
        lr = arrays["local_rot_mats"]
        if lr.shape != (num_frames, nbjoints, 3, 3):
            raise ValueError(
                f"local_rot_mats shape {lr.shape} does not match ({num_frames}, {nbjoints}, 3, 3)"
            )
    if "root_positions" in arrays:
        rp = arrays["root_positions"]
        if rp.shape != (num_frames, 3):
            raise ValueError(f"root_positions shape {rp.shape} does not match ({num_frames}, 3)")

    return arrays, num_frames, nbjoints


def pack_live_packet(
    motion: dict,
    *,
    fps: float,
    text: str = "",
    tag: str = "",
    model: str = "core",
    append: bool = False,
    segment_index: int = 0,
    total_segments: int = 1,
    seam_frames=None,
    joint_names=None,
    joint_parents=None,
) -> bytes:
    """Pack an in-memory ARDY motion dict into a binary .npz wire frame (no disk I/O)."""
    if fps <= 0:
        raise ValueError(f"fps must be positive, got {fps}")
    arrays, _, _ = _validate_and_cast_arrays(motion)

    payload: dict[str, np.ndarray] = dict(arrays)
    payload["fps"] = np.float64(fps)
    payload["text"] = np.array(str(text))
    payload["tag"] = np.array(str(tag))
    payload["model"] = np.array(str(model))
    payload["append"] = np.bool_(bool(append))
    payload["segment_index"] = np.int64(int(segment_index))
    payload["total_segments"] = np.int64(max(1, int(total_segments)))
    payload["sent_at_ns"] = np.int64(time.time_ns())

    if seam_frames is not None:
        payload["seam_frames"] = np.asarray(seam_frames, dtype=np.int64)
    if joint_names is not None:
        payload["joint_names"] = np.array([str(n) for n in joint_names])
    if joint_parents is not None:
        payload["joint_parents"] = np.asarray(joint_parents, dtype=np.int64)

    buf = io.BytesIO()
    np.savez(buf, **payload)
    return buf.getvalue()


def pack_live_npz_file(npz_path: str, *, tag: str = "") -> bytes:
    """Read a saved ARDY .npz clip and pack it as a live wire packet."""
    if not os.path.exists(npz_path):
        raise FileNotFoundError(npz_path)

    with np.load(npz_path, allow_pickle=False) as data:
        motion = {k: data[k] for k in MOTION_ARRAY_KEYS if k in data.files}
        fps = float(data["fps"]) if "fps" in data.files else 30.0
        text = str(data["text"]) if "text" in data.files else ""
        model = str(data["model"]) if "model" in data.files else "core"
        seams = data["seam_frames"] if "seam_frames" in data.files else None
        names = [str(x) for x in data["joint_names"]] if "joint_names" in data.files else None
        parents = data["joint_parents"] if "joint_parents" in data.files else None

    return pack_live_packet(
        motion,
        fps=fps,
        text=text,
        tag=tag or os.path.splitext(os.path.basename(npz_path))[0],
        model=model,
        append=False,
        segment_index=0,
        total_segments=1,
        seam_frames=seams,
        joint_names=names,
        joint_parents=parents,
    )


def unpack_live_packet(raw_bytes: bytes) -> dict:
    """Decode a binary .npz wire frame safely (`allow_pickle=False`)."""
    if not isinstance(raw_bytes, (bytes, bytearray, memoryview)) or len(raw_bytes) == 0:
        raise ValueError("empty or non-binary live packet")

    try:
        with np.load(io.BytesIO(bytes(raw_bytes)), allow_pickle=False) as data:
            files = set(data.files)
            motion = {k: np.asarray(data[k], dtype=np.float32) for k in MOTION_ARRAY_KEYS if k in files}
            arrays, num_frames, nbjoints = _validate_and_cast_arrays(motion)
            fps = float(data["fps"]) if "fps" in files else 30.0
            text = str(data["text"]) if "text" in files else ""
            tag = str(data["tag"]) if "tag" in files else ""
            model = str(data["model"]) if "model" in files else "core"
            append = bool(data["append"]) if "append" in files else False
            seg_idx = int(data["segment_index"]) if "segment_index" in files else 0
            tot_seg = int(data["total_segments"]) if "total_segments" in files else 1
            sent_ns = int(data["sent_at_ns"]) if "sent_at_ns" in files else 0
            seams = [int(x) for x in data["seam_frames"]] if "seam_frames" in files else []
            names = [str(x) for x in data["joint_names"]] if "joint_names" in files else None
            parents = [int(x) for x in data["joint_parents"]] if "joint_parents" in files else None
    except ValueError:
        raise
    except Exception as exc:
        raise ValueError(f"invalid live motion packet: {exc}") from exc

    if fps <= 0:
        raise ValueError(f"invalid packet fps: {fps}")

    return {
        **arrays,
        "fps": fps,
        "num_frames": num_frames,
        "nbjoints": nbjoints,
        "text": text,
        "tag": tag,
        "model": model,
        "append": append,
        "segment_index": seg_idx,
        "total_segments": tot_seg,
        "sent_at_ns": sent_ns,
        "seam_frames": seams,
        "joint_names": names,
        "joint_parents": parents,
    }


class LiveMotionBuffer:
    """Thread-safe playback state machine for a running live viewer.

    - Fresh clips (`append=False`, or beat 0 of `/choreograph`) replace the
      timeline and reset `frame_idx = 0` so motion starts immediately.
    - Streamed choreography beats (`append=True` with matching joint count)
      extend the active arrays in place without resetting `frame_idx`, so beat 0
      keeps playing smoothly while beats 1..N-1 arrive from the GPU.
    """

    def __init__(self):
        self._lock = threading.Lock()
        self._clip: dict | None = None
        self.frame_idx: int = 0
        self.generation: int = 0

    @property
    def has_clip(self) -> bool:
        with self._lock:
            return self._clip is not None

    def snapshot(self) -> tuple[dict | None, int, int]:
        """Return `(clip_dict, frame_idx, generation)` atomically."""
        with self._lock:
            return self._clip, self.frame_idx, self.generation

    def set_frame(self, idx: int) -> int:
        with self._lock:
            if self._clip is None:
                self.frame_idx = 0
            else:
                self.frame_idx = max(0, min(int(idx), self._clip["num_frames"] - 1))
            return self.frame_idx

    def advance_frame(self, loop: bool = True) -> tuple[dict | None, int]:
        """Advance playback by 1 frame and return `(clip, new_frame_idx)`."""
        with self._lock:
            if self._clip is None:
                return None, 0
            n = self._clip["num_frames"]
            if n <= 1:
                self.frame_idx = 0
            elif self.frame_idx + 1 < n:
                self.frame_idx += 1
            elif loop:
                self.frame_idx = 0
            return self._clip, self.frame_idx

    def apply_packet(self, packet: dict) -> dict:
        """Ingest a decoded packet; return the updated active clip snapshot."""
        with self._lock:
            can_append = (
                bool(packet.get("append"))
                and self._clip is not None
                and self._clip["nbjoints"] == packet["nbjoints"]
            )
            if not can_append:
                clip = dict(packet)
                clip["seam_frames"] = list(packet.get("seam_frames") or [])
                self._clip = clip
                self.frame_idx = 0
                self.generation += 1
                return dict(self._clip)

            prev = self._clip
            seam_at = int(prev["num_frames"])
            merged = dict(prev)
            for key in MOTION_ARRAY_KEYS:
                if key in prev and key in packet:
                    merged[key] = np.concatenate([prev[key], packet[key]], axis=0)
            merged["num_frames"] = seam_at + int(packet["num_frames"])
            seams = list(prev.get("seam_frames") or [])
            seams.append(seam_at)
            merged["seam_frames"] = seams
            prev_txt = str(prev.get("text") or "").strip()
            new_txt = str(packet.get("text") or "").strip()
            if new_txt and new_txt != prev_txt:
                merged["text"] = f"{prev_txt} | {new_txt}" if prev_txt else new_txt
            merged["segment_index"] = int(packet.get("segment_index", 0))
            merged["total_segments"] = int(packet.get("total_segments", 1))
            if packet.get("tag"):
                merged["tag"] = packet["tag"]
            self._clip = merged
            self.generation += 1
            return dict(self._clip)


def _enqueue_latest(queue: asyncio.Queue, item: bytes) -> None:
    """Bounded enqueue on the subscriber's event loop; drops oldest if full."""
    if queue.full():
        try:
            queue.get_nowait()
        except asyncio.QueueEmpty:
            pass
    try:
        queue.put_nowait(item)
    except asyncio.QueueFull:
        pass


class LiveViewerHub:
    """Thread-safe pub/sub hub fanning binary motion packets out to WebSocket viewers."""

    def __init__(self, queue_size: int = 16):
        self._queue_size = max(2, int(queue_size))
        self._lock = threading.Lock()
        self._next_id = 1
        self._subscribers: dict[int, tuple[asyncio.AbstractEventLoop, asyncio.Queue]] = {}
        self._last_packet: bytes | None = None
        self._last_tag: str = ""
        self._last_prompt: str = ""
        self._last_published_at: float | None = None
        self._packets_published: int = 0

    @property
    def viewer_count(self) -> int:
        with self._lock:
            return len(self._subscribers)

    @property
    def last_packet(self) -> bytes | None:
        with self._lock:
            return self._last_packet

    def subscribe(self) -> tuple[int, asyncio.Queue]:
        """Register an async WebSocket subscriber on the running event loop."""
        loop = asyncio.get_running_loop()
        q: asyncio.Queue = asyncio.Queue(maxsize=self._queue_size)
        with self._lock:
            sub_id = self._next_id
            self._next_id += 1
            self._subscribers[sub_id] = (loop, q)
        return sub_id, q

    def unsubscribe(self, sub_id: int) -> None:
        with self._lock:
            self._subscribers.pop(sub_id, None)

    def publish_bytes(
        self,
        packet: bytes,
        *,
        tag: str = "",
        prompt: str = "",
        cache_last: bool = True,
    ) -> int:
        """Broadcast a binary packet from any thread; returns count of notified viewers."""
        with self._lock:
            if cache_last:
                self._last_packet = packet
            if tag:
                self._last_tag = str(tag)
            if prompt:
                self._last_prompt = str(prompt)
            self._last_published_at = time.time()
            self._packets_published += 1
            targets = list(self._subscribers.values())

        delivered = 0
        for loop, q in targets:
            if loop.is_closed():
                continue
            try:
                loop.call_soon_threadsafe(_enqueue_latest, q, packet)
                delivered += 1
            except RuntimeError:
                # Event loop shut down between snapshot and schedule.
                continue
        return delivered

    def publish_motion(
        self,
        motion: dict,
        *,
        fps: float,
        text: str = "",
        tag: str = "",
        model: str = "core",
        append: bool = False,
        segment_index: int = 0,
        total_segments: int = 1,
        seam_frames=None,
        joint_names=None,
        joint_parents=None,
        cache_last: bool = True,
    ) -> int:
        """Pack an ARDY motion dict in memory and broadcast to all live viewers."""
        if "g1" in str(model).lower() and "posed_joints" not in motion and "local_rot_mats" not in motion:
            # Pure MuJoCo qpos models do not emit avatar joint matrices for Character.set_pose.
            return 0
        packet = pack_live_packet(
            motion,
            fps=fps,
            text=text,
            tag=tag,
            model=model,
            append=append,
            segment_index=segment_index,
            total_segments=total_segments,
            seam_frames=seam_frames,
            joint_names=joint_names,
            joint_parents=joint_parents,
        )
        return self.publish_bytes(packet, tag=tag, prompt=text, cache_last=cache_last)

    def cache_full_clip(
        self,
        motion: dict,
        *,
        fps: float,
        text: str = "",
        tag: str = "",
        model: str = "core",
        seam_frames=None,
        joint_names=None,
        joint_parents=None,
    ) -> None:
        """Update the cached replay packet without re-broadcasting to active streams."""
        if "g1" in str(model).lower() and "posed_joints" not in motion and "local_rot_mats" not in motion:
            return
        packet = pack_live_packet(
            motion,
            fps=fps,
            text=text,
            tag=tag,
            model=model,
            append=False,
            segment_index=0,
            total_segments=1,
            seam_frames=seam_frames,
            joint_names=joint_names,
            joint_parents=joint_parents,
        )
        with self._lock:
            self._last_packet = packet
            if tag:
                self._last_tag = str(tag)
            if text:
                self._last_prompt = str(text)

    def status(self) -> dict:
        with self._lock:
            return {
                "connected_viewers": len(self._subscribers),
                "packets_published": self._packets_published,
                "has_cached_clip": self._last_packet is not None,
                "last_tag": self._last_tag,
                "last_prompt": self._last_prompt,
                "last_published_at": self._last_published_at,
            }
