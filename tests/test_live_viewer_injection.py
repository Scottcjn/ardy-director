# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026 Elyan Labs LLC
"""Live viewer injection tests: wire protocol, progressive choreography stream,
FastAPI `/live` WebSocket fan-out, path-traversal guards, and Character adapter.

Runs entirely without a GPU, ARDY install, or live viser server.
"""
import asyncio
import io
import math

import numpy as np
import pytest
import torch
from fastapi.testclient import TestClient

from director_service import service
from director_service.live import (
    LiveMotionBuffer,
    LiveViewerHub,
    normalize_live_ws_url,
    pack_live_npz_file,
    pack_live_packet,
    unpack_live_packet,
)
from scripts import live_viewer


FPS = 30
JOINTS = 27


class _FakeSkeleton:
    bone_order_names = [f"joint_{i}" for i in range(JOINTS)]
    joint_parents = np.array([-1] + [i - 1 for i in range(1, JOINTS)], dtype=np.int64)


class _FakeModel:
    class motion_rep:
        fps = FPS

    class diffusion:
        num_base_steps = 8

    num_frames_per_token = 5
    skeleton = _FakeSkeleton()


def _synthetic_motion(num_frames=12, nbjoints=JOINTS, end_heading_rad=0.0, offset_x=0.0):
    posed = np.zeros((num_frames, nbjoints, 3), dtype=np.float32)
    for f in range(num_frames):
        posed[f, :, 0] = offset_x + f * 0.05
        posed[f, :, 1] = np.linspace(0.0, 1.7, nbjoints, dtype=np.float32)
    global_rot = np.tile(np.eye(3, dtype=np.float32), (num_frames, nbjoints, 1, 1))
    local_rot = global_rot.copy()
    root = posed[:, 0, :].copy()
    contacts = np.zeros((num_frames, 4), dtype=np.float32)
    contacts[::2, 0] = 1.0
    heading = np.zeros((num_frames, 2), dtype=np.float32)
    heading[:, 0] = math.cos(end_heading_rad)
    heading[:, 1] = math.sin(end_heading_rad)
    return {
        "local_rot_mats": local_rot,
        "global_rot_mats": global_rot,
        "posed_joints": posed,
        "root_positions": root,
        "foot_contacts": contacts,
        "global_root_heading": heading,
    }


# ------------------------------------------------------------------ URL helper
@pytest.mark.parametrize(
    ("raw", "replay", "expected"),
    [
        ("http://192.168.0.136:9600", False, "ws://192.168.0.136:9600/live"),
        ("https://ardy.example.com", True, "wss://ardy.example.com/live?replay_last=1"),
        ("ws://localhost:9600/live", False, "ws://localhost:9600/live"),
        ("localhost:9600", True, "ws://localhost:9600/live?replay_last=1"),
    ],
)
def test_normalize_live_ws_url(raw, replay, expected):
    assert normalize_live_ws_url(raw, replay_last=replay) == expected


def test_normalize_live_ws_url_rejects_bad_scheme():
    with pytest.raises(ValueError, match="scheme"):
        normalize_live_ws_url("ftp://localhost:9600")


# --------------------------------------------------------- binary wire framing
def test_pack_and_unpack_roundtrip_preserves_rotations_and_joints():
    m = _synthetic_motion(num_frames=8, nbjoints=27, offset_x=1.25)
    raw = pack_live_packet(
        m,
        fps=30,
        text="A person waves hello.",
        tag="gen_100_abc123",
        model="core",
        append=False,
        segment_index=0,
        total_segments=1,
        joint_names=_FakeSkeleton.bone_order_names,
        joint_parents=_FakeSkeleton.joint_parents,
    )
    assert isinstance(raw, bytes) and len(raw) > 200

    out = unpack_live_packet(raw)
    assert out["num_frames"] == 8
    assert out["nbjoints"] == 27
    assert out["fps"] == pytest.approx(30.0)
    assert out["text"] == "A person waves hello."
    assert out["tag"] == "gen_100_abc123"
    assert out["append"] is False
    assert np.allclose(out["posed_joints"], m["posed_joints"])
    assert np.allclose(out["global_rot_mats"], m["global_rot_mats"])
    assert np.allclose(out["foot_contacts"], m["foot_contacts"])
    assert out["joint_names"][0] == "joint_0"
    assert out["joint_parents"][:3] == [-1, 0, 1]


def test_unpack_rejects_pickled_or_corrupt_bytes():
    buf = io.BytesIO()
    np.savez(buf, posed_joints=np.array([{"evil": object()}], dtype=object))
    with pytest.raises(ValueError):
        unpack_live_packet(buf.getvalue())

    with pytest.raises(ValueError):
        unpack_live_packet(b"not-a-zip-archive")

    with pytest.raises(ValueError):
        unpack_live_packet(b"")


def test_pack_rejects_qpos_without_avatar_joints():
    with pytest.raises(ValueError, match="posed_joints"):
        pack_live_packet({"qpos": np.zeros((10, 34), dtype=np.float32)}, fps=30)


# ---------------------------------------------- progressive timeline buffer
def test_live_buffer_streams_choreography_without_resetting_cursor():
    buf = LiveMotionBuffer()

    beat0 = unpack_live_packet(
        pack_live_packet(
            _synthetic_motion(num_frames=10, offset_x=0.0),
            fps=30, text="A person walks forward.", tag="choreo_1",
            append=False, segment_index=0, total_segments=2,
        )
    )
    buf.apply_packet(beat0)
    for _ in range(6):
        buf.advance_frame(loop=True)
    _, cursor_mid_beat0, _ = buf.snapshot()
    assert cursor_mid_beat0 == 6

    # Beat 1 arrives while beat 0 is already playing at frame 6.
    beat1 = unpack_live_packet(
        pack_live_packet(
            _synthetic_motion(num_frames=8, offset_x=1.5),
            fps=30, text="A person waves.", tag="choreo_1",
            append=True, segment_index=1, total_segments=2,
        )
    )
    merged = buf.apply_packet(beat1)
    clip, cursor_after_append, _ = buf.snapshot()
    assert cursor_after_append == 6, "appending beat 1 must not jump the live playback cursor"
    assert merged["num_frames"] == 18
    assert clip["seam_frames"] == [10]
    assert clip["text"] == "A person walks forward. | A person waves."

    # New standalone prompt (`append=False`) immediately interrupts and starts at frame 0.
    fresh = unpack_live_packet(
        pack_live_packet(
            _synthetic_motion(num_frames=5, offset_x=0.0),
            fps=30, text="A person bows.", tag="gen_2", append=False,
        )
    )
    buf.apply_packet(fresh)
    _, cursor_fresh, _ = buf.snapshot()
    assert cursor_fresh == 0


def test_live_buffer_no_loop_holds_final_pose():
    buf = LiveMotionBuffer()
    pkt = unpack_live_packet(pack_live_packet(_synthetic_motion(num_frames=3), fps=30))
    buf.apply_packet(pkt)
    buf.advance_frame(loop=False)
    buf.advance_frame(loop=False)
    _, idx_end, _ = buf.snapshot()
    assert idx_end == 2
    buf.advance_frame(loop=False)
    _, idx_held, _ = buf.snapshot()
    assert idx_held == 2


# ----------------------------------------- FastAPI WebSocket + service routes
def test_generate_pushes_binary_motion_to_running_websocket_viewer(monkeypatch, tmp_path):
    hub = LiveViewerHub()
    monkeypatch.setattr(service, "live_hub", hub)
    monkeypatch.setattr(service, "OUTPUT_DIR", str(tmp_path))
    monkeypatch.setattr(service, "_get_model", lambda nickname: ("core", _FakeModel()))
    monkeypatch.setattr(
        service,
        "_generate_clip",
        lambda *a, **k: _synthetic_motion(num_frames=30, offset_x=0.4),
    )

    client = TestClient(service.app)
    with client.websocket_connect("/live") as ws:
        assert client.get("/live/status").json()["connected_viewers"] == 1
        assert client.get("/health").json()["live_viewers"] == 1

        ws.send_text("ping")
        assert ws.receive_text() == "pong"

        res = client.post("/generate", json={"prompt": "A person is walking.", "duration": 1.0})
        assert res.status_code == 200
        body = res.json()
        assert body["ok"] is True
        assert body["live_viewers"] == 1

        raw_packet = ws.receive_bytes()
        decoded = unpack_live_packet(raw_packet)
        assert decoded["tag"] == body["tag"]
        assert decoded["text"] == "A person is walking."
        assert decoded["num_frames"] == 30
        assert decoded["nbjoints"] == JOINTS
        assert decoded["global_rot_mats"].shape == (30, JOINTS, 3, 3)

    assert client.get("/live/status").json()["connected_viewers"] == 0


def test_choreograph_streams_each_beat_progressively_and_replays_full_clip(monkeypatch, tmp_path):
    hub = LiveViewerHub()
    monkeypatch.setattr(service, "live_hub", hub)
    monkeypatch.setattr(service, "OUTPUT_DIR", str(tmp_path))
    monkeypatch.setattr(service, "_get_model", lambda nickname: ("core", _FakeModel()))

    gen_order = []

    def fake_gen(model, resolved, prompt, nf, *rest):
        gen_order.append(prompt)
        return _synthetic_motion(num_frames=nf, end_heading_rad=0.25, offset_x=1.0)

    monkeypatch.setattr(service, "_generate_clip", fake_gen)

    client = TestClient(service.app)
    with client.websocket_connect("/live") as ws:
        res = client.post(
            "/choreograph",
            json={
                "steps": [
                    {"prompt": "A person walks forward.", "duration": 0.5},
                    {"prompt": "A person turns left.", "duration": 0.5},
                    {"prompt": "A person waves.", "duration": 0.5},
                ]
            },
        )
        assert res.status_code == 200
        packets = [unpack_live_packet(ws.receive_bytes()) for _ in range(3)]

    assert [p["segment_index"] for p in packets] == [0, 1, 2]
    assert [p["append"] for p in packets] == [False, True, True]
    assert all(p["total_segments"] == 3 for p in packets)

    buf = LiveMotionBuffer()
    for p in packets:
        buf.apply_packet(p)
    merged, _, _ = buf.snapshot()
    assert merged["num_frames"] == 45
    assert merged["seam_frames"] == [15, 30]

    # A late-joining viewer with ?replay_last=1 receives the complete stitched clip immediately.
    with client.websocket_connect("/live?replay_last=1") as ws_late:
        replayed = unpack_live_packet(ws_late.receive_bytes())
        assert replayed["num_frames"] == 45
        assert replayed["append"] is False
        assert replayed["seam_frames"] == [15, 30]


def test_live_inject_endpoint_rejects_traversal_and_pushes_saved_npz(monkeypatch, tmp_path):
    hub = LiveViewerHub()
    monkeypatch.setattr(service, "live_hub", hub)
    monkeypatch.setattr(service, "OUTPUT_DIR", str(tmp_path))

    m = _synthetic_motion(num_frames=6)
    saved_path = tmp_path / "gen_777_deadbe.npz"
    np.savez(saved_path, fps=np.int64(30), text=np.array("saved clip"), **m)

    qpos_only = tmp_path / "g1_888_000000.npz"
    np.savez(qpos_only, fps=np.int64(30), qpos=np.zeros((6, 34), dtype=np.float32))

    client = TestClient(service.app)
    assert client.post("/live/inject/..%5Csecret").status_code == 400
    assert client.post("/live/inject/gen_missing").status_code == 404
    assert client.post("/live/inject/g1_888_000000").status_code == 422

    with client.websocket_connect("/live") as ws:
        r_ok = client.post("/live/inject/gen_777_deadbe")
        assert r_ok.status_code == 200
        assert r_ok.json()["live_viewers"] == 1
        pkt = unpack_live_packet(ws.receive_bytes())
        assert pkt["tag"] == "gen_777_deadbe"
        assert pkt["num_frames"] == 6


def test_pack_live_npz_file_errors_on_missing(tmp_path):
    with pytest.raises(FileNotFoundError):
        pack_live_npz_file(str(tmp_path / "absent.npz"))


# --------------------------- Viewer Character + colored-avatar skin preserving
def test_viewer_adapter_updates_skinned_mesh_vertices_preserving_colored_skin():
    """Character.set_pose must deform vertices in place without replacing the colored skin."""

    class _FakeColoredMesh:
        def __init__(self):
            self.vertices = np.zeros((100, 3), dtype=np.float32)
            # Existing flat-color / vertex-colored avatar skin attributes
            self.color = (230, 95, 55)
            self.face_colors = np.tile(np.array([230, 95, 55, 255], dtype=np.uint8), (60, 1))

    class _FakeCharacter:
        def __init__(self):
            self.skinned_mesh = _FakeColoredMesh()
            self.pose_calls = []

        def set_pose(self, joints_pos, joints_rot, foot_contacts=None):
            assert isinstance(joints_pos, torch.Tensor) and joints_pos.shape == (JOINTS, 3)
            assert isinstance(joints_rot, torch.Tensor) and joints_rot.shape == (JOINTS, 3, 3)
            self.pose_calls.append((joints_pos.clone(), joints_rot.clone(), foot_contacts))
            # Mirror viser_utils.Character.set_pose reassigning skinned_mesh.vertices
            offset = joints_pos[0].numpy()
            self.skinned_mesh.vertices = np.ones((100, 3), dtype=np.float32) + offset

    pkt = unpack_live_packet(pack_live_packet(_synthetic_motion(num_frames=4, offset_x=2.5), fps=30))
    pos, rot, contacts = live_viewer.resolve_motion_tensors(pkt, torch, {})
    ch = _FakeCharacter()
    skin_handle_before = ch.skinned_mesh

    live_viewer.apply_frame_to_character(ch, pos, rot, contacts, frame_idx=2)

    assert len(ch.pose_calls) == 1
    assert ch.skinned_mesh is skin_handle_before, "colored skin mesh handle must not be recreated"
    assert ch.skinned_mesh.color == (230, 95, 55)
    assert np.all(ch.skinned_mesh.face_colors[:, 0] == 230)
    assert ch.skinned_mesh.vertices[0, 0] == pytest.approx(1.0 + 2.5 + 2 * 0.05)


def test_viewer_fk_fallback_when_only_local_rotations_present():
    class _StubSkel:
        def fk(self, local_rot, root_pos):
            t_len, n_j = local_rot.shape[:2]
            pos = root_pos[:, None, :].repeat(1, n_j, 1)
            return local_rot, pos, None

    m = _synthetic_motion(num_frames=5)
    m_local_only = {"local_rot_mats": m["local_rot_mats"], "root_positions": m["root_positions"]}
    pkt = unpack_live_packet(pack_live_packet(m_local_only, fps=30))
    pos, rot, _ = live_viewer.resolve_motion_tensors(pkt, torch, {JOINTS: (_StubSkel, "core_skin")})
    assert pos.shape == (5, JOINTS, 3)
    assert rot.shape == (5, JOINTS, 3, 3)


def test_receive_live_packets_delivers_frames_and_stops():
    raw = pack_live_packet(_synthetic_motion(num_frames=4), fps=30, text="live test", tag="gen_live")
    received = []
    statuses = []
    import threading
    stop_ev = threading.Event()

    class _FakeWS:
        def __init__(self):
            self._sent = False

        async def __aenter__(self):
            return self

        async def __aexit__(self, *exc):
            return False

        async def recv(self):
            if not self._sent:
                self._sent = True
                return raw
            stop_ev.set()
            return "pong"

        async def send(self, msg):
            pass

    asyncio.run(
        live_viewer.receive_live_packets(
            "ws://localhost:9600/live",
            on_packet=received.append,
            on_status=statuses.append,
            stop_event=stop_ev,
            connect_fn=lambda url, **kw: _FakeWS(),
        )
    )
    assert len(received) == 1
    assert received[0]["tag"] == "gen_live"
    assert any("Connected live" in s for s in statuses)


def test_mcp_server_exposes_live_tools(monkeypatch):
    from mcp_server import server as mcp_srv

    class _Resp:
        def __init__(self, code, data):
            self.status_code = code
            self._data = data
            self.text = str(data)

        def json(self):
            return self._data

    monkeypatch.setattr(
        mcp_srv.requests,
        "get",
        lambda url, timeout=15: _Resp(200, {"ok": True, "connected_viewers": 2, "url": url}),
    )
    monkeypatch.setattr(
        mcp_srv.requests,
        "post",
        lambda url, json=None, timeout=180: _Resp(200, {"ok": True, "injected": url}),
    )

    st = mcp_srv.ardy_live_status()
    assert '"connected_viewers": 2' in st
    inj = mcp_srv.ardy_inject_clip("gen_123_abcdef")
    assert "/live/inject/gen_123_abcdef" in inj
