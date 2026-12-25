#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026 Elyan Labs LLC
"""Live-injection viser viewer for ARDY Director.

Starts an ARDY `viser.ViserServer` session once in neutral ground pose, keeps a
persistent WebSocket open to the ARDY Director service (`/live`), and plays
directed clips and progressive choreography beats in real time as they are
generated — with no manual `.npz` file load and no disk round-trip.

Per-frame updates go through `ardy.viz.viser_utils.Character.set_pose(...)`,
which deforms and reassigns `skinned_mesh.vertices` in place, so the existing
colored-avatar skin (`CoreSkin` / `SOMASkin` / custom flat-color rig) stays
intact across every frame and every new prompt.

Examples:
    # On the ARDY host (inside ~/ardy's venv):
    python scripts/live_viewer.py --director http://localhost:9600 --port 2334

    # Pointed at a remote Director host, replaying the latest clip on connect:
    python scripts/live_viewer.py --director http://192.168.0.136:9600 --replay-last
"""
import argparse
import asyncio
import os
import sys
import threading
import time

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from director_service.live import (  # noqa: E402
    LiveMotionBuffer,
    normalize_live_ws_url,
    unpack_live_packet,
)

JOINT_COUNTS_BY_SKELETON = {
    "core": 27,
    "soma30": 30,
    "g1": 34,
    "soma": 77,
}


def parse_rgb(value: str | None) -> tuple[int, int, int] | None:
    """Parse an optional `R,G,B` color override (0-255 each)."""
    if value is None or not value.strip():
        return None
    parts = [p.strip() for p in value.split(",")]
    if len(parts) != 3:
        raise ValueError(f"expected R,G,B color tuple, got {value!r}")
    rgb = tuple(int(p) for p in parts)
    if any(c < 0 or c > 255 for c in rgb):
        raise ValueError(f"RGB channels must be in 0..255, got {rgb}")
    return rgb  # type: ignore[return-value]


def resolve_motion_tensors(packet: dict, torch_mod, skeleton_by_nbjoints: dict):
    """Turn a decoded numpy live packet into torch `(joints_pos, joints_rot, foot_contacts)`.

    Matches upstream `nv-tlabs/ardy/scripts/visualize.py::load_motion`: uses
    `posed_joints` and `global_rot_mats` directly when present, and falls back
    to `skeleton.fk(local_rot_mats, root_positions)` if either is omitted.
    """
    def _t(key):
        arr = packet.get(key)
        return torch_mod.from_numpy(np.asarray(arr, dtype=np.float32)) if arr is not None else None

    joints_pos = _t("posed_joints")      # [T, J, 3]
    joints_rot = _t("global_rot_mats")   # [T, J, 3, 3]

    if joints_pos is None or joints_rot is None:
        local_rot_mats = _t("local_rot_mats")
        root_positions = _t("root_positions")
        if local_rot_mats is None or root_positions is None:
            raise ValueError("live packet has neither posed_joints+global_rot_mats nor local_rot_mats+root_positions")
        nbj = int(local_rot_mats.shape[1])
        if nbj not in skeleton_by_nbjoints:
            raise ValueError(f"unsupported joint count {nbj}; expected one of {sorted(skeleton_by_nbjoints)}")
        skeleton_cls, _ = skeleton_by_nbjoints[nbj]
        fk_rot, fk_pos, _ = skeleton_cls().fk(local_rot_mats, root_positions)
        if joints_pos is None:
            joints_pos = fk_pos
        if joints_rot is None:
            joints_rot = fk_rot

    foot_contacts = _t("foot_contacts")
    return joints_pos, joints_rot, foot_contacts


def apply_frame_to_character(character, joints_pos, joints_rot, foot_contacts, frame_idx: int) -> None:
    """Pose `character` at `frame_idx` via ARDY's `Character.set_pose` (`skinned_mesh.vertices`)."""
    n_frames = int(joints_pos.shape[0])
    idx = max(0, min(int(frame_idx), n_frames - 1))
    contacts = foot_contacts[idx] if foot_contacts is not None else None
    character.set_pose(joints_pos[idx], joints_rot[idx], contacts)


async def receive_live_packets(
    ws_url: str,
    on_packet,
    on_status=None,
    stop_event: threading.Event | None = None,
    connect_fn=None,
    reconnect_delay: float = 0.75,
    max_reconnect_delay: float = 5.0,
) -> None:
    """Maintain a reconnecting WebSocket subscription to Director's `/live` stream."""
    if connect_fn is None:
        import websockets
        connect_fn = websockets.connect

    delay = reconnect_delay
    while stop_event is None or not stop_event.is_set():
        try:
            if on_status:
                on_status(f"Connecting to `{ws_url}`...")
            async with connect_fn(ws_url, max_size=64 * 1024 * 1024) as ws:
                delay = reconnect_delay
                if on_status:
                    on_status(f"Connected live to `{ws_url}` — waiting for directed motion")
                while stop_event is None or not stop_event.is_set():
                    try:
                        msg = await asyncio.wait_for(ws.recv(), timeout=15.0)
                    except asyncio.TimeoutError:
                        await ws.send("ping")
                        continue
                    if isinstance(msg, (bytes, bytearray, memoryview)):
                        pkt = unpack_live_packet(bytes(msg))
                        on_packet(pkt)
        except asyncio.CancelledError:
            break
        except Exception as exc:
            if stop_event is not None and stop_event.is_set():
                break
            if on_status:
                on_status(f"Disconnected (`{type(exc).__name__}: {exc}`) — retrying in {delay:.1f}s")
            await asyncio.sleep(delay)
            delay = min(max_reconnect_delay, delay * 1.6)


def parse_args(argv=None):
    parser = argparse.ArgumentParser(
        description="Run a live viser viewer that plays directed motion straight from ARDY Director."
    )
    parser.add_argument(
        "--director",
        type=str,
        default=os.environ.get("DIRECTOR_URL", "http://localhost:9600"),
        help="ARDY Director base URL or ws://.../live endpoint (default: $DIRECTOR_URL or http://localhost:9600)",
    )
    parser.add_argument("--host", type=str, default="0.0.0.0", help="Viser bind host (default: 0.0.0.0)")
    parser.add_argument("--port", type=int, default=2334, help="Viser server port (default: 2334)")
    parser.add_argument(
        "--skeleton",
        choices=sorted(JOINT_COUNTS_BY_SKELETON),
        default="core",
        help="Initial idle avatar rig before the first clip arrives (default: core = 27-joint colored skin)",
    )
    parser.add_argument("--fps", type=float, default=None, help="Optional playback FPS override")
    parser.add_argument(
        "--no-loop",
        action="store_true",
        help="Hold the final pose after a clip finishes instead of looping until the next prompt arrives",
    )
    parser.add_argument(
        "--replay-last",
        action="store_true",
        help="Immediately fetch and play the most recent clip cached on the Director service upon connect",
    )
    parser.add_argument(
        "--mesh-color",
        type=str,
        default=None,
        help="Optional R,G,B override (0-255) for simple single-color meshes; omit to keep the existing skin colors",
    )
    return parser.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    mesh_rgb = parse_rgb(args.mesh_color)
    ws_url = normalize_live_ws_url(args.director, replay_last=args.replay_last)

    import torch
    import viser
    from ardy.skeleton import (
        CoreSkeleton27,
        G1Skeleton34,
        SOMASkeleton30,
        SOMASkeleton77,
    )
    from ardy.viz.viser_utils import Character

    skeleton_by_nbjoints = {
        27: (CoreSkeleton27, "core_skin"),
        30: (SOMASkeleton30, "soma_skin"),
        34: (G1Skeleton34, "g1_stl"),
        77: (SOMASkeleton77, "soma_skin"),
    }

    def create_character(server: viser.ViserServer, nbjoints: int) -> Character:
        if nbjoints not in skeleton_by_nbjoints:
            raise ValueError(
                f"Unsupported joint count {nbjoints}; expected one of {sorted(skeleton_by_nbjoints)}"
            )
        skeleton_cls, mesh_mode = skeleton_by_nbjoints[nbjoints]
        skeleton = skeleton_cls()
        try:
            ch = Character(
                "motion",
                server,
                skeleton,
                create_skeleton_mesh=True,
                create_skinned_mesh=True,
                visible_skeleton=False,
                visible_skinned_mesh=True,
                mesh_mode=mesh_mode,
            )
            if mesh_rgb is not None and ch.skinned_mesh is not None and hasattr(ch.skinned_mesh, "color"):
                ch.skinned_mesh.color = mesh_rgb
            return ch
        except Exception as exc:
            print(f"Could not create skinned mesh ({exc}); falling back to skeleton view")
            return Character(
                "motion",
                server,
                skeleton,
                create_skeleton_mesh=True,
                create_skinned_mesh=False,
                visible_skeleton=True,
            )

    server = viser.ViserServer(host=args.host, port=args.port, label="ARDY Live Director Viewer")
    server.scene.set_up_direction("+y")
    server.scene.add_grid(
        "/grid",
        width=20.0,
        height=20.0,
        wxyz=viser.transforms.SO3.from_x_radians(-np.pi / 2.0).wxyz,
        position=(0.0, 0.0001, 0.0),
        fade_distance=20.0,
        infinite_grid=True,
    )

    @server.on_client_connect
    def _(client: viser.ClientHandle) -> None:
        client.camera.position = (3.0, 2.0, 3.0)
        client.camera.look_at = (0.0, 1.0, 0.0)

    init_nbj = JOINT_COUNTS_BY_SKELETON[args.skeleton]
    character_box = {"character": create_character(server, init_nbj), "nbjoints": init_nbj}
    buffer = LiveMotionBuffer()
    tensor_cache: dict = {"generation": -1, "pos": None, "rot": None, "contacts": None}
    updating_slider = {"busy": False}

    gui_status = server.gui.add_markdown(f"**Stream:**Connecting to `{ws_url}`...")
    gui_info = server.gui.add_markdown("**Prompt:** *(standing by for directed motion)*")
    gui_playing = server.gui.add_checkbox("Playing", initial_value=True)
    gui_loop = server.gui.add_checkbox("Loop current clip", initial_value=not args.no_loop)
    gui_frame = server.gui.add_slider("Frame", min=0, max=1, step=1, initial_value=0)
    gui_show_mesh = server.gui.add_checkbox("Show Mesh", initial_value=True)
    gui_show_skeleton = server.gui.add_checkbox(
        "Show Skeleton",
        initial_value=character_box["character"].skinned_mesh is None,
    )

    def _sync_tensors_if_needed(clip: dict, gen: int) -> bool:
        if gen == tensor_cache["generation"] and tensor_cache["pos"] is not None:
            return True
        pos, rot, contacts = resolve_motion_tensors(clip, torch, skeleton_by_nbjoints)
        nbj = int(pos.shape[1])
        if nbj != character_box["nbjoints"]:
            old_ch = character_box["character"]
            if hasattr(old_ch, "clear"):
                old_ch.clear()
            elif getattr(old_ch, "skeleton_mesh", None) is not None:
                old_ch.skeleton_mesh.clear()
            if getattr(old_ch, "skinned_mesh", None) is not None:
                server.scene.remove_by_name(old_ch.skinned_mesh.name)
            character_box["character"] = create_character(server, nbj)
            character_box["nbjoints"] = nbj
            character_box["character"].set_skinned_mesh_visibility(gui_show_mesh.value)
            character_box["character"].set_skeleton_visibility(gui_show_skeleton.value)

        tensor_cache["generation"] = gen
        tensor_cache["pos"] = pos
        tensor_cache["rot"] = rot
        tensor_cache["contacts"] = contacts
        gui_frame.max = max(1, int(pos.shape[0]) - 1)
        seg_total = int(clip.get("total_segments", 1))
        seg_idx = int(clip.get("segment_index", 0))
        seg_badge = f" (beat {seg_idx + 1}/{seg_total})" if seg_total > 1 else ""
        gui_info.content = (
            f"**Prompt:** {clip.get('text') or '(untitled)'}{seg_badge}  \n"
            f"**Tag:** `{clip.get('tag') or 'live'}` — {int(pos.shape[0])} frames @ {clip['fps']:g} fps"
        )
        return True

    def _on_packet(pkt: dict) -> None:
        buffer.apply_packet(pkt)
        gui_playing.value = True

    def _on_status(msg: str) -> None:
        gui_status.content = f"**Stream:** {msg}"

    @gui_frame.on_update
    def _(_event) -> None:
        if updating_slider["busy"]:
            return
        idx = buffer.set_frame(int(gui_frame.value))
        clip, _, gen = buffer.snapshot()
        if clip is not None and _sync_tensors_if_needed(clip, gen):
            apply_frame_to_character(
                character_box["character"],
                tensor_cache["pos"],
                tensor_cache["rot"],
                tensor_cache["contacts"],
                idx,
            )

    @gui_show_mesh.on_update
    def _(_event) -> None:
        character_box["character"].set_skinned_mesh_visibility(gui_show_mesh.value)

    @gui_show_skeleton.on_update
    def _(_event) -> None:
        character_box["character"].set_skeleton_visibility(gui_show_skeleton.value)

    stop_event = threading.Event()
    ws_thread = threading.Thread(
        target=lambda: asyncio.run(
            receive_live_packets(ws_url, _on_packet, _on_status, stop_event=stop_event)
        ),
        daemon=True,
    )
    ws_thread.start()

    print(f"Live viewer running at http://localhost:{args.port} (subscribed to {ws_url}) — Ctrl+C to stop")

    next_tick = time.perf_counter()
    try:
        while True:
            clip, frame_idx, gen = buffer.snapshot()
            fps = float(args.fps) if args.fps is not None else (float(clip["fps"]) if clip else 30.0)
            if clip is not None:
                _sync_tensors_if_needed(clip, gen)
                apply_frame_to_character(
                    character_box["character"],
                    tensor_cache["pos"],
                    tensor_cache["rot"],
                    tensor_cache["contacts"],
                    frame_idx,
                )
                updating_slider["busy"] = True
                try:
                    gui_frame.value = min(frame_idx, int(gui_frame.max))
                finally:
                    updating_slider["busy"] = False
                if gui_playing.value:
                    buffer.advance_frame(loop=bool(gui_loop.value))

            next_tick += 1.0 / max(1.0, fps)
            delay = next_tick - time.perf_counter()
            if delay > 0:
                time.sleep(delay)
            else:
                next_tick = time.perf_counter()
    except KeyboardInterrupt:
        stop_event.set()


if __name__ == "__main__":
    main()
