"""Replay recorded pick-and-place demos in Rerun (light, scrubbable 3D viewer).

Turns each data/episode_XXXX.npz into a Rerun recording with:
  - the real FR3 arm + Robotiq 2F-85 meshes moving through the episode
  - the cube, the table, pick/place markers and the gripper's path
  - plots: gripper command, cube height, arm joint angles, task phase

Rerun replays what was recorded; it does not run physics. You can rotate/zoom
the view, scrub or play the timeline, hide/show parts and click to inspect.

Usage (SuperDex venv):
  python replay.py                     # open episode 0 in the Rerun viewer
  python replay.py --episode 7         # a different demo
  python replay.py --save              # write replays/episode_0000.rrd (open later: rerun file.rrd)
  python replay.py --all --save        # convert every demo to .rrd
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path

os.environ.setdefault("SUPERDEX_ASSETS_PATH", os.path.abspath(os.path.join(__file__, "../../../superdex/project_superdex/assets")))

import numpy as np  # noqa: E402
import rerun as rr  # noqa: E402
import rerun.blueprint as rrb  # noqa: E402
import superdex.physics as sdp  # noqa: E402
import superdex.robotics as sdr  # noqa: E402
from superdex.physics.paths import resolve_asset  # noqa: E402

from pick_place import (BLOCK, BOT_ASSET, TABLE_THICK, TABLE_X, TABLE_Y, TABLE_Z,  # noqa: E402
                        load_bot)

HERE = Path(__file__).resolve().parent
# .glb meshes are glTF (Y-up); the sim and the Rerun scene are Z-up -> rotate +90 deg about X.
YUP_TO_ZUP = rr.Transform3D(quaternion=[0.7071067811865476, 0.0, 0.0, 0.7071067811865476])
ASSETS = Path(os.environ["SUPERDEX_ASSETS_PATH"])
BLOCK_GLB = ASSETS / "prefabs/box_and_blocks/render/block_red.glb"
RENDER_DIRS = {"fr3_": ASSETS / "bots/arms/fr3_v2", "2f_85_": ASSETS / "bots/grippers/2f_85"}
PHASES = ["approach", "descend", "close", "lift", "carry", "lower", "release", "retreat"]


def link_meshes():
    """Map link name -> render .glb path, read from the robot's .superdex_bot files."""
    import json
    meshes = {}
    for prefix, folder in RENDER_DIRS.items():
        bot_file = next(folder.glob("*.superdex_bot"))
        for link in json.loads(bot_file.read_text())["links"]:
            if "renderModel" in link:
                meshes[link["name"]] = folder / link["renderModel"]
    return meshes


class Kinematics:
    """Kinematic copy of the robot: joints in -> world pose of every link out."""

    def __init__(self):
        self.scene = sdp.create_scene("replay kinematics")
        self.ctx = sdr.create_context()
        _, self.bot = load_bot(self.scene, self.ctx, TABLE_Z)
        self.arm = self.bot.get_articulated_actor()
        self.links = {}
        for h in self.arm.get_nested_link_actors():
            a = self.scene.get_actor(h)
            self.links[a.get_name().split("/")[-1]] = a

    def link_poses(self, joints):
        self.arm.set_articulated_pose_from_joints(np.asarray(joints, dtype=float).tolist())
        out = {}
        for name, a in self.links.items():
            tf = a.get_root_transform()
            out[name] = (np.asarray(tf.translation, float), np.asarray(tf.rotation.tolist(), float))
        return out

    def close(self):
        sdr.destroy_bot(self.scene, self.bot)


def blueprint():
    return rrb.Blueprint(
        rrb.Horizontal(
            rrb.Spatial3DView(name="Scene", origin="/world"),
            rrb.Vertical(
                rrb.TimeSeriesView(name="Gripper (0=open, 1=closed)", origin="/plots/gripper"),
                rrb.TimeSeriesView(name="Cube height above table [cm]", origin="/plots/cube_height"),
                rrb.TimeSeriesView(name="Arm joints [rad]", origin="/plots/joints"),
                rrb.TextDocumentView(name="Episode", origin="/info"),
            ),
            column_shares=[3, 2],
        ),
        collapse_panels=True,
    )


def log_static_scene(ep, meshes):
    rr.log("/world", rr.ViewCoordinates.RIGHT_HAND_Z_UP, static=True)
    cx, cy = (TABLE_X[0] + TABLE_X[1]) / 2, (TABLE_Y[0] + TABLE_Y[1]) / 2
    rr.log("/world/table", rr.Boxes3D(
        centers=[[cx, cy, TABLE_Z - TABLE_THICK / 2]],
        half_sizes=[[(TABLE_X[1] - TABLE_X[0]) / 2, (TABLE_Y[1] - TABLE_Y[0]) / 2, TABLE_THICK / 2]],
        colors=[[150, 110, 75]], fill_mode="solid"), static=True)
    rr.log("/world/markers", rr.Points3D(
        [ep["info_pick"], ep["info_place"]], radii=0.008, colors=[[230, 80, 60], [60, 200, 90]],
        labels=["pick", "place"]), static=True)
    for name, glb in meshes.items():
        rr.log(f"/world/robot/{name}/mesh", rr.Asset3D(path=glb), YUP_TO_ZUP, static=True)
    rr.log("/world/cube/mesh", rr.Asset3D(path=BLOCK_GLB), YUP_TO_ZUP, static=True)
    ok = "SUCCESS" if bool(ep["info_success"]) else "FAILED"
    rr.log("/info", rr.TextDocument(
        f"## {ok}\n\n"
        f"* pick: `{np.round(ep['info_pick'], 3).tolist()}`\n"
        f"* place: `{np.round(ep['info_place'], 3).tolist()}`\n"
        f"* final placement error: **{float(ep['info_place_error']) * 100:.1f} cm**\n"
        f"* frames: {len(ep['t'])} at 20 Hz", media_type=rr.MediaType.MARKDOWN), static=True)
    for j in range(7):
        rr.log(f"/plots/joints/j{j + 1}", rr.SeriesLines(names=f"joint {j + 1}"), static=True)


def replay(path: Path, kin: Kinematics, meshes, save_dir: Path | None, spawn: bool):
    ep = np.load(path)
    rr.init("arm-vla pick & place", recording_id=path.stem, spawn=False)
    if save_dir:
        save_dir.mkdir(parents=True, exist_ok=True)
        rr.save(save_dir / f"{path.stem}.rrd", default_blueprint=blueprint())
    elif spawn:
        rr.spawn(default_blueprint=blueprint())
    log_static_scene(ep, meshes)

    has_quat = "block_quat" in ep.files and len(ep["block_quat"]) == len(ep["t"])
    trail = []
    for i, t in enumerate(ep["t"]):
        rr.set_time("time", duration=float(t))
        for name, (pos, quat) in kin.link_poses(ep["joints"][i]).items():
            if name in meshes:
                rr.log(f"/world/robot/{name}", rr.Transform3D(translation=pos, quaternion=quat))
        if has_quat:
            rr.log("/world/cube", rr.Transform3D(translation=ep["block_origin"][i], quaternion=ep["block_quat"][i]))
        else:   # older recordings: centre only, assume upright
            rr.log("/world/cube", rr.Transform3D(translation=ep["block"][i] - BLOCK / 2))
        trail.append(ep["tcp"][i])
        rr.log("/world/gripper_path", rr.LineStrips3D([trail], colors=[[80, 160, 255]], radii=0.002))
        rr.log("/world/command", rr.Points3D([ep["act_tcp"][i]], radii=0.006, colors=[[255, 200, 0]]))
        rr.log("/plots/gripper", rr.Scalars(float(ep["act_grip"][i])))
        rr.log("/plots/cube_height", rr.Scalars(float((ep["block"][i][2] - TABLE_Z - BLOCK / 2) * 100)))
        for j in range(7):
            rr.log(f"/plots/joints/j{j + 1}", rr.Scalars(float(ep["joints"][i][j])))
        rr.log("/info/phase", rr.TextLog(PHASES[int(ep["phase"][i])]))
    return save_dir / f"{path.stem}.rrd" if save_dir else None


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--episode", type=int, default=0)
    ap.add_argument("--all", action="store_true", help="convert every episode in data/")
    ap.add_argument("--save", action="store_true", help="write .rrd files to replays/ instead of opening the viewer")
    ap.add_argument("--data", type=Path, default=HERE / "data")
    args = ap.parse_args()

    files = sorted(args.data.glob("episode_*.npz")) if args.all else [args.data / f"episode_{args.episode:04d}.npz"]
    if not files or not files[0].exists():
        raise SystemExit(f"No recordings found ({files[:1]}). Run pick_place.py first.")

    meshes = link_meshes()
    sdp.initialize(num_worker_threads=0)
    kin = Kinematics()
    try:
        for f in files:
            out = replay(f, kin, meshes, HERE / "replays" if args.save else None, spawn=not args.save)
            print(f"{f.name}: {'saved ' + str(out) if out else 'sent to Rerun viewer'}")
    finally:
        kin.close()
        sdp.shutdown()


if __name__ == "__main__":
    main()
