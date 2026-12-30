# Concepts used: the reset / step interface of common reinforcement learning toolkits (Brockman et al. 2016), joint-space
# PD servos with weight compensation, per-pair Coulomb friction.
"""The robot lab: one to five identical OpenArm v2.0 + Wuji Hand 2 workstations.

    from lab import make_lab
    lab = make_lab(stations=2, task="cube", sensors=["fingertip_force", "joint_torque"], seed=0)
    obs = lab.reset()
    obs, reward, done, info = lab.step(actions)            # one 54-vector of joint targets per station
    lab.close()

Every station is its own SuperDex scene in its own coordinates, so a station does not know how many neighbours it has.
The room around it exists only for drawing (room.py, view.py); training never loads it."""
from __future__ import annotations

import multiprocessing as mp
import pickle
from pathlib import Path

import numpy as np

from kin import ARM, CFG, FINGERS, HAND, PAD, SIDES, RobotKin, R_quat, quat_R, rot
from sensors import SPEC, Senses

DT = CFG["physics"]["dt"]
SUB = int(round(1 / (CFG["control"]["rate_hz"] * DT)))
DEFAULT_SENSORS = ("fingertip_force", "joint_position", "joint_torque")


def rest_joints(kin):
    """54 joint targets with both arms parked beside the bench edge and the hands relaxed."""
    r, q = CFG["rest_pose"], kin.q_home.copy()
    for s in SIDES:                                        # fingers forward, thumb up, palms facing each other
        x, y, z = r["wrist_xyz"]
        R = rot([0, 1, 0], np.radians(-r["wrist_pitch_deg"])) @ np.array([[0, 0, -1.0], [0, 1, 0], [1, 0, 0]])
        q, _, _ = kin.ik(s, np.array([x, y if s == "left" else -y, z]), R, q, iters=150)
    return q


class Station:
    """One workstation: robot, bench, the task's objects, senses. All positions in the station's own frame."""

    def __init__(self, task="cube", sensors=DEFAULT_SENSORS, seed=0, index=0):
        import superdex.physics as sdp
        import superdex.robotics as sdr
        from superdex.physics.paths import resolve_asset
        from tasks import TASKS
        self.sdp, self.kin, self.index = sdp, RobotKin(), index
        if not sdp.is_initialized():
            sdp.initialize(num_worker_threads=0)
        self.task = TASKS[task]() if isinstance(task, str) else task
        self.sensors, self.seed0, self.episode = tuple(sensors), int(seed), -1
        self.scene = sdp.create_scene(f"station {index}")
        self.scene.set_gravity([0, 0, CFG["physics"]["gravity"]])
        b = CFG["bench"]
        half = [(b["x"][1] - b["x"][0]) / 2, (b["y"][1] - b["y"][0]) / 2, b["thickness"] / 2]
        self.bench = self.add("bench", box_mesh(half), [half[0] + b["x"][0], half[1] + b["y"][0], b["top_z"] - half[2]], static=True, mu=b["friction"])
        pf = sdr.load_bot_prefab_from_file(str(resolve_asset(CFG["robot"])))
        for i in range(len(pf.links)):
            pf.links[i].has_gravity = False                # the arm controller carries the robot's own weight
        pf.world_from_root = sdp.TransformRT(rotation=[0, 0, 0, 1], translation=[0, 0, CFG["base_z"]])
        self.ctx = sdr.create_context()
        self.bot = sdr.create_bot(self.scene, pf, self.ctx)
        self.art = self.bot.get_articulated_actor()
        self._buf = sdp.DynamicArrayReal(54)
        self.ctrl = self.bot.create_controller("MOCHI_ARTICULATED_POSE")
        c, tracks, arm = CFG["control"], [], 0
        for i in range(len(pf.joints)):
            j = pf.joints[i]
            if j.type != sdp.ArticulatedJointType.REVOLUTE:
                tracks.append(sdp.PoseTrackingParams())
            elif "openarm" in j.name:
                tracks.append(sdp.PoseTrackingParams(stiffness=float(c["arm_stiffness"][arm % 7]), damping=float(c["arm_damping"][arm % 7])))
                arm += 1
            else:
                tracks.append(sdp.PoseTrackingParams(stiffness=c["finger_stiffness"], damping=c["finger_damping"]))
        self.ctrl.set_params(sdr.ControllerMochiArticulatedPoseParams(pose_controller_params=sdp.PoseControllerParams(
            joint_tracking=sdp.DynamicArrayPoseTrackingParams(tracks))))
        self.ctrl.initialize(True)
        self._o, self._t = sdr.ControllerMochiArticulatedPoseObsv(), sdr.ControllerMochiArticulatedPoseTarget()
        self._t.world_from_root = self.art.get_root_transform()
        self.link = {}
        for h in self.art.get_nested_link_actors():
            a = self.scene.get_actor(h)
            self.link[a.get_name().rsplit("/", 1)[-1]] = a
        self.sides = self.task.arms
        self.pads = [((s, f), self.link[f"{s}_{PAD[f]}"]) for s in self.sides for f in FINGERS]
        for _, a in self.pads:
            a.register_query(sdp.QueryType.TOTAL_CONTACT_FORCE)
            if {"tactile_grid", "gel_camera"} & set(self.sensors):
                a.register_query(sdp.QueryType.CONTACT_POINTS)
        self.art.register_query(sdp.QueryType.ARTICULATED_CONTROLLER_FORCE)
        self.q_rest = rest_joints(self.kin)
        self.task.build(self)
        self.seed = None
        self.recording = None

    # ------------------------------------------------------------------ building blocks for tasks
    def add(self, name, mesh, xyz, mass=None, static=False, mu=None):
        """A rigid object from (vertices, triangles). mu: friction against the bench (against the robot: set_friction)."""
        sdp, (v, f) = self.sdp, mesh
        c = sdp.ContactParams()
        c.coulomb_friction_coefficient = float(CFG["bench"]["friction"] if mu is None else mu)
        c.friction_falloff_vel = CFG["physics"]["friction_falloff_speed"]
        kw = {} if static else dict(density=float(mass) / mesh_volume(v, f))
        return self.scene.create_rigid_actor(
            name=name, shape=sdp.create_tri_mesh_shape(coordinates=np.asarray(v, np.float32).ravel(), connectivity=np.asarray(f, np.int32).ravel()),
            is_static=static, contact=c, world_from_local=sdp.TransformRT(rotation=[0, 0, 0, 1], translation=[float(x) for x in xyz]), **kw)

    def set_friction(self, actor, mu):
        """Exact Coulomb friction between an object and every link of the active hands."""
        o = self.sdp.ContactPairParamsOverride()
        o.coulomb_friction_coefficient, o.friction_falloff_vel = float(mu), CFG["physics"]["friction_falloff_speed"]
        for n, a in self.link.items():
            if "_link_" in n and n.split("_link_")[0] in SIDES:
                try:
                    self.scene.set_contact_pair_params_override(a.get_handle(), actor.get_handle(), o)
                except self.sdp.Error:                     # links without a collision shape
                    pass

    def place(self, actor, xyz, yaw=0.0):
        actor.set_root_transform(self.sdp.TransformRT(rotation=[0, 0, float(np.sin(yaw / 2)), float(np.cos(yaw / 2))], translation=[float(x) for x in xyz]))
        actor.set_velocity([0, 0, 0], [0, 0, 0])

    def pose(self, actor):
        t = actor.get_root_transform()
        return np.asarray(t.translation, float), quat_R(np.asarray(t.rotation, float))

    def q(self):
        self.art.get_articulated_pose(self._buf)
        return np.array(self._buf, float)

    def torque(self):
        """What the 54 joint servos push with [N m]."""
        try:
            return np.array(self.art.get_articulated_controller_force(), float)
        except self.sdp.Error:                             # nothing simulated yet
            return np.zeros(54)

    def pad_force_vec(self):
        try:
            return np.array([np.asarray(a.get_contact_force_world(), float) for _, a in self.pads])
        except self.sdp.Error:
            return np.zeros((len(self.pads), 3))

    def pad_force(self):
        return np.linalg.norm(self.pad_force_vec(), axis=1)

    def touching(self, actor):
        """Largest force [N] between an object and any fingertip pad."""
        try:
            return max(float(np.linalg.norm(np.asarray(a.get_contact_force_from_actor_world(actor), float))) for _, a in self.pads)
        except self.sdp.Error:
            return 0.0

    # ------------------------------------------------------------------ the public interface
    def reset(self, seed=None):
        """Start an episode. The same seed gives the same episode, to the last bit."""
        self.episode += 1
        self.seed = int(seed if seed is not None else self.seed0 + 1000 * self.index + self.episode)
        self.rng, self.k = np.random.default_rng([self.seed, 1]), 0
        self.scene.release_all_states()
        self.task.reset(self, np.random.default_rng([self.seed, 0]))
        q = np.clip(self.task.start_joints(self), self.kin.lo, self.kin.hi)
        self.art.set_articulated_pose_from_joints(q.tolist())
        self.art.set_articulated_joint_velocities([0.0] * 54)
        self.cmd = q.copy()
        self._servo(q)
        self.senses = Senses([s for s in self.sensors if not s.endswith("_camera") or s == "gel_camera"], self.sides, self.pads, self.rng, DT)
        self.recording = None
        return self.obs()

    def _servo(self, q):
        self._t.pose_dofs = self.sdp.DynamicArrayReal(q.tolist())
        self.ctrl.compute_output(self._o, self._t)

    def step(self, action=None):
        """One control step (20 ms). action: 54 joint targets [rad]; parked arms ignore theirs."""
        new = self.cmd if action is None else np.asarray(action, float).copy()
        for s in SIDES:
            if s not in self.sides:
                new[ARM[s]], new[HAND[s]] = self.q_rest[ARM[s]], self.q_rest[HAND[s]]
        lim = CFG["control"]["max_joint_step"]
        new = np.clip(self.cmd + np.clip(new - self.cmd, -lim, lim), self.kin.lo, self.kin.hi)
        for i in range(SUB):
            self._servo(self.cmd + (new - self.cmd) * (i + 1) / SUB)
            self.scene.step(DT)
            self.k += 1
            self.senses.sample(self.k, self)
        self.cmd = new
        obs = self.obs()
        reward, done, info = self.task.outcome(self)
        if self.recording is not None:
            self._record(obs, reward)
        return obs, reward, done, dict(info, t=self.t, seed=self.seed)

    @property
    def t(self):
        return self.k * DT

    def obs(self):
        o = self.senses.read(self.k)
        o["task"] = self.task.observe(self)
        o["target"] = self.cmd.copy()
        return o

    def save_state(self):
        """Physics, servo targets, sensor buffers and random stream as bytes."""
        buf = self.sdp.DynamicArrayUint8()
        self.scene.capture_state_to_bytes(buf)
        return pickle.dumps(dict(scene=np.array(buf, np.uint8).tobytes(), cmd=self.cmd, k=self.k, seed=self.seed, rng=self.rng,
                                 ch={n: (c.buf, c.out, c.gain, c.bias) for n, c in self.senses.ch.items()}, task=self.task.state()))

    def load_state(self, blob):
        s = pickle.loads(blob)
        if s["seed"] != self.seed:                         # masses and friction belong to the episode, not to the physics state
            self.reset(s["seed"])
        self.scene.restore_state_from_bytes(np.frombuffer(s["scene"], np.uint8))
        self.cmd, self.k = s["cmd"].copy(), s["k"]
        self.rng.bit_generator.state = s["rng"].bit_generator.state
        for n, c in self.senses.ch.items():
            b, c.out, c.gain, c.bias = s["ch"][n]
            c.buf, c.rng = list(b), self.rng
        self.task.set_state(s["task"])
        return self.obs()

    # ------------------------------------------------------------------ recording
    def record(self):
        """Start recording; finish with save_episode(path)."""
        self.recording = []

    def _record(self, obs, reward):
        r = {f"obs_{k}": np.asarray(v, np.float32) for k, v in obs.items()}
        r |= dict(t=self.t, q=self.q().astype(np.float32), reward=np.float32(reward))
        for n, a in self.task.objects.items():
            p, R = self.pose(a)
            r[f"obj_{n}"] = np.r_[p, R_quat(R)].astype(np.float32)
        self.recording.append(r)

    def save_episode(self, path, **extra):
        rec = {k: np.stack([r[k] for r in self.recording]) for k in self.recording[0]}
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        tmp = Path(path).with_suffix(".tmp.npz")
        np.savez_compressed(tmp, **rec, seed=self.seed, task=self.task.name, station=self.index, **extra)
        tmp.replace(path)
        return rec

    def close(self):
        self.sdp.destroy_scene(self.scene)


# ---------------------------------------------------------------------- several stations
SETUP = None


def _worker(pipe, kw, setup=None):
    if setup:                                              # a module that adds methods to Station (showroom.py)
        __import__(setup)
    st = Station(**kw)
    try:
        while True:
            name, args = pipe.recv()
            if name == "close":
                break
            r = getattr(st, name)
            pipe.send(r(*args) if callable(r) else r)
    except (EOFError, KeyboardInterrupt):
        pass


class Lab:
    """Stations side by side. parallel=True: one process per station (README, "How fast")."""

    def __init__(self, stations, task, sensors, seed, parallel):
        assert 1 <= stations <= CFG["row"]["max_stations"]
        per = sensors if len(sensors) and not isinstance(sensors[0], str) else [sensors] * stations
        kw = [dict(task=task, sensors=tuple(per[i]), seed=seed, index=i) for i in range(stations)]
        self.n, self.parallel = stations, parallel
        if parallel:
            ctx, self.pipes, self.procs = mp.get_context("spawn"), [], []
            for k in kw:
                a, b = ctx.Pipe()
                p = ctx.Process(target=_worker, args=(b, k, SETUP), daemon=True); p.start()
                self.pipes.append(a); self.procs.append(p)
        else:
            self.stations = [Station(**k) for k in kw]

    def call(self, name, args=None):
        """Run a Station method on every station; args: one tuple per station."""
        args = args or [()] * self.n
        if self.parallel:
            for p, a in zip(self.pipes, args):
                p.send((name, a))
            return [p.recv() for p in self.pipes]
        out = []
        for s, a in zip(self.stations, args):
            r = getattr(s, name)
            out.append(r(*a) if callable(r) else r)
        return out

    def reset(self, seeds=None):
        return self.call("reset", [(s,) for s in seeds] if seeds is not None else None)

    def step(self, actions=None):
        """actions: one 54-vector per station. Returns four lists: observations, rewards, done flags, infos."""
        r = self.call("step", [(a,) for a in actions] if actions is not None else None)
        return tuple(list(x) for x in zip(*r))

    def save_state(self):
        return self.call("save_state")

    def load_state(self, blobs):
        return self.call("load_state", [(b,) for b in blobs])

    def record(self):
        self.call("record")

    def save_episodes(self, folder):
        self.call("save_episode", [(str(Path(folder) / f"station{i}.npz"),) for i in range(self.n)])

    def close(self):
        if self.parallel:
            for p in self.pipes:
                p.send(("close", ()))
            for p in self.procs:
                p.join(10)
        else:
            for s in self.stations:
                s.close()


def make_lab(stations=1, task="cube", sensors=DEFAULT_SENSORS, seed=0, parallel=None):
    """stations 1..5; task: name in tasks.TASKS; sensors: names from config/sensors.json, or one
    such list per station."""
    return Lab(stations, task, tuple(sensors), seed, stations > 1 if parallel is None else parallel)


# ---------------------------------------------------------------------- meshes
def box_mesh(half, n=4):
    """Closed box, each face split into n x n squares, so that a face always has enough contact samples."""
    V, F, h = [], [], np.asarray(half, float)
    g = np.linspace(-1, 1, n + 1)
    for ax in range(3):
        for s in (-1, 1):
            i0, (b, c) = len(V), ((ax + 1) % 3, (ax + 2) % 3)
            for x in g:
                for y in g:
                    p = np.zeros(3); p[ax], p[b], p[c] = s, x, y
                    V.append(p * h)
            for i in range(n):
                for j in range(n):
                    a = i0 + i * (n + 1) + j
                    q = [a, a + n + 1, a + n + 2, a + 1]
                    q = q if s > 0 else q[::-1]
                    F += [[q[0], q[1], q[2]], [q[0], q[2], q[3]]]
    V, F = np.array(V), np.array(F)
    u, inv = np.unique(np.round(V, 7), axis=0, return_inverse=True)      # weld the edges
    return u, inv.ravel()[F]


def mesh_volume(v, f):
    a, b, c = (np.asarray(v, float)[np.asarray(f)[:, i]] for i in range(3))
    return float(np.einsum("ij,ij->i", a, np.cross(b, c)).sum() / 6)
