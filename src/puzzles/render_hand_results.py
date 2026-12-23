"""Result videos for the two touch-only fingertip skills: baseline episode, then learned episode.

  1. fingertip GRASP + shaky carry (GraspCarryEnv):  hand-tuned power grasp  vs  learned PPO policy
  2. fingertip TILE SLIDE (FingertipSlideEnv, index + middle):  scripted touch-stop  vs  learned PPO policy

Physics is SuperDex (the same envs and test seeds the policies were evaluated on). Each hand link pose,
the object pose and which hand links touch the object are recorded every 10 ms, then drawn with MuJoCo
(mirror rendering, as in mirror_render.py). Links touching the object are tinted: green = fingertip,
red = knuckle / palm.

  python render_hand_results.py record grasp        # simulate, pick a test seed, save render_cache/hand_results/grasp.npz
  python render_hand_results.py record slide
  python render_hand_results.py frame grasp 0.6     # one PNG at 60 % of the video (check the camera)
  python render_hand_results.py video grasp         # -> ../videos/fingertip_grasp_baseline_vs_learned.mp4
  python render_hand_results.py video slide         # -> ../videos/fingertip_tile_slide_baseline_vs_learned.mp4

Run the record steps one at a time (each starts its own SuperDex scene).
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))
CACHE = HERE / "render_cache" / "hand_results"
VIDEOS = HERE.parent / "videos"
W, H, FPS = 1280, 720, 25
REC_EVERY = 2                    # record every 2nd physics step (200 Hz -> 100 Hz)
PLAY_EVERY = 2                   # draw every 2nd record at 25 fps -> half speed
OUT = {"grasp": "fingertip_grasp_baseline_vs_learned.mp4", "slide": "fingertip_tile_slide_baseline_vs_learned.mp4"}
TOUCH_N = 0.05


# ====================================================================== recording (SuperDex)
class SceneProxy:
    """Wraps the env's SuperDex scene: after every physics step, call a recorder. Physics is unchanged."""

    def __init__(self, real, cb):
        self._real, self._cb = real, cb

    def step(self, dt):
        self._real.step(dt)
        self._cb()

    def __getattr__(self, name):
        return getattr(self._real, name)


class Recorder:
    def __init__(self, env, meshes):
        from fingertip_slide_env import hand_link_class
        self.env = env
        self.links, self.keys, self.cls = [], [], []
        for h in env.art.get_nested_link_actors():
            a = env.scene.get_actor(h)
            base = a.get_name().rsplit("/", 1)[-1]
            if base in meshes:
                self.links.append(a)
                self.keys.append(hash(h))
                self.cls.append(hand_link_class(base))
        self.names = [a.get_name().rsplit("/", 1)[-1] for a in self.links]
        self.key_idx = {k: i for i, k in enumerate(self.keys)}
        self.on, self.n = False, 0
        self.fmax = np.zeros(len(self.links))
        env.scene = SceneProxy(env.scene, self._tick)

    def start(self, obj_fn, neigh_fn, metric_fn):
        self.obj_fn, self.neigh_fn, self.metric_fn = obj_fn, neigh_fn, metric_fn
        self.rows = []
        self.fmax[:] = 0
        self.n = 0
        self.on = True
        self._snap()

    def stop(self):
        self.on = False
        return self.rows

    def _contacts(self):
        obj = self.obj_fn()
        okey = hash(obj.get_handle())
        try:
            pts = obj.get_contact_points_world()
        except self.env.sdp.Error:
            return
        for p in pts:
            ka, kb = hash(p.actor_a), hash(p.actor_b)
            other = kb if ka == okey else ka
            i = self.key_idx.get(other)
            if i is not None:
                self.fmax[i] = max(self.fmax[i], float(np.linalg.norm(np.asarray(p.force, float))))

    def _tick(self):
        if not self.on:
            return
        self._contacts()
        self.n += 1
        if self.n % REC_EVERY == 0:
            self._snap()

    def _snap(self):
        pos = np.array([np.asarray(a.get_root_transform().translation, float) for a in self.links])
        quat = np.array([np.asarray(a.get_root_transform().rotation, float) for a in self.links])
        o = self.obj_fn().get_center_of_mass_transform()
        obj = np.r_[np.asarray(o.translation, float), np.asarray(o.rotation, float)]
        neigh = []
        for a in self.neigh_fn():
            m = a.get_center_of_mass_transform()
            neigh.append(np.r_[np.asarray(m.translation, float), np.asarray(m.rotation, float)])
        self.rows.append(dict(t=self.env.t, pos=pos, quat=quat, obj=obj, neigh=np.array(neigh).reshape(-1, 7),
                              force=self.fmax.copy(), m=np.asarray(self.metric_fn(), float)))
        self.fmax[:] = 0


def hand_meshes(env):
    pf = env.prefab
    return {pf.links[i].name: Path(pf.links[i].render_model_file) for i in range(len(pf.links)) if pf.links[i].render_model_file}


def run_episode(env, rec, policy, reset_kw, obj_fn, neigh_fn, metric_fn):
    if hasattr(policy, "reset"):
        policy.reset()
    obs, _ = env.reset(**reset_kw)
    rec.start(obj_fn, neigh_fn, metric_fn)
    done = trunc = False
    while not (done or trunc):
        obs, r, done, trunc, info = env.step(policy(env, obs))
    rows = rec.stop()
    return rows, info


def pack(rows, info, extra):
    return dict(t=np.array([r["t"] for r in rows]), pos=np.array([r["pos"] for r in rows]),
                quat=np.array([r["quat"] for r in rows]), obj=np.array([r["obj"] for r in rows]),
                neigh=np.array([r["neigh"] for r in rows]), force=np.array([r["force"] for r in rows]),
                m=np.array([r["m"] for r in rows]), info=json.dumps({**info, **extra}, default=float))


def record_grasp(max_seeds):
    import grasp_carry_env as gce
    from grasp_carry_env import POWER, GraspCarryEnv, cube_tilt, scripted
    from train_grasp import rl_policy
    env = GraspCarryEnv(seed=0)
    meshes = hand_meshes(env)
    for a in env.cubes.values():
        a.register_query(env.sdp.QueryType.CONTACT_POINTS)
    rec = Recorder(env, meshes)
    pols = {"base": scripted(POWER), "rl": rl_policy(HERE / "runs" / "grasp" / "best")}

    def metrics():
        cp, cq = env._cube_state()
        slip = np.nan
        if env.grasp_offset is not None:
            slip = np.linalg.norm((cp - env.grasp_point()) - env.grasp_offset) * 100
        F, _ = env.contacts()
        return [env._phase(env.t), np.degrees(cube_tilt(cq)), slip, (cp[2] - env.c0[2]) * 100, F[5]]

    chosen = None
    for i in range(max_seeds):
        seed = 70000 + i                                    # the same fixed test seeds as train_grasp.evaluate
        res = {}
        for k, pol in pols.items():
            rows, info = run_episode(env, rec, pol, dict(seed=seed), lambda: env.cube, lambda: [], metrics)
            res[k] = (rows, info, dict(size=env.size, seed=seed))
        b, l = res["base"][1], res["rl"][1]
        print(f"seed {seed}: baseline {'OK' if b['success'] else 'fail'} (held {b['held']}, tips {b['tip_grasp']}, "
              f"tilt {b['tilt_deg']:.1f}, slip {b['drift_cm']:.2f})  learned {'OK' if l['success'] else 'fail'} "
              f"(tilt {l['tilt_deg']:.1f}, slip {l['drift_cm']:.2f})", flush=True)
        if not b["success"] and l["success"] and b["held"]:     # a held-but-failed baseline shows the difference best
            chosen = res
            break
        if chosen is None and not b["success"] and l["success"]:
            chosen = res
    save(chosen, meshes, rec.names, "grasp", dict(residual=gce.RESIDUAL))


def record_slide(max_seeds):
    from fingertip_slide_env import FingertipSlideEnv, tile_yaw_deg
    from fingertip_slide_scripted import touch_stop
    from train_fingertip import POSE, rl_policy
    env = FingertipSlideEnv(seed=0, pose=POSE)
    meshes = hand_meshes(env)
    rec = Recorder(env, meshes)
    pols = {"base": touch_stop(), "rl": rl_policy(HERE / "runs" / "fingertip_slide" / "best")}

    def metrics():
        p, q = env._tile_state()
        err = p[:2] - env.goal
        return [env._phase(env.t), float((p[:2] - env.c0[:2]) @ env.d) * 100, float(err @ env.perp) * 100,
                tile_yaw_deg(q), np.linalg.norm(err) * 100]

    chosen = None
    for i in range(max_seeds):
        seed, d = 70000 + i, i % 4                          # the same fixed test episodes as train_fingertip.evaluate
        res = {}
        for k, pol in pols.items():
            rows, info = run_episode(env, rec, pol, dict(seed=seed, options=dict(pose=POSE, dir=d)),
                                     lambda: env.tile, lambda: env.neigh, metrics)
            res[k] = (rows, info, dict(seed=seed, dir_k=d, d=env.d.tolist(), perp=env.perp.tolist(),
                                       c0=env.c0.tolist(), goal=env.goal.tolist()))
        b, l = res["base"][1], res["rl"][1]
        print(f"seed {seed} dir {d}: baseline {'OK' if b['success'] else 'fail'} (err {b['pos_err_cm']:.2f} cm, yaw {b['yaw_deg']:+.1f})"
              f"  learned {'OK' if l['success'] else 'fail'} (err {l['pos_err_cm']:.2f} cm, yaw {l['yaw_deg']:+.1f})", flush=True)
        if not b["success"] and l["success"]:
            chosen = res
            break
    save(chosen, meshes, rec.names, "slide", {})


def save(chosen, meshes, names, task, extra):
    if chosen is None:
        raise SystemExit("no seed where the baseline fails and the learned policy succeeds")
    CACHE.mkdir(parents=True, exist_ok=True)
    for k, (rows, info, ex) in chosen.items():
        np.savez_compressed(CACHE / f"{task}_{k}.npz", **pack(rows, info, {**ex, **extra}))
    (CACHE / f"{task}_meta.json").write_text(json.dumps(dict(names=names, meshes={n: str(meshes[n]) for n in names}), indent=2))
    print("saved", CACHE, task, {k: v[2] for k, v in chosen.items()})


# ====================================================================== rendering (MuJoCo)
def font(n):
    from PIL import ImageFont
    for f in ("arialbd.ttf", "arial.ttf"):
        try:
            return ImageFont.truetype(f, n)
        except OSError:
            pass
    return ImageFont.load_default()


def mjq(q):
    return [q[3], q[0], q[1], q[2]]


class Scene:
    def __init__(self, task, ep_info):
        import mujoco
        from mirror_render import build_model, convert_meshes
        self.mj = mujoco
        self.task = task
        meta = json.loads((CACHE / f"{task}_meta.json").read_text())
        self.names = meta["names"]
        parts = convert_meshes({f"wuji_{n}": Path(p) for n, p in meta["meshes"].items()})
        extra = ""
        if task == "grasp":
            s = ep_info["size"] / 2
            extra = (f'<body name="obj" mocap="true"><geom type="box" size="{s} {s} {s}" rgba="0.20 0.45 0.85 1" '
                     f'contype="0" conaffinity="0" material="robot"/></body>')
        else:
            from fingertip_slide_env import TILE
            import openarm_pick_place as opp
            hx, hy, hz = TILE / 2
            extra = (f'<body name="obj" mocap="true"><geom type="box" size="{hx} {hy} {hz}" rgba="0.95 0.62 0.15 1" '
                     f'contype="0" conaffinity="0" material="robot"/></body>')
            for k in range(2):
                extra += (f'<body name="n{k}" mocap="true"><geom type="box" size="{hx} {hy} {hz}" rgba="0.55 0.58 0.62 1" '
                          f'contype="0" conaffinity="0" material="robot"/></body>')
            g, c = ep_info["goal"], ep_info["c0"]
            z = opp.TABLE_Z + 0.0007
            extra += (f'<geom type="box" size="{hx + 0.003} {hy + 0.003} 0.0006" pos="{g[0]} {g[1]} {z}" rgba="0.15 0.8 0.3 0.55" contype="0" conaffinity="0"/>'
                      f'<geom type="box" size="{hx + 0.002} {hy + 0.002} 0.0005" pos="{c[0]} {c[1]} {z - 0.0002}" rgba="1 1 1 0.35" contype="0" conaffinity="0"/>')
        self.model = build_model(parts, cube_rgba=(0, 0, 0, 0), extra_bodies=extra)
        self.data = mujoco.MjData(self.model)
        m = self.model
        self.mocap = {m.body(i).name: m.body_mocapid[i] for i in range(m.nbody) if m.body_mocapid[i] >= 0}
        self.data.mocap_pos[self.mocap["cube"]] = [0, 0, -5]
        self.geoms = []                           # per recorded link: its geom ids
        for n in self.names:
            b = m.body(f"wuji_{n}")
            self.geoms.append(list(range(b.geomadr[0], b.geomadr[0] + b.geomnum[0])))
        self.rgba0 = m.geom_rgba.copy()
        self.r = mujoco.Renderer(m, H, W)
        self.r_small = mujoco.Renderer(m, 270, 400)
        from fingertip_slide_env import hand_link_class
        self.cls = [hand_link_class(n) for n in self.names]

    def set(self, ep, i):
        d = self.data
        for j, n in enumerate(self.names):
            k = self.mocap[f"wuji_{n}"]
            d.mocap_pos[k], d.mocap_quat[k] = ep["pos"][i, j], mjq(ep["quat"][i, j])
        o = ep["obj"][i]
        d.mocap_pos[self.mocap["obj"]], d.mocap_quat[self.mocap["obj"]] = o[:3], mjq(o[3:])
        for k in range(ep["neigh"].shape[1]):
            nb = ep["neigh"][i, k]
            d.mocap_pos[self.mocap[f"n{k}"]], d.mocap_quat[self.mocap[f"n{k}"]] = nb[:3], mjq(nb[3:])
        # tint the links touching the object: whole fingertip green, knuckle / palm red
        rgba = self.rgba0.copy()
        f = ep["force"][i]
        tip_fingers = {self.cls[j][1] for j in range(len(f)) if f[j] > TOUCH_N and self.cls[j][0] == "tip"}
        for j, (c, finger) in enumerate(self.cls):
            if c == "tip" and finger in tip_fingers:
                for g in self.geoms[j]:
                    rgba[g] = [0.15, 0.85, 0.30, 1]
            elif c != "tip" and f[j] > TOUCH_N:
                bad = c == "palm" or self.task == "slide"
                for g in self.geoms[j]:
                    rgba[g] = [0.95, 0.15, 0.10, 1] if bad else [1.0, 0.60, 0.10, 1]
        self.model.geom_rgba[:] = rgba
        self.mj.mj_forward(self.model, self.data)

    def render(self, cam, small=False):
        r = self.r_small if small else self.r
        r.update_scene(self.data, camera=cam)
        return r.render()


def touching(cls, names, f, task):
    """What touches the object: fingertips (good), other finger segments, palm.
    Slide: any knuckle / palm contact breaks the rule. Grasp: only the palm breaks it (env criterion)."""
    good, other, bad = [], [], []
    for j, (c, finger) in enumerate(cls):
        if f[j] <= TOUCH_N:
            continue
        if c == "tip":
            lab, lst = f"{finger} fingertip", good
        elif c == "palm":
            lab, lst = "palm", bad
        else:
            seg = "middle" if names[j].endswith("_middle") else "proximal"
            lab = f"{finger} {seg} segment"
            lst = bad if task == "slide" else other
        if lab not in lst:
            lst.append(lab)
    return good, other, bad


def free_cam(lookat, dist, az, el):
    import mujoco
    c = mujoco.MjvCamera()
    c.type = mujoco.mjtCamera.mjCAMERA_FREE
    c.lookat[:] = lookat
    c.distance, c.azimuth, c.elevation = dist, az, el
    return c


GRASP_PHASES = ["reach down", "grasp (fingers close)", "lift", "fast shaky carry", "hold"]
SLIDE_PHASES = ["reach: fingertips down behind the tile", "draw the tile one cell", "hold", "release + lift"]
METHOD = {"grasp": {"base": "BASELINE: hand-tuned power grasp (fixed pose)",
                    "rl": "LEARNED: PPO policy, touch + joint angles only"},
          "slide": {"base": "BASELINE: scripted fingertip draw + touch stop",
                    "rl": "LEARNED: PPO residual policy, touch + joint angles only"}}
TITLE = {"grasp": "FINGERTIP GRASP + SHAKY CARRY  (Wuji Hand 2, SuperDex physics)",
         "slide": "FINGERTIP TILE SLIDE  (index + middle fingertips, Wuji Hand 2, SuperDex physics)"}


def grasp_cam(ep, i, small=False):
    # follow the cube (smoothed), close, from the thumb side and slightly below the palm so the fingertips show
    j0 = max(0, i - 15)
    look = ep["obj"][j0:i + 1, :3].mean(axis=0)
    if small:
        return free_cam(look, 0.30, 180, -12)            # from the front: the finger pads on the far face
    return free_cam(look + [0, 0, 0.005], 0.30, 90, -8)


def slide_cam(info, ep, i, small=False):
    import openarm_pick_place as opp
    d = np.array(info["d"])
    c = (np.array(info["c0"][:2]) + np.array(info["goal"][:2])) / 2
    look = np.r_[c, opp.TABLE_Z + 0.02]
    az = np.degrees(np.arctan2(d[1], d[0]))        # looking along the pull: at the fingertip pads on the tile's far face
    if small:
        return free_cam(look, 0.30, az + 135, -22)   # side view: the other fingers curled away, thumb tucked
    return free_cam(look, 0.28, az + 45, -26)


def fail_reason(task, info):
    if task == "grasp":
        if not info["held"]:
            return "dropped the cube"
        r = []
        if not info["tip_grasp"]:
            r.append("not a fingertip grasp")
        if info["tilt_deg"] >= 10:
            r.append(f"cube tilted {info['tilt_deg']:.0f} deg (limit 10)")
        if info["drift_cm"] >= 1.5:
            r.append(f"slipped {info['drift_cm']:.1f} cm (limit 1.5)")
        return ", ".join(r)
    if info.get("failed"):
        return info["failed"]
    r = []
    if info["pos_err_cm"] >= 0.8:
        r.append(f"off target by {info['pos_err_cm']:.1f} cm (limit 0.8)")
    if abs(info["yaw_deg"]) >= 8:
        r.append(f"tile twisted {abs(info['yaw_deg']):.0f} deg (limit 8)")
    if info["tilt_deg"] >= 5:
        r.append("tile tilted")
    if not info["only_fingertips"]:
        r.append("knuckle / palm touched the tile")
    if info["neighbour_moved_mm"] >= 4:
        r.append("pushed a neighbour")
    return ", ".join(r)


def success_note(task, info):
    if task == "grasp":
        return f"held by the fingertips, tilt {info['tilt_deg']:.0f} deg, slip {info['drift_cm']:.1f} cm"
    return f"on target ({info['pos_err_cm']:.1f} cm), twist {abs(info['yaw_deg']):.1f} deg, fingertips only"


def overlay(task, key, ep, info, i, frame, inset, scene, final):
    from PIL import Image, ImageDraw
    im = Image.fromarray(frame)
    d = ImageDraw.Draw(im)
    d.rectangle([0, 0, W, 78], fill=(0, 0, 0))
    d.text((16, 8), TITLE[task], fill=(255, 255, 255), font=font(24))
    col = (255, 190, 80) if key == "base" else (110, 200, 255)
    d.text((16, 44), METHOD[task][key], fill=col, font=font(22))
    seed = f"test episode seed {info['seed']}   0.5x speed   t = {ep['t'][i]:.2f} s"
    d.text((W - 16 - d.textlength(seed, font=font(16)), 50), seed, fill=(170, 170, 170), font=font(16))
    # inset view
    im.paste(Image.fromarray(inset), (W - 416, 94))
    d.rectangle([W - 417, 93, W - 15, 365], outline=(255, 255, 255))
    d.text((W - 410, 98), "second view", fill=(255, 255, 255), font=font(14))
    # status panel
    m = ep["m"][i]
    phases = GRASP_PHASES if task == "grasp" else SLIDE_PHASES
    x0, y0 = 16, 94
    d.rectangle([x0, y0, x0 + 430, y0 + 210], fill=(0, 0, 0))
    d.text((x0 + 12, y0 + 8), "phase: " + phases[min(int(m[0]), len(phases) - 1)], fill=(255, 255, 255), font=font(18))
    good, other, bad = touching(scene.cls, scene.names, ep["force"][i], task)
    d.text((x0 + 12, y0 + 40), "touching the " + ("cube:" if task == "grasp" else "tile:"), fill=(200, 200, 200), font=font(17))
    d.text((x0 + 12, y0 + 64), ", ".join(good) if good else "-", fill=(60, 220, 100), font=font(17))
    if bad:
        d.text((x0 + 12, y0 + 88), "NOT ALLOWED: " + ", ".join(bad), fill=(255, 80, 60), font=font(17))
    elif other:
        d.text((x0 + 12, y0 + 88), "also: " + ", ".join(other), fill=(255, 170, 60), font=font(17))
    else:
        d.text((x0 + 12, y0 + 88), "no palm contact" if task == "grasp" else "no knuckle / palm contact", fill=(150, 150, 150), font=font(17))
    if task == "grasp":
        tilt, slip, h = m[1], m[2], m[3]
        d.text((x0 + 12, y0 + 120), f"cube tilt {tilt:4.1f} deg   (end: < 10)", fill=(255, 80, 60) if tilt >= 10 else (220, 220, 220), font=font(17))
        s = "-" if np.isnan(slip) else f"{slip:4.2f} cm"
        d.text((x0 + 12, y0 + 146), f"slip in the hand {s}   (end: < 1.5)", fill=(220, 220, 220), font=font(17))
        d.text((x0 + 12, y0 + 172), f"cube height {h:5.1f} cm", fill=(220, 220, 220), font=font(17))
    else:
        moved, lat, yaw, err = m[1], m[2], m[3], m[4]
        d.text((x0 + 12, y0 + 120), f"tile moved {moved:4.1f} of 5.0 cm", fill=(220, 220, 220), font=font(17))
        d.text((x0 + 12, y0 + 146), f"distance to target {err:4.2f} cm   (< 0.8)", fill=(220, 220, 220), font=font(17))
        d.text((x0 + 12, y0 + 172), f"tile twist {abs(yaw):4.1f} deg   (< 8)", fill=(255, 80, 60) if abs(yaw) >= 8 else (220, 220, 220), font=font(17))
    # legend
    d.rectangle([16, H - 40, 760 if task == "grasp" else 640, H - 10], fill=(0, 0, 0))
    d.rectangle([26, H - 32, 42, H - 18], fill=(40, 215, 75))
    d.text((48, H - 35), "fingertip touching", fill=(230, 230, 230), font=font(16))
    if task == "grasp":
        d.rectangle([210, H - 32, 226, H - 18], fill=(255, 150, 25))
        d.text((232, H - 35), "other finger segment", fill=(230, 230, 230), font=font(16))
        d.rectangle([420, H - 32, 436, H - 18], fill=(240, 40, 25))
        d.text((442, H - 35), "palm touching (not allowed)", fill=(230, 230, 230), font=font(16))
    else:
        d.rectangle([220, H - 32, 236, H - 18], fill=(240, 40, 25))
        d.text((242, H - 35), "knuckle / palm touching (not allowed)", fill=(230, 230, 230), font=font(16))
    if final:
        ok = bool(info["success"])
        txt = "SUCCESS" if ok else "FAIL"
        note = success_note(task, info) if ok else fail_reason(task, info)
        bw = max(300, int(d.textlength(note, font=font(20))) + 40)
        bx = (W - bw) // 2
        d.rectangle([bx, H - 150, bx + bw, H - 56], fill=(30, 140, 60) if ok else (170, 40, 40))
        d.text(((W - d.textlength(txt, font=font(40))) // 2, H - 146), txt, fill=(255, 255, 255), font=font(40))
        d.text(((W - d.textlength(note, font=font(20))) // 2, H - 92), note, fill=(255, 255, 255), font=font(20))
    return np.asarray(im)


def card(lines, sub=None):
    from PIL import Image, ImageDraw
    im = Image.new("RGB", (W, H), (20, 22, 26))
    d = ImageDraw.Draw(im)
    y = 150
    for txt, size, col in lines:
        d.text(((W - d.textlength(txt, font=font(size))) // 2, y), txt, fill=col, font=font(size))
        y += int(size * 1.7)
    return np.asarray(im)


def cards(task):
    res = json.loads((HERE / "runs" / ("grasp" if task == "grasp" else "fingertip_slide") / "comparison.json").read_text())
    res = res.get("results", res)
    W_, G, Y, B = (255, 255, 255), (170, 170, 170), (255, 190, 80), (110, 200, 255)
    if task == "grasp":
        b, l = res["hand-tuned power grasp"], res["learned (PPO, touch only)"]
        intro = [(TITLE[task].split("  (")[0], 40, W_),
                 ("Close the fingers on a cube by touch, lift it, carry it on a fast, shaky arm path.", 22, G),
                 ("Success = held between thumb and fingertips (no palm), tilt < 10 deg, slip < 1.5 cm.", 22, G),
                 ("The policy never sees the cube: it feels it through 5 fingertip pads + palm.", 22, G),
                 ("First the hand-tuned power grasp, then the learned policy, same test episode.", 22, W_)]
        outro = [("Result on 24 fixed test episodes", 36, W_),
                 (f"hand-tuned power grasp:  {b['success'] * 100:.0f} % success   (tilt {b['tilt_deg']:.0f} deg, slip {b['drift_cm']:.1f} cm)", 26, Y),
                 (f"learned touch policy:  {l['success'] * 100:.1f} % success   (tilt {l['tilt_deg']:.1f} deg, slip {l['drift_cm']:.1f} cm)", 26, B),
                 ("PPO, 0.2M steps, touch + joint angles only (no cube pose)", 20, G)]
    else:
        b, l = res["scripted + touch stop"], res["learned (PPO, touch only)"]
        intro = [(TITLE[task].split("  (")[0], 40, W_),
                 ("Draw a puzzle tile one cell towards the palm with the index + middle fingertips.", 22, G),
                 ("Success = within 8 mm of the target cell, twist < 8 deg, neighbours unmoved,", 22, G),
                 ("and ONLY fingertips ever touch the tile (no fist, no knuckles, no palm).", 22, G),
                 ("First the scripted touch-stop baseline, then the learned policy, same test episode.", 22, W_)]
        outro = [("Result on 24 fixed test episodes (all 4 pull directions)", 34, W_),
                 (f"scripted touch-stop:  {b['success'] * 100:.0f} % success   (twist {b['abs_yaw_deg']:.1f} deg, error {b['pos_err_cm']:.2f} cm)", 26, Y),
                 (f"learned touch policy:  {l['success'] * 100:.0f} % success   (twist {l['abs_yaw_deg']:.1f} deg, error {l['pos_err_cm']:.2f} cm)", 26, B),
                 (f"fingertips only in {l['only_tips'] * 100:.0f} % of learned episodes (0 knuckle / palm contacts)", 20, G)]
    return card(intro), card(outro)


def load(task):
    eps = {}
    for k in ("base", "rl"):
        z = np.load(CACHE / f"{task}_{k}.npz")
        eps[k] = ({n: z[n] for n in z.files if n != "info"}, json.loads(str(z["info"])))
    return eps


def frames(task, scene, eps):
    """Yield video frames: intro card, baseline episode, learned episode, result card."""
    intro, outro = cards(task)
    for _ in range(int(FPS * 4.5)):
        yield intro
    for key in ("base", "rl"):
        ep, info = eps[key]
        n = len(ep["t"])
        idx = list(range(0, n, PLAY_EVERY))
        last = None
        for i in idx + [n - 1] * int(FPS * 2.0):
            final = i == n - 1 and last == n - 1
            last = i
            scene.set(ep, i)
            cam = grasp_cam(ep, i) if task == "grasp" else slide_cam(info, ep, i)
            cs = grasp_cam(ep, i, True) if task == "grasp" else slide_cam(info, ep, i, True)
            yield overlay(task, key, ep, info, i, scene.render(cam), scene.render(cs, True), scene, final)
    for _ in range(int(FPS * 4.5)):
        yield outro


def video(task, frac=None):
    import imageio.v2 as imageio
    eps = load(task)
    scene = Scene(task, eps["base"][1])
    if frac is not None:          # one PNG for checking the camera
        all_f = list(range(1))
        gen = frames(task, scene, eps)
        # count frames cheaply: intro + episodes + outro
        n_ep = sum(len(range(0, len(e[0]["t"]), PLAY_EVERY)) + int(FPS * 2.0) for e in eps.values())
        target = int(FPS * 4.5 + frac * n_ep)
        for k, f in enumerate(gen):
            if k == target:
                out = CACHE / f"{task}_frame_{int(frac * 100):02d}.png"
                imageio.imwrite(out, f)
                print("saved", out)
                return
        return
    VIDEOS.mkdir(exist_ok=True)
    out = VIDEOS / OUT[task]
    wr = imageio.get_writer(out, fps=FPS, quality=8, macro_block_size=8)
    n = 0
    for f in frames(task, scene, eps):
        wr.append_data(f)
        n += 1
    wr.close()
    print(f"saved {out} ({n} frames, {n / FPS:.1f} s)")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["record", "frame", "video"])
    ap.add_argument("task", choices=["grasp", "slide"])
    ap.add_argument("frac", nargs="?", type=float, default=0.5, help="frame: position in the episodes, 0..1")
    ap.add_argument("--max-seeds", type=int, default=24)
    a = ap.parse_args()
    if a.cmd == "record":
        (record_grasp if a.task == "grasp" else record_slide)(a.max_seeds)
    elif a.cmd == "frame":
        video(a.task, a.frac)
    else:
        video(a.task)


if __name__ == "__main__":
    main()
