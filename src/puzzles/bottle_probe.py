"""Milestone probes for the bottle task (bottle_pour_env.py).

  python bottle_probe.py thread          # M1: cap thread under a pure torque, water settle, speed
  python bottle_probe.py water           # M1: water calibration (drops per glass, fill), speed
"""
import os
import sys
import time

import numpy as np

import bottle_pour_env as bp
from grasp_carry_env import DT


def place_bottle(s):
    s.set_bottle(np.r_[bp.BOTTLE_XY, bp.TABLE_Z + 0.0003], np.eye(3))
    s.thread_snap()
    pb, Rb = s.bottle_tf()
    s.water.seed(pb, Rb)


def thread():
    s = bp.BottleScene(seed=0, n_drops=420, with_hands=False)
    place_bottle(s)
    print(f"bottle mass {s.bottle.get_mass()*1000:.0f} g (lump {s.m_lump*1000:.0f} g), drops {s.water.n}", flush=True)
    t0 = time.perf_counter()
    s.physics(200)                                       # settle 1 s
    print(f"settle 1 s: {time.perf_counter()-t0:.1f} s wall; counts {s.water.counts()}; theta {np.degrees(s.th_theta):.1f}", flush=True)
    for tq in (0.02, 0.08):
        s.cap.set_external_forces_on_dofs([3, 4, 5], [0.0, 0.0, tq])
        th0 = s.th_theta
        t0 = time.perf_counter()
        for k in range(8):
            s.physics(50)
            pc, _ = s.cap_tf()
            pb, _ = s.bottle_tf()
            print(f"  torque {tq}: t {0.25*(k+1):.2f} s theta {np.degrees(s.th_theta):7.1f} deg rise {1000*(pc[2]-pb[2]-bp.Z_MOUTH):5.2f} mm "
                  f"free {s.th_free} bottle turn {np.degrees(np.arctan2(s.bottle_tf()[1][1,0], s.bottle_tf()[1][0,0])):6.1f} deg "
                  f"counts {s.water.counts()}", flush=True)
            if s.th_free:
                break
        print(f"  wall {time.perf_counter()-t0:.1f} s", flush=True)
    s.cap.clear_external_forces()



def water():
    """Calibration: drops per glass level, bottle fill level; a kinematic pour (no hands) for flow behaviour."""
    s = bp.BottleScene(seed=0, n_drops=420, with_hands=False)
    place_bottle(s)
    w = s.water
    pb, Rb = s.bottle_tf()
    zl = (w.x - pb) @ Rb
    print(f"bottle: {w.n} drops, top of water {np.percentile(zl[:, 2], 97)*100:.1f} cm (inner body to 13.6 cm, mouth 18.9)", flush=True)
    # glass capacity: rain drops into the glass, measure the level
    g = np.array([bp.GLASS_XY[0], bp.GLASS_XY[1], bp.TABLE_Z])
    for n in (150, 300):
        s.set_bottle([3.0, 3.0, 1.2], np.eye(3))         # out of the way
        w.x[:] = [9.0, 9.0, 9.0]
        w.v[:] = 0
        w.inb[:] = False
        w.ing[:] = False
        k = 0
        for i in range(-3, 4):
            for j in range(-3, 4):
                for h in range(40):
                    if k < n and i * i + j * j <= 9:
                        w.x[k] = g + [i * 0.0102, j * 0.0102, 0.02 + h * 0.0104]
                        k += 1
        for _ in range(4):
            s.physics(100)
        zg = w.x[:k, 2] - bp.TABLE_Z
        print(f"glass with {n} drops: in glass {w.ing.sum()}, level (95th pct centre + r) {(np.percentile(zg[w.ing[:k]], 95) + bp.RP)*100:.1f} cm "
              f"of {bp.G_H*100:.0f} cm, spilled {w.counts()['spilled']}", flush=True)


def pour_kin(tilt_deg="110", T="5"):
    """Open bottle (no cap), teleported along a tilt path with the mouth over the glass; flow vs tilt."""
    import time
    s = bp.BottleScene(seed=0, n_drops=420, with_hands=False)
    place_bottle(s)
    s.th_free = True
    for c in s.th_cons:
        c.set_stiffness(0.0)
    s.set_cap([3.3, 3.0, 1.0], np.eye(3))
    s.water.cap_on = False
    s.thread_update = lambda: None
    tilt, T = np.radians(float(tilt_deg)), float(T)
    g = np.array([bp.GLASS_XY[0], bp.GLASS_XY[1], bp.TABLE_Z + bp.G_H + float(os.environ.get('PK_H', 0.02))])
    n = int(T / 0.005)
    t0 = time.perf_counter()
    axis_dir = (g[:2] - bp.BOTTLE_XY) / np.linalg.norm(g[:2] - bp.BOTTLE_XY)
    g[:2] -= axis_dir * float(os.environ.get('PK_BACK', 0.015))
    # tilt about the horizontal axis perpendicular to the pour direction
    ax = np.array([-axis_dir[1], axis_dir[0], 0.0])
    s.water.cap_on = True
    for k in range(-200, n + 400):
        if k == 0:
            s.water.cap_on = False
        a = tilt * bp.smooth(min(1.0, max(0, k) / n))
        from scipy.spatial.transform import Rotation
        R = Rotation.from_rotvec(-ax * a).as_matrix() if False else Rotation.from_rotvec(ax * a).as_matrix()
        if (R[:, 2][:2] @ axis_dir) < 0:
            R = Rotation.from_rotvec(-ax * a).as_matrix()
        p = g + [0, 0, 0.17 * max(0.0, np.cos(a))] - R @ [0, 0, bp.Z_MOUTH]
        s.bottle.set_center_of_mass_transform(s.sdp.TransformRT(rotation=bp.mat_to_quat(R).tolist(), translation=(p + R @ s.b_com).tolist()))
        s.bottle.set_velocity([0.0] * 3, [0.0] * 3)
        if k == -200:                                   # moved there: re-seed the water in place, at rest
            s.water.seed(p, R)
        s.physics(1)
        if k % 100 == 0 and k >= 0:
            w = s.water
            sp = (~w.inb) & (~w.ing)
            d = w.x[sp] - [bp.GLASS_XY[0], bp.GLASS_XY[1], bp.TABLE_Z]
            if sp.any():
                print("   spilled at r from glass axis [cm]:", np.round(np.percentile(np.hypot(d[:, 0], d[:, 1]) * 100, [10, 50, 90]), 1), "along pour dir", np.round(np.percentile(d[:, :2] @ axis_dir * 100, [10, 50, 90]), 1))
            print(f"t {k*0.005:4.1f} tilt {np.degrees(a):5.1f} {s.water.counts()} fill {s.water.fill_pct():.0f} % wall {time.perf_counter()-t0:.0f} s", flush=True)


# ---------------------------------------------------------------------------------------------- left-hand grasp search
L_ORIENT = {
    "A": np.column_stack([[0, 0, 1], [0, 1, 0], [-1, 0, 0]]).astype(float),   # from the +y side: palm -y, fingers +x, thumb up
    "B": np.column_stack([[0, 0, 1], [-1, 0, 0], [0, -1, 0]]).astype(float),  # from the robot side: palm +x, fingers +y, thumb up
}
L_OPEN_Q = [0.4, 0.0, 0.0, 0.0] + [0.2, 0.0, 0.2, 0.1] * 4
CURL_AWAY = [1.2, 0.0, 1.3, 0.9]
L_CLAW_OPEN = [0.6, -0.30, 0.0, 0.0] + [0.7, 0.0, 0.1, 0.05] * 3 + CURL_AWAY
L_CLOSES = {
    "E": [1.40, -0.50, 0.30, 0.30] + [1.30, 0.0, 1.10, 0.80] * 3 + CURL_AWAY,     # the whiteboard eraser claw
    "E2": [1.40, -0.50, 0.30, 0.30] + [1.10, 0.0, 1.10, 0.80] * 3 + CURL_AWAY,
    "E3": [1.20, -0.30, 0.30, 0.30] + [1.30, 0.0, 0.80, 0.60] * 3 + CURL_AWAY,
    "C1": [1.2, 0.3, 0.3, 0.3] + [0.9, 0.0, 0.9, 0.6] * 4,
    "C2": [1.0, 0.6, 0.2, 0.2] + [0.7, 0.0, 1.1, 0.8] * 4,
    "C3": [1.4, 0.0, 0.4, 0.4] + [1.1, 0.0, 0.7, 0.5] * 4,
}


def l_grip_place(s, orient, dp, a, zg):
    R = L_ORIENT[orient[0]]
    if len(orient) > 1:                                      # e.g. "A+20/-10": roll about the fingers, pitch about the palm normal
        ro, pi_ = (float(x) for x in orient[1:].split("/"))
        R = bp.rot_x(np.radians(ro)) @ bp.rot_y(0.0) @ R
        n0 = -R[:, 1]
        c, s_ = np.cos(np.radians(pi_)), np.sin(np.radians(pi_))
        K = np.array([[0, -n0[2], n0[1]], [n0[2], 0, -n0[0]], [-n0[1], n0[0], 0]])
        R = (np.eye(3) + s_ * K + (1 - c) * K @ K) @ R
    pb, Rb = s.bottle_tf()
    C = pb + [0, 0, zg]
    n, f = -R[:, 1], -R[:, 2]
    gp = C - (dp - 0.04) * n - a * f
    return gp, R, n


def one_lgrasp(s, orient, dp, a, close, zg=0.085, extra=0.10, verbose=False):
    L, Rh = s.L, s.R
    s.set_bottle(np.r_[bp.BOTTLE_XY, bp.TABLE_Z + 0.0003], np.eye(3))
    s.thread_snap()
    pb, Rb = s.bottle_tf()
    s.water.seed(pb, Rb)
    s.water_active = False
    s._wref = None
    gp, R, n = l_grip_place(s, orient, dp, a, zg)
    back = gp - 0.06 * n
    q_open = L_CLAW_OPEN if close.startswith("E") else L_OPEN_Q
    s.hold_bottle = (pb.copy(), Rb.copy())
    for H, p, Rr, q in ((L, back, R, q_open), (Rh, [0.25, -0.35, bp.TABLE_Z + 0.35], bp.R_ROT0, np.zeros(20))):
        H.set_stiffness(bp.OPEN_STIFF)
        H.teleport_wrist(np.asarray(p) - Rr @ H.grasp_local, bp.mat_to_quat(Rr))
        s.command(H, p, Rr, q)
        H.gc = None
    rec = None
    if os.environ.get("REC"):
        rec = bp.Recorder(s, every=10)
    s.physics(40)
    for k in range(1, 21):                                   # approach
        s.command(L, back + (gp - back) * bp.smooth(k / 20), R)
        s.physics(10)
    s.caption = "close"
    fingers = ("thumb", "index", "middle", "ring") if close.startswith("E") else ("thumb", "index", "middle", "ring", "pinky")
    s.start_close(L, q_open, L_CLOSES[close], fingers, extra=extra)
    while not L.gc["done"]:
        s.physics(10)
    L.set_stiffness(bp.GRIP_STIFF)
    s.physics(60)
    s.hold_bottle = None
    s.physics(20)
    c = s.object_contacts(s.bottle, s.bottle_key, L)
    wp, Rw = L.wrist_tf()
    ref = Rw.T @ (s.bottle_tf()[0] - wp)
    first = dict(L.gc["first"])
    s.caption = "lift"
    for k in range(1, 21):                                    # lift 6 cm in 1 s
        s.command(L, gp + [0, 0, 0.06 * bp.smooth(k / 20)], R)
        s.physics(10)
    s.physics(100)
    c2 = s.object_contacts(s.bottle, s.bottle_key, L)
    wp, Rw = L.wrist_tf()
    slip = 1000 * np.linalg.norm(Rw.T @ (s.bottle_tf()[0] - wp) - ref)
    lift = 100 * (s.bottle_tf()[0][2] - bp.TABLE_Z)
    tips = {k: round(float(v[2]), 1) for k, v in c2["tips"].items()}
    tilt = np.degrees(np.arccos(np.clip(s.bottle_tf()[1][2, 2], -1, 1)))
    print(f"   tilt {tilt:.0f} deg")
    if rec is not None:
        rec.save(os.environ["REC"])
        s.on_step = None
    print(f"{orient} dp {dp*100:.1f} a {a*100:+.1f} {close}: first {first} | grip tip {c['tip']:.1f} kn {c['knuckle']:.1f} palm {c['palm']:.1f} | "
          f"lifted: bottle z {lift:.1f} cm slip {slip:.1f} mm tip {c2['tip']:.1f} kn {c2['knuckle']:.1f} palm {c2['palm']:.1f} tips {tips} kn {dict((k, round(v, 1)) for k, v in c2['kn_links'].items())}", flush=True)
    return dict(slip=slip, lift=lift, tip=c2["tip"], kn=c2["knuckle"], palm=c2["palm"])


def lgrasp(orients="A,B", closes="C1,C2,C3", dps="0.055,0.065", aas="-0.03,-0.01", extras="0.25,0.45"):
    import time
    t0 = time.perf_counter()
    s = bp.BottleScene(seed=0, n_drops=380)
    for o in orients.split(","):
        for dp in map(float, dps.split(",")):
            for a in map(float, aas.split(",")):
                for c in closes.split(","):
                    for ex in map(float, extras.split(",")):
                        print(f"extra {ex}: ", end="")
                        one_lgrasp(s, o, dp, a, c, extra=ex)
    print(f"wall {time.perf_counter() - t0:.0f} s", flush=True)


def fk_sweep(side="L"):
    """Fingertip pad positions + pad normals in the wrist frame over a joint grid (free air, stiff fingers)."""
    import itertools
    import json
    s = bp.BottleScene(seed=0, n_drops=10)
    H = s.L if side == "L" else s.R
    O = s.R if side == "L" else s.L
    s.command(O, [0.2, -0.6 if side == "L" else 0.6, 1.3], bp.R_ROT0, np.zeros(20))
    O.teleport_wrist(np.array([0.2, -0.6 if side == "L" else 0.6, 1.3]) - bp.R_ROT0 @ O.grasp_local, bp.mat_to_quat(bp.R_ROT0))
    R0 = np.eye(3)
    p0 = np.array([0.0, 0.6, 1.4])
    H.teleport_wrist(p0, bp.mat_to_quat(R0))
    H.gp_t = None
    for c in H.cons:
        pass
    H.set_stiffness(60.0)
    out = []
    th = list(itertools.product([0.0, 0.5, 1.0, 1.5], [-0.6, -0.2, 0.2, 0.6, 1.0, 1.4], [0.0, 0.5], [0.0, 0.5]))
    fg = list(itertools.product([0.0, 0.4, 0.8, 1.2], [0.0, 0.5, 1.0, 1.5], [0.0, 0.5, 1.0]))
    n = max(len(th), len(fg))
    for k in range(n):
        t = th[k % len(th)]
        f = fg[k % len(fg)]
        q = list(t) + [f[0], 0.0, f[1], f[2]] * 4
        H.mount_wrist(p0, bp.mat_to_quat(R0))
        H.q = np.array(q)
        s.physics(40)
        wp, Rw = H.wrist_tf()
        pads = []
        for a in H.pads[:6]:
            tf = a.get_root_transform()
            Rp = bp.quat_to_R(np.asarray(tf.rotation, float))
            pads.append((Rw.T @ (np.asarray(tf.translation, float) - wp)).tolist() + (Rw.T @ Rp[:, 1]).tolist() + (Rw.T @ Rp[:, 2]).tolist())
        out.append(dict(q=q, pads=pads))
        if k % 20 == 0:
            print(k, n, flush=True)
    Path = __import__("pathlib").Path
    Path("runs/bottle").mkdir(parents=True, exist_ok=True)
    Path("runs/bottle").mkdir(parents=True, exist_ok=True)
    Path(f"runs/bottle/fk_{side}.json").write_text(json.dumps(out))
    print("saved", len(out), flush=True)


def design_pose(i, psi_deg):
    """Hand rotation + wrist position for grasp-design candidate i (bottle_grasp_design.py) on the bottle."""
    import json
    b = json.load(open("runs/bottle/grasp_design.json"))[int(i)]
    tq, fq, dd, c = b[5], b[6], np.array(b[7]), np.array(b[8])
    # rotation taking the wrist-frame axis dd to world z, then a turn psi about z
    z = np.array([0.0, 0.0, 1.0])
    v = np.cross(dd, z)
    sn, cs = np.linalg.norm(v), dd @ z
    K = np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]])
    Ra = np.eye(3) + K + K @ K * ((1 - cs) / max(sn * sn, 1e-12))
    Rw = bp.rot_z(np.radians(float(psi_deg))) @ Ra
    q_close = list(tq) + list(fq) * 3 + [1.2, 0.0, 1.3, 0.9]
    return Rw, c, q_close


def dgrasp(i="0", psis="0,90,180,270", extra="0.10", zg="0.085"):
    import time
    t0 = time.perf_counter()
    s = bp.BottleScene(seed=0, n_drops=380)
    L, Rh = s.L, s.R
    for psi in map(float, psis.split(",")):
        s.set_bottle(np.r_[bp.BOTTLE_XY, bp.TABLE_Z + 0.0003], np.eye(3))
        s.thread_snap()
        pb, Rb = s.bottle_tf()
        s.water.seed(pb, Rb)
        s.water_active = False
        s._wref = None
        Rw, c, q_close = design_pose(i, psi)
        C = pb + [0, 0, float(zg)]
        wrist = C - Rw @ c
        away = Rw[:, 1].copy()                               # left palm normal is -y: back off along +y
        s.hold_bottle = (pb.copy(), Rb.copy()) if os.environ.get("HOLD", "1") == "1" else None
        q_open = list(q_close)
        q_open[0] = max(0.0, q_open[0] - 0.6)
        for f in range(3):
            q_open[4 + 4 * f] = max(0.0, q_open[4 + 4 * f] - 0.6)
        gl = L.grasp_local
        gp = wrist + Rw @ gl
        back = gp + 0.07 * away
        rec = bp.Recorder(s, every=10) if os.environ.get("REC") else None
        for H, p, Rr, q in ((L, back, Rw, q_open), (Rh, [0.25, -0.35, bp.TABLE_Z + 0.35], bp.R_ROT0, np.zeros(20))):
            H.set_stiffness(bp.OPEN_STIFF)
            H.teleport_wrist(np.asarray(p) - Rr @ H.grasp_local, bp.mat_to_quat(Rr))
            s.command(H, p, Rr, q)
            H.gc = None
        s.physics(40)
        s.caption = f"psi {psi}: approach"
        for k in range(1, 21):
            s.command(L, back + (gp - back) * bp.smooth(k / 20), Rw)
            s.physics(10)
        s.caption = "close"
        s.start_close(L, q_open, q_close, ("thumb", "index", "middle", "ring"), extra=float(extra))
        while not L.gc["done"]:
            s.physics(10)
        L.set_stiffness(bp.GRIP_STIFF)
        s.physics(60)
        s.hold_bottle = None
        s.physics(20)
        c1 = s.object_contacts(s.bottle, s.bottle_key, L)
        wp, Rwm = L.wrist_tf()
        ref = Rwm.T @ (s.bottle_tf()[0] - wp)
        first = dict(L.gc["first"])
        s.caption = "lift"
        for k in range(1, 21):
            s.command(L, gp + [0, 0, 0.06 * bp.smooth(k / 20)], Rw)
            s.physics(10)
        s.physics(100)
        c2 = s.object_contacts(s.bottle, s.bottle_key, L)
        wp, Rwm = L.wrist_tf()
        slip = 1000 * np.linalg.norm(Rwm.T @ (s.bottle_tf()[0] - wp) - ref)
        lift = 100 * (s.bottle_tf()[0][2] - bp.TABLE_Z)
        tilt = np.degrees(np.arccos(np.clip(s.bottle_tf()[1][2, 2], -1, 1)))
        tips = {k: round(float(v[2]), 1) for k, v in c2["tips"].items()}
        print(f"cand {i} psi {psi:.0f}: first {first} | grip tip {c1['tip']:.1f} kn {c1['knuckle']:.1f} palm {c1['palm']:.1f} | lifted z {lift:.1f} cm tilt {tilt:.0f} deg "
              f"slip {slip:.1f} mm tip {c2['tip']:.1f} kn {c2['knuckle']:.1f} palm {c2['palm']:.1f} tips {tips}", flush=True)
        if rec is not None:
            rec.save(os.environ["REC"] + f"_{int(psi)}")
            s.on_step = None
    print(f"wall {time.perf_counter() - t0:.0f} s", flush=True)


def setup_task(s, left_park=True):
    s.set_bottle(np.r_[bp.BOTTLE_XY, bp.TABLE_Z + 0.0003], np.eye(3))
    s.thread_snap()
    pb, Rb = s.bottle_tf()
    s.water.seed(pb, Rb)
    s._wref = None
    for H, p, Rr, q in ((s.L, [0.22, 0.32, bp.TABLE_Z + 0.30], bp.L_ROT0, np.zeros(20)),
                        (s.R, [0.30, -0.22, bp.TABLE_Z + 0.32], bp.R_ROT0, np.array(bp.R_OPEN))):
        H.set_stiffness(bp.OPEN_STIFF)
        H.teleport_wrist(np.asarray(p) - Rr @ H.grasp_local, bp.mat_to_quat(Rr))
        s.command(H, p, Rr, q)
        H.gc = None
    s.physics(40)
    s.sense()


def unscrew(hold="1"):
    import time
    t0 = time.perf_counter()
    s = bp.BottleTask(seed=0, n_drops=380)
    setup_task(s)
    s.water_active = False
    if hold == "1":
        pb, Rb = s.bottle_tf()
        s.hold_bottle = (pb.copy(), Rb.copy())
    rec = bp.Recorder(s, every=10) if os.environ.get("REC") else None
    s.run(s.prog_unscrew())
    pc, _ = s.cap_tf()
    print(f"cap free {s.th_free} turns {s.th_theta / 6.283:.2f} grips {s.st['cap_regrasps']} time {s.st['cap_t1'] - s.st['cap_t0']:.1f} s "
          f"per-grip deg {np.round(getattr(s, 'cap_log', []), 0).tolist()} cap z {100*(pc[2]-bp.TABLE_Z):.1f} cm on table {s.st.get('cap_on_table')} "
          f"wall {time.perf_counter() - t0:.0f} s", flush=True)
    if rec is not None:
        rec.save(os.environ["REC"])


def fk_pads(tq, fq):
    """Pad centres / palmar normals (left hand, wrist frame) for a thumb pose and a finger pose, from fk_L.json."""
    import json
    d = json.load(open("runs/bottle/fk_L.json"))

    def ctr(p, th):
        P, ny, nz = np.array(p[:3]), np.array(p[3:6]), np.array(p[6:9])
        off = (0.010, -0.020) if th else (0.008, -0.017)
        return P - ny * off[0] + nz * off[1]
    t = next(ctr(r["pads"][0], 1) for r in d if np.allclose(r["q"][:4], tq))
    f = next([ctr(r["pads"][i], 0) for i in (1, 2, 3)] for r in d if np.allclose(r["q"][4:8], fq))
    return t, np.array(f)


def c_grasp_frame(tq, fq, side=1.0):
    """C-grasp: the bottle axis lies in the palm plane, perpendicular to the thumb -> fingers line; returns the hand
    rotation (bottle axis -> world z, palm facing -y world) and the bottle-axis point in the wrist frame."""
    t, f = fk_pads(tq, fq)
    fm = f.mean(0)
    line = fm - t
    y = np.array([0.0, 1.0, 0.0])
    a = np.cross(line, y)
    a /= np.linalg.norm(a)
    a *= side
    n = -y                                                     # left palm normal (wrist frame)
    b = np.cross(a, n)
    Rw = np.column_stack([[0, 0, 1.0], [0, -1.0, 0], [1.0, 0, 0]]) @ np.vstack([a, n, b])
    return Rw, 0.5 * (t + fm), t, fm


def cgrasp(tq="0.5,-0.6,0,0", fq="0.8,0,0.5,0", over="0.35", extra="0.10", zg="0.085", side="1", tag=""):
    import time
    t0 = time.perf_counter()
    tq_, fq_ = [float(x) for x in tq.split(",")], [float(x) for x in fq.split(",")]
    s = bp.BottleScene(seed=0, n_drops=380)
    L, Rh = s.L, s.R
    s.set_bottle(np.r_[bp.BOTTLE_XY, bp.TABLE_Z + 0.0003], np.eye(3))
    s.thread_snap()
    pb, Rb = s.bottle_tf()
    s.water.seed(pb, Rb)
    s.water_active = False
    Rw, c_l, t_l, f_l = c_grasp_frame(tq_, fq_, float(side))
    C = pb + [0, 0, float(zg)]
    wrist = C - Rw @ c_l
    q_close = [tq_[0] + float(over), tq_[1], tq_[2] + 0.1, tq_[3]] + [fq_[0] + float(over), 0.0, fq_[2] + 0.2, fq_[3] + 0.1] * 3 + CURL_AWAY
    q_open = [max(0.0, tq_[0] - 0.5), tq_[1], 0.0, 0.0] + [max(0.0, fq_[0] - 0.5), 0.0, 0.0, 0.0] * 3 + CURL_AWAY
    gp = wrist + Rw @ L.grasp_local
    n_w = Rw @ np.array([0.0, -1.0, 0.0])
    back = gp - 0.07 * n_w
    s.hold_bottle = (pb.copy(), Rb.copy())
    rec = bp.Recorder(s, every=10) if os.environ.get("REC") else None
    for H, p, Rr, q in ((L, back, Rw, q_open), (Rh, [0.25, -0.35, bp.TABLE_Z + 0.35], bp.R_ROT0, np.zeros(20))):
        H.set_stiffness(bp.OPEN_STIFF)
        H.teleport_wrist(np.asarray(p) - Rr @ H.grasp_local, bp.mat_to_quat(Rr))
        s.command(H, p, Rr, q)
        H.gc = None
    s.physics(40)
    s.caption = "approach"
    for k in range(1, 21):
        s.command(L, back + (gp - back) * bp.smooth(k / 20), Rw)
        s.physics(10)
    s.caption = "close"
    s.start_close(L, q_open, q_close, ("thumb", "index", "middle", "ring"), extra=float(extra))
    while not L.gc["done"]:
        s.physics(10)
    L.set_stiffness(bp.GRIP_STIFF)
    s.physics(60)
    c0 = s.object_contacts(s.bottle, s.bottle_key, L)
    s.hold_bottle = None
    s.physics(40)
    c1 = s.object_contacts(s.bottle, s.bottle_key, L)
    wp, Rwm = L.wrist_tf()
    ref = Rwm.T @ (s.bottle_tf()[0] - wp)
    first = dict(L.gc["first"])
    s.caption = "lift"
    for k in range(1, 21):
        s.command(L, gp + [0, 0, 0.06 * bp.smooth(k / 20)], Rw)
        s.physics(10)
    s.physics(100)
    c2 = s.object_contacts(s.bottle, s.bottle_key, L)
    wp, Rwm = L.wrist_tf()
    slip = 1000 * np.linalg.norm(Rwm.T @ (s.bottle_tf()[0] - wp) - ref)
    lift = 100 * (s.bottle_tf()[0][2] - bp.TABLE_Z)
    tilt = np.degrees(np.arccos(np.clip(s.bottle_tf()[1][2, 2], -1, 1)))
    tips = {k: round(float(v[2]), 1) for k, v in c2["tips"].items()}
    print(f"C {tq}|{fq} over {over} ex {extra} side {side}: first {first} | held {c0['tip']:.1f}/{c0['knuckle']:.1f} free {c1['tip']:.1f}/{c1['knuckle']:.1f} | "
          f"lift z {lift:.1f} cm tilt {tilt:.0f} slip {slip:.1f} mm tip {c2['tip']:.1f} kn {c2['knuckle']:.1f} palm {c2['palm']:.1f} {tips} kn {dict((k, round(v, 1)) for k, v in c2['kn_links'].items() if v > 0.2)} "
          f"thumb-fingers {np.round((f_l - t_l) * 100, 1).tolist()} wall {time.perf_counter() - t0:.0f}", flush=True)
    if rec is not None:
        rec.save(os.environ["REC"])


def full(mode="reflex", target="60", seed="0", rec="", n_drops="400"):
    import json
    import time
    t0 = time.perf_counter()
    s = bp.BottleTaskFull(seed=int(seed), grip_mode=mode, target_fill=float(target), n_drops=int(n_drops))
    setup_task(s)
    s.water_active = False
    rec = "" if rec == "-" else rec
    r = bp.Recorder(s, every=10) if rec else None
    s.on_step_extra = None
    last = [time.perf_counter()]

    def progress():
        if time.perf_counter() - last[0] > 20:
            last[0] = time.perf_counter()
            print(f"  t {s.t:5.1f} s | {s.caption[:70]} | {dict((k, round(v, 1) if isinstance(v, float) else v) for k, v in s.metrics.items() if k in ('grip_N', 'slip_mm', 'cap_turns', 'fill', 'spill', 'dent_mm'))} | wall {time.perf_counter() - t0:.0f}", flush=True)
    s.hooks.append(progress)
    out = s.episode()
    out["wall_s"] = time.perf_counter() - t0
    print("RESULT", json.dumps(out, default=float), flush=True)
    if r is not None:
        lines = [f"cap open: {'yes' if out['cap_open'] else 'no'} in {out['cap_time'] or 0:.1f} s ({out['cap_grips']} grips)   "
                 f"glass: {out['fill_pct']:.0f} % (target {out['target_pct']:.0f} %)   spilled: {out['spilled_mL']:.0f} mL",
                 f"bottle slip in the grip: {out['slip_mm']:.1f} mm   max wall dent: {out['dent_mm']:.1f} mm   "
                 f"fingertip-only contact: {out['tip_pct']:.0f} % of held steps",
                 f"grip mode: {mode}   max fingertip force {out['max_tipF']:.1f} N   slip events felt: {out['slip_events']}"]
        r.save(rec, info=dict(out, outro=lines))
        print("saved", rec, flush=True)


def gripunscrew(mode="reflex"):
    import time
    t0 = time.perf_counter()
    s = bp.BottleTaskFull(seed=0, grip_mode=mode, n_drops=400)
    setup_task(s)
    s.water_active = False
    rec = bp.Recorder(s, every=10) if os.environ.get("REC") else None
    s.run(s.prog_left_grip())
    s.run(s.prog_left_lift())
    print(f"gripped: tipF {np.round(s.tipF, 1)} sq {np.round(s.sq, 3)} kn {s.cb['knuckle']:.1f} wall {time.perf_counter() - t0:.0f}", flush=True)
    k = [0]

    def log():
        k[0] += 1
        if k[0] % int(os.environ.get('LOGN', 100)) == 0:
            p, R = s.in_hand()
            yaw = np.degrees(np.arctan2(s.bottle_tf()[1][1, 0], s.bottle_tf()[1][0, 0]))
            print(f"t {s.t:5.1f} F {np.round(s.tipF, 1)} S {np.round(s.tipS, 1)} T {np.round(s.grip.target, 1)} sq {np.round(s.sq, 2)} "
                  f"Rcap {sorted(s.cr['tips'].keys())} {sum(float(np.linalg.norm(v[0])) for v in s.cr['tips'].values()):.1f}N Ryaw {np.degrees(np.arctan2(s.R.wrist_tf()[1][1, 0], s.R.wrist_tf()[1][0, 0])):.0f} capyaw {np.degrees(np.arctan2(s.cap_tf()[1][1, 0], s.cap_tf()[1][0, 0])):.0f} stickF {np.linalg.norm(s.stick_ft[:3]):.1f} stickT {np.linalg.norm(s.stick_ft[3:]):.3f} push {s.f_push:.1f} bal {getattr(s, 'bal', 0):.2f} slipW {np.round(1000 * (s.L.wrist_tf()[1] @ (p - s.held_ref[0])), 1)} tilt {np.degrees(np.arccos(min(1, s.bottle_tf()[1][2, 2]))):.1f} wrist {np.round(1000 * s.L.wrist_tf()[0], 1)} bot {np.round(1000 * s.bottle_tf()[0], 1)} cmd {np.round(1000 * s.L.gp_t, 1)} slip {1000 * np.linalg.norm(p - s.held_ref[0]):.1f} mm yaw {yaw:.1f} drift {getattr(s, 'slip_drift', 0):.1f} ratio {getattr(s, 'slip_ratio', 0):.2f} "
                  f"load {s.grip_load:.1f} mu {s.grip.mu_est:.2f} ev {s.grip.slip_events} kn {s.cb['knuckle']:.1f} Rhand-on-bottle {s.cbr['tip'] + s.cbr['knuckle']:.1f} thread {s.th_theta / 6.283:.2f}", flush=True)
    s.hooks.append(log)
    s.unscrew_done = False
    if os.environ.get("NO_R"):
        def idle():
            yield from s.wait(8.0)
            s.unscrew_done = True
        s.run(idle())
    else:
        s.run(s.prog_unscrew_and_flag(), s.hold_track())
    print(f"done cap free {s.th_free} wall {time.perf_counter() - t0:.0f}", flush=True)
    if rec is not None:
        rec.save(os.environ["REC"])


if __name__ == "__main__":
    globals()[sys.argv[1]](*sys.argv[2:])
