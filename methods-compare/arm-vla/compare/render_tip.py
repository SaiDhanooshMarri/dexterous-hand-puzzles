"""Film of the learned fingertip policy: one robot, four tests, a close-up of the thumb and the live contact forces.

    python render_tip.py record rec/tip2 ppo_tip2             tests and starts are fixed in ROUNDS below
    python render_tip.py video videos/learned_fingertip_grasp.mp4 rec/tip2 --workers 4
    python render_tip.py still out.png rec/tip2 --round 0 --at 2.0            one frame

Starts: the plain, coaster and pull rounds use tuning starts 3, 7 and 8, the same as the comparison film; the bottle round uses
the next one, 9. They were fixed before the policy was trained to the end and are shown whatever happens.
Forces are read from the simulator's contact list: normal force of each hand link on the bottle, not only the touch pads.

Concepts used: picture-in-picture close-up; replay of recorded states without physics (see render_compare.py).
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

import mujoco
import numpy as np
from PIL import Image, ImageDraw

import render_compare as V
import station as S

ROUNDS = [("plain", 3), ("goal", 7), ("bottle", 9), ("pull", 8)]
NAMES = dict(plain="Nothing goes wrong", goal="The coaster is moved during the carry", bottle="The bottle is moved before the grasp",
             pull="The bottle is pulled down with 25 N")
CHIP = dict(goal="coaster moving", bottle="bottle moving", pull="25 N pull")
W, H, K = V.W, V.H, 1
BIG, CLOSE, PANEL = (12, 74, 1180, 994), (1204, 74, 704, 560), (1204, 646, 704, 422)
THUMB, FING, REST, WARN = (246, 164, 60), (84, 164, 240), (236, 92, 80), (250, 206, 80)


def record(out, method):
    import pickle                                                          # noqa: F401  (policies are pickles)
    import warnings; warnings.filterwarnings("ignore")
    from agentic import Disturb
    from evaluate import _ppo_from
    from skills_tip import TipTask
    from task import DT
    t = TipTask()
    Path(out).mkdir(parents=True, exist_ok=True)
    for test, seed in ROUNDS:
        o, done = t.reset(seed), False
        act, ev = _ppo_from(method)(t, seed), Disturb(t, "slip" if test == "pull" else "none" if test == "plain" else test, seed)
        R = dict(t=[], qpos=[], goal=[], force=[], event=[])

        def snap(e=0.0):
            for k, v in (("t", t.k * DT), ("qpos", t.d.qpos.copy()), ("goal", np.array(t.goal)), ("force", t.contacts()), ("event", e)):
                R[k].append(v)
        snap()
        while not done:
            a, before = act(o), ev.applied
            ev()
            o, done, i = t.step(a)
            snap(float(ev.applied > before))
        for _ in range(25):                                                # one more second with the last command held
            mujoco.mj_step(t.m, t.d, 10); t.k += 1; snap()
        meta = dict(test=test, seed=seed, method=method, success=bool(i["success"]), fell=bool(i["fell"]), end=float(i["t"]), event=float(ev.applied))
        np.savez_compressed(Path(out) / f"{test}.npz", meta=json.dumps(meta), **{k: np.asarray(v, float) for k, v in R.items()})
        print(meta, flush=True)


class Track:
    def __init__(self, f):
        z = np.load(f)
        self.t, self.q, self.goal, self.f, self.e, self.meta = z["t"], z["qpos"], z["goal"], z["force"], z["event"], json.loads(str(z["meta"]))
        self.end = self.meta["end"]
        k = np.array([.25, .5, .25])
        self.f = np.stack([np.convolve(np.pad(c, 1, "edge"), k, "valid") for c in self.f.T], 1)
        b = self.q[:, 27:30]
        g = np.exp(-.5 * (np.arange(-12, 13) / 6) ** 2); g /= g.sum()
        self.look = np.stack([np.convolve(np.pad(c, 12, "edge"), g, "valid") for c in b.T], 1)      # calm camera

    def at(self, t):
        x = np.clip(t, 0, self.t[-1]) / (self.t[1] - self.t[0]); i = min(int(x), len(self.t) - 2); w = x - i
        q0, q1 = self.q[i], self.q[i + 1].copy()
        if q0[30:34] @ q1[30:34] < 0:
            q1[30:34] *= -1
        L = lambda a: (1 - w) * a[i] + w * a[i + 1]
        q = (1 - w) * q0 + w * q1; q[30:34] /= np.linalg.norm(q[30:34])
        return q, L(self.goal), L(self.f), L(self.look), bool(self.e[max(i - 2, 0):i + 6].any())


class Film:
    def __init__(self):
        self.m = m = V.build(); self.d = mujoco.MjData(m)
        j = [i for i in range(m.njnt) if m.joint(i).name.startswith(f"s{K}_")][0]
        self.adr, self.dy = m.jnt_qposadr[j], (K - 1.5) * V.PITCH + .20
        self.big, self.close = mujoco.Renderer(m, BIG[3], BIG[2]), mujoco.Renderer(m, CLOSE[3], CLOSE[2])
        o = self.opt = mujoco.MjvOption(); o.geomgroup[:] = 0; o.geomgroup[[0, V.STATION_GROUPS[K]]] = 1; o.sitegroup[:] = 0; o.sitegroup[4] = 1
        for i in range(m.nsite):
            m.site_rgba[i, 3] = 0
        for k in range(4):                                                 # the other stations: empty benches
            if k != K:
                a = m.jnt_qposadr[[i for i in range(m.njnt) if m.joint(i).name.startswith(f"s{k}_")][0]]
                self.d.qpos[a:a + 34] = 0; self.d.qpos[a + 27:a + 31] = [0, 0, -5, 1]
                self.d.mocap_pos[m.body(f"coaster{k}").mocapid[0]] = [0, 0, -5]
        self.pads = [m.site(f"s{K}_r_{n}_touch").id for n in S.FINGERS]
        m.site_size[self.pads, 0] = .0090

    def frame(self, tr, t, n, speed):
        F = V._font
        q, goal, f, look, ev = tr.at(t)
        q = q.copy(); q[27:30] += [0, self.dy, V.LIFT]
        m, d = self.m, self.d
        d.qpos[self.adr:self.adr + 34] = q
        d.mocap_pos[m.body(f"coaster{K}").mocapid[0]] = [goal[0], goal[1] + self.dy, S.TABLE_Z + V.LIFT]
        for i, s in enumerate(self.pads):
            m.site_rgba[s] = [.25, .95, .50, .6 * min(1, f[i] / 2) if f[i] > .1 else 0]
        mujoco.mj_forward(m, d)
        im = Image.new("RGB", (W, H), V.INK); dr = ImageDraw.Draw(im)
        c = mujoco.MjvCamera(); c.lookat[:] = [.32, -.20 + self.dy, S.TABLE_Z + V.LIFT + .14]; c.distance, c.azimuth, c.elevation = 1.85, 132, -19
        self.big.update_scene(d, c, self.opt); im.paste(Image.fromarray(self.big.render()), BIG[:2])
        c.lookat[:] = look + [0, self.dy, V.LIFT + .02]; c.distance, c.azimuth, c.elevation = .74, 236, -34
        self.close.update_scene(d, c, self.opt); im.paste(Image.fromarray(self.close.render()), CLOSE[:2])
        dr.text((22, 38), f"Test {n + 1} of 4: {NAMES[tr.meta['test']]}", font=F(30, True), fill=V.PAPER, anchor="lm")
        dr.text((W - 22, 38), f"trained policy (PPO)    {t:4.1f} s    playback {speed:g}x", font=F(22), fill=V.DIM, anchor="rm")
        x, y, w, h = CLOSE
        dr.rounded_rectangle([x + 12, y + 12, x + 250, y + 46], 8, fill=(20, 25, 32)); dr.text((x + 24, y + 29), "Close-up, thumb side", font=F(19, True), fill=V.PAPER, anchor="lm")
        if ev:
            dr.rounded_rectangle([30, 92, 330, 142], 10, fill=WARN); dr.text((180, 117), CHIP[tr.meta["test"]], font=F(26, True), fill=(30, 24, 8), anchor="mm")
        x, y, w, h = PANEL
        dr.rounded_rectangle([x, y, x + w, y + h], 10, fill=(30, 36, 44))
        dr.text((x + 20, y + 28), "Force on the bottle (N)", font=F(22, True), fill=V.PAPER, anchor="lm")
        base, top = y + h - 74, 250
        for i, (name, v, col) in enumerate((("Thumb tip", f[0], THUMB), ("Index", f[1], FING), ("Middle", f[2], FING), ("Ring", f[3], FING), ("Little", f[4], FING), ("Palm, base", f[5] + f[6] + f[7], REST))):
            X = x + 34 + i * 111
            dr.rounded_rectangle([X, base - top, X + 62, base], 6, fill=V.MUTE)
            if v > .05:
                dr.rounded_rectangle([X, base - max(8, top * min(v, 10) / 10), X + 62, base], 6, fill=col)
            dr.text((X + 31, base - top - 16), f"{v:.1f}", font=F(19, True), fill=V.PAPER, anchor="mm")
            dr.text((X + 31, base + 20), name, font=F(17), fill=V.DIM, anchor="mm")
        dr.text((x + 20, y + h - 22), "Full bar = 10 N. Palm, base: every hand part that is not a fingertip.", font=F(15), fill=V.DIM, anchor="lm")
        if t >= tr.end - 1e-6:
            good = tr.meta["success"]
            dr.rounded_rectangle([30, 1000, 330, 1052], 10, fill=V.OK if good else V.BAD)
            dr.text((180, 1026), f"Placed, {tr.end:.1f} s" if good else "Tipped over" if tr.meta["fell"] else "Out of time", font=F(24, True), fill="white", anchor="mm")
        return im


def card(im, lines):
    im = Image.blend(im, Image.new("RGB", (W, H), (12, 16, 22)), .84); dr = ImageDraw.Draw(im)
    tall = sum(l[2] for l in lines); y = H / 2 - tall / 2
    dr.rounded_rectangle([W / 2 - 640, y - 34, W / 2 + 640, y + tall + 34], 16, fill=(20, 25, 32), outline=(52, 60, 72), width=2)
    for txt, f, h, col in lines:
        y += h / 2; dr.text((W / 2, y), txt, font=V._font(*f), fill=col, anchor="mm"); y += h / 2
    return im


def end_lines(method, res):
    L = [("Final test: 100 new starts per test, used only once", (32, True), 70, V.PAPER)]
    C = json.loads(Path(res).read_text()) if Path(res).exists() else {}
    for name, title, col in ((method, "Trained with PPO (this film)", THUMB), ("imitation_tip", "Trained by imitation", FING),
                             ("ppo_tip", "Earlier PPO, never trained on moved objects", V.DIM), ("skills_tip", "Their hand-written teacher", V.DIM)):
        if name in C:
            r = C[name]
            L += [(title, (24, True), 42, col), ("     ".join(f"{n} {r[k]['successes']}/{r[k]['n']}" for k, n in (("plain", "plain"), ("goal", "coaster moved"), ("bottle", "bottle moved"), ("pull", "pulled"))), (24, False), 50, V.PAPER)]
    return L + [("The four rounds shown use tuning starts 3, 7, 9 and 8, chosen before the result was known.", (19, False), 42, V.DIM), ("Simulation: MuJoCo. Arm: OpenArm v2. Hand: Wuji Hand 2.", (19, False), 36, V.DIM)]


def timeline(T, fps, speed):
    out = [(0, 0.0, "title")] * int(3.5 * fps)
    for n, tr in enumerate(T):
        out += [(n, 0.0, None)] * int(.8 * fps)
        k = int(np.ceil((tr.end + .8) / speed * fps))
        out += [(n, min(i * speed / fps, tr.end + .8), None) for i in range(1, k + 1)] + [(n, tr.end + .8, None)] * int(.8 * fps)
    return out + [(len(T) - 1, T[-1].end + .8, "end")] * int(6 * fps)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("cmd", choices=["record", "video", "still"]); ap.add_argument("a"); ap.add_argument("b")
    ap.add_argument("--round", type=int, default=0); ap.add_argument("--at", type=float, default=2.0); ap.add_argument("--card"); ap.add_argument("--results", default="results_tip2/summary.json")
    ap.add_argument("--fps", type=int, default=25); ap.add_argument("--speed", type=float, default=.25); ap.add_argument("--workers", type=int, default=1); ap.add_argument("--part", type=int, default=-1)
    A = ap.parse_args()
    if A.cmd == "record":
        record(A.a, A.b); raise SystemExit
    T = [Track(Path(A.b) / f"{t}.npz") for t, _ in ROUNDS]

    def draw(film, item):
        n, t, c = item
        im = film.frame(T[n], t, n, A.speed)
        if c == "title":
            im = card(im, [("A learned fingertip grasp", (54, True), 92, V.PAPER), ("Thumb tip against the fingertips, palm off the bottle", (28, False), 52, (206, 214, 222)),
                           ("One neural network drives the arm and the hand, 25 times per second. It was cloned from a", (22, False), 36, V.DIM),
                           ("hand-written teacher first, then improved by trial and error (PPO) while the objects were moved and pulled.", (22, False), 36, V.DIM)])
        elif c == "end":
            im = card(im, end_lines(T[0].meta["method"], A.results))
        return im
    if A.cmd == "still":
        draw(Film(), (A.round, A.at, A.card)).save(A.a); raise SystemExit
    L, out = timeline(T, A.fps, A.speed), Path(A.a)
    out.parent.mkdir(parents=True, exist_ok=True)
    if A.part < 0:
        ps = [subprocess.Popen([sys.executable, *sys.argv, "--part", str(i)]) for i in range(A.workers)]
        assert all([p.wait() == 0 for p in ps]), "a render process failed"
        V.join([out.with_suffix(f".{i}.mp4") for i in range(A.workers)], out)
        print(f"{out}: {len(L) / A.fps:.1f} s, {len(L)} frames"); raise SystemExit
    film, last = Film(), None
    p = V.encoder(out.with_suffix(f".{A.part}.mp4"), A.fps)
    for i, it in enumerate(L[len(L) * A.part // A.workers: len(L) * (A.part + 1) // A.workers]):
        if it != last:
            buf, last = draw(film, it).tobytes(), it
        p.stdin.write(buf)
        if i % 100 == 0:
            print(f"part {A.part}: {i}", flush=True)
    p.stdin.close(); assert p.wait() == 0
