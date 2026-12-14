"""Video of a WHOLE sliding-tile puzzle solved with fingertips only (fingertip_puzzle_solver.py episode).

fingertip_puzzle_solver.py records every hand link pose, all 5 tile poses, per-link contact force and a
(move, draw, phase) tag at 100 Hz into render_cache/fingertip_puzzle/<policy>_seed<k>.npz. This script
only DRAWS that recording with MuJoCo (mirror rendering, as render_hand_results.py / mirror_render.py):
no physics is run here.

Playback speed depends on the phase: the fingertip draw (the interesting part) plays at 1.5x, descents,
holds, releases and transits between moves are sped up (4x), so the 116 s episode becomes ~1 minute.

  python render_fingertip_puzzle.py frame 0.4        # one PNG at 40 % of the video (camera / overlay check)
  python render_fingertip_puzzle.py still            # the still: fingertips mid-draw + board diagram
  python render_fingertip_puzzle.py video            # -> ../videos/fingertip_puzzle_solved.mp4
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

from render_hand_results import font, free_cam, mjq, touching  # noqa: E402

CACHE = HERE / "render_cache" / "fingertip_puzzle"
VIDEOS = HERE.parent / "videos"
OUT = VIDEOS / "fingertip_puzzle_solved.mp4"
STILL = VIDEOS / "fingertip_puzzle_solved.png"
W, H, FPS = 1280, 720, 25
REC_HZ = 100
TOUCH_N = 0.05
# records advanced per video frame by phase (tag[2]): 0 transit, 1 descend, 2 pull (draw), 3 hold, 4 release
STEP = {-1: 16, 0: 16, 1: 16, 2: 6, 3: 16, 4: 16}
PHASE = {-1: "start", 0: "transit to the next tile", 1: "fingertips down behind the tile", 2: "DRAW: fingertips pull the tile",
         3: "hold", 4: "release + lift"}
COL = {1: (0.85, 0.30, 0.25), 2: (0.95, 0.70, 0.15), 3: (0.30, 0.70, 0.35), 4: (0.25, 0.50, 0.85), 5: (0.60, 0.35, 0.75)}
CAPTION = "SLIDING PUZZLE WITH FINGERTIPS ONLY (learned touch policy, Wuji Hand 2, SuperDex physics)"
SMALL = (400, 300)                           # top-down view size (w, h)


def tile_textures():
    """One PNG per tile: its colour with a big white number (cube texture -> the number shows on every face)."""
    from PIL import Image, ImageDraw
    paths = {}
    for n, c in COL.items():
        im = Image.new("RGB", (256, 256), tuple(int(255 * v) for v in c))
        d = ImageDraw.Draw(im)
        d.rectangle([0, 0, 255, 255], outline=(40, 40, 40), width=6)
        f = font(170)
        s = str(n)
        bb = d.textbbox((0, 0), s, font=f)
        d.text(((256 - (bb[2] - bb[0])) / 2 - bb[0], (256 - (bb[3] - bb[1])) / 2 - bb[1]), s, fill=(255, 255, 255), font=f)
        p = CACHE / f"tile_tex_{n}.png"
        im.save(p)
        paths[n] = p
    return paths


class Scene:
    def __init__(self, meta, ep):
        import mujoco
        import openarm_pick_place as opp
        from fingertip_slide_env import hand_link_class
        from mirror_render import build_model, convert_meshes
        self.mj = mujoco
        self.names = meta["names"]
        self.mesh_idx = [j for j, n in enumerate(self.names) if n in meta["meshes"]]
        parts = convert_meshes({f"wuji_{n}": Path(meta["meshes"][n]) for n in (self.names[j] for j in self.mesh_idx)})
        hx, hy, hz = np.array(meta["tile"]) / 2
        tex = tile_textures()
        assets = "".join(f'<texture name="tt{n}" type="cube" file="{p.as_posix()}"/>'
                         f'<material name="tm{n}" texture="tt{n}" specular="0.3" shininess="0.3"/>' for n, p in tex.items())
        bodies = "".join(f'<body name="t{n}" mocap="true"><geom type="box" size="{hx} {hy} {hz}" material="tm{n}" '
                         f'contype="0" conaffinity="0"/></body>' for n in COL)
        z = opp.TABLE_Z + 0.0006
        for c in ep["cells"]:                       # cell outlines on the table (dark frame + light inside)
            bodies += (f'<geom type="box" size="{hx + 0.009} {hy + 0.009} 0.0004" pos="{c[0]} {c[1]} {z - 0.0002}" '
                       f'rgba="0.25 0.2 0.15 1" contype="0" conaffinity="0"/>'
                       f'<geom type="box" size="{hx + 0.006} {hy + 0.006} 0.0005" pos="{c[0]} {c[1]} {z}" '
                       f'rgba="0.92 0.9 0.85 1" contype="0" conaffinity="0"/>')
        self.model = build_model(parts, cube_rgba=(0, 0, 0, 0), extra_assets=assets, extra_bodies=bodies)
        self.data = mujoco.MjData(self.model)
        m = self.model
        self.mocap = {m.body(i).name: m.body_mocapid[i] for i in range(m.nbody) if m.body_mocapid[i] >= 0}
        self.data.mocap_pos[self.mocap["cube"]] = [0, 0, -5]
        self.geoms = {}
        for j in self.mesh_idx:
            b = m.body(f"wuji_{self.names[j]}")
            self.geoms[j] = list(range(b.geomadr[0], b.geomadr[0] + b.geomnum[0]))
        self.rgba0 = m.geom_rgba.copy()
        self.cls = [hand_link_class(n) for n in self.names]
        self.r = mujoco.Renderer(m, H, W)
        self.r_small = mujoco.Renderer(m, SMALL[1], SMALL[0])

    def set(self, ep, i):
        d = self.data
        for j in self.mesh_idx:
            k = self.mocap[f"wuji_{self.names[j]}"]
            d.mocap_pos[k], d.mocap_quat[k] = ep["pos"][i, j], mjq(ep["quat"][i, j])
        for n in COL:
            tl = ep["tiles"][i, n - 1]
            k = self.mocap[f"t{n}"]
            d.mocap_pos[k], d.mocap_quat[k] = tl[:3], mjq(tl[3:])
        rgba = self.rgba0.copy()
        f = ep["force"][i]
        tip_fingers = {self.cls[j][1] for j in range(len(f)) if f[j] > TOUCH_N and self.cls[j][0] == "tip"}
        for j, gl in self.geoms.items():
            c, finger = self.cls[j]
            if c == "tip" and finger in tip_fingers:
                rgba[gl] = [0.15, 0.85, 0.30, 1]
            elif c != "tip" and f[j] > TOUCH_N:
                rgba[gl] = [0.95, 0.15, 0.10, 1]
        self.model.geom_rgba[:] = rgba
        self.mj.mj_forward(self.model, self.data)

    def render(self, cam, small=False):
        r = self.r_small if small else self.r
        r.update_scene(self.data, camera=cam)
        return r.render()


def load(seed):
    z = np.load(CACHE / f"learned_seed{seed}.npz")
    ep = {k: z[k] for k in z.files if k != "info"}
    return ep, json.loads(str(z["info"]))


def frame_index(ep):
    """Which records become video frames: phase-dependent stride."""
    tag = ep["tag"]
    n = len(ep["t"])
    idx, i = [], 0
    while i < n:
        idx.append(i)
        i += STEP.get(int(tag[i, 2]), 16)
    if idx[-1] != n - 1:
        idx.append(n - 1)
    return idx


def camera_track(ep, info, idx, pitch_z):
    """Close camera per frame: aimed at the current move's tile path, from the side of the pull, smoothed."""
    cells = ep["cells"]
    moves = info["moves"]
    look, az = [], []
    s_look, s_az = None, None
    for i in idx:
        mv = int(ep["tag"][i, 0])
        mv = min(max(mv, 0), len(moves) - 1)
        m = moves[mv]
        c = (cells[m["frm"]] + cells[m["to"]]) / 2
        tgt_look = np.r_[c, pitch_z]
        d = np.array(m["dir"], float)
        tgt_az = np.degrees(np.arctan2(d[1], d[0])) + 45
        if s_look is None:
            s_look, s_az = tgt_look, tgt_az
        tgt_az = s_az + ((tgt_az - s_az + 180) % 360 - 180)            # shortest way round
        a = 0.06
        s_look = s_look + a * (tgt_look - s_look)
        s_az = s_az + a * (tgt_az - s_az)
        look.append(s_look.copy())
        az.append(s_az)
    return look, az


def board_of(tiles, cells, pitch):
    """Snap the live tile positions to cells (for the 'done' check)."""
    b = [0] * len(cells)
    for n in range(1, 6):
        p = tiles[n - 1, :2]
        dd = np.linalg.norm(cells - p, axis=1)
        k = int(np.argmin(dd))
        if dd[k] < 0.3 * pitch:
            b[k] = n
    return tuple(b)


def overlay(frame, inset, ep, info, i, scene, meta, final, speed, counts):
    from PIL import Image, ImageDraw
    im = Image.fromarray(frame)
    d = ImageDraw.Draw(im)
    moves = info["moves"]
    nm = len(moves)
    tag = ep["tag"][i]
    mv, dr, ph = int(tag[0]), int(tag[1]), int(tag[2])
    # --- caption
    d.rectangle([0, 0, W, 46], fill=(0, 0, 0))
    d.text((14, 11), CAPTION, fill=(255, 255, 255), font=font(22))
    # --- move strip: done / current / next
    cur = nm if final else max(mv, 0)
    d.rectangle([0, 46, W, 100], fill=(0, 0, 0))
    d.text((14, 58), "moves:", fill=(200, 200, 200), font=font(17))
    for j, m in enumerate(moves):
        x = 86 + j * 62
        fill = (40, 160, 70) if j < cur else ((230, 160, 40) if j == cur else (70, 70, 70))
        d.rectangle([x, 54, x + 54, 92], fill=fill)
        d.rectangle([x + 4, 60, x + 18, 74], fill=tuple(int(255 * v) for v in COL[m["tile"]]), outline=(255, 255, 255))
        d.text((x + 22, 57), f"#{m['tile']}", fill=(255, 255, 255), font=font(17))
        arrow = {(1, 0): "v", (-1, 0): "^", (0, 1): ">", (0, -1): "<"}[tuple(int(round(v)) for v in m["dir"])]
        d.text((x + 22, 73), arrow, fill=(255, 255, 255), font=font(15))
    legend = "green done   orange now   grey next"
    d.text((W - 14 - d.textlength(legend, font=font(15)), 70), legend, fill=(170, 170, 170), font=font(15))
    # --- left panel: current move + contacts
    x0, y0 = 14, 112
    d.rectangle([x0, y0, x0 + 450, y0 + 196], fill=(0, 0, 0))
    if final:
        d.text((x0 + 12, y0 + 8), f"all {nm} slides done", fill=(255, 255, 255), font=font(19))
    else:
        m = moves[max(mv, 0)]
        nd = len(m["draws"])
        d.text((x0 + 12, y0 + 8), f"move {max(mv, 0) + 1}/{nm}: tile {m['tile']} into the gap   (draw {dr + 1}/{nd})",
               fill=(255, 255, 255), font=font(19))
        d.text((x0 + 12, y0 + 36), PHASE.get(ph, ""), fill=(255, 210, 120) if ph == 2 else (200, 200, 200), font=font(17))
    good, _other, bad = touching(scene.cls, scene.names, ep["force"][i], "slide")
    d.text((x0 + 12, y0 + 66), "touching a tile now:", fill=(200, 200, 200), font=font(17))
    d.text((x0 + 12, y0 + 90), ", ".join(good) if good else "-", fill=(60, 220, 100), font=font(17))
    if bad:
        d.text((x0 + 12, y0 + 114), "NOT ALLOWED: " + ", ".join(bad), fill=(255, 80, 60), font=font(17))
    else:
        d.text((x0 + 12, y0 + 114), "no knuckle / palm contact", fill=(150, 150, 150), font=font(17))
    tip_s, bad_s = counts
    d.text((x0 + 12, y0 + 142), f"so far: fingertip contact {tip_s / REC_HZ:5.1f} s,", fill=(220, 220, 220), font=font(17))
    d.text((x0 + 12, y0 + 166), f"knuckle / palm contact {bad_s} times",
           fill=(255, 80, 60) if bad_s else (60, 220, 100), font=font(17))
    # --- right: live mini board "now" vs "goal"
    cells, pitch = ep["cells"], meta["pitch"]
    origin = np.array(meta["origin"])
    rx0, ry0 = W - 14 - 400, 112
    d.rectangle([rx0, ry0, W - 14, ry0 + 132], fill=(0, 0, 0))
    S = 38                                            # px per cell in the diagram

    def grid(x0, y0, title):
        d.text((x0, y0), title, fill=(255, 255, 255), font=font(16))
        for k in range(len(cells)):
            r_, c_ = divmod(k, meta["cols"])
            x, y = x0 + c_ * S, y0 + 22 + r_ * S
            d.rectangle([x, y, x + S - 2, y + S - 2], fill=(225, 225, 225), outline=(90, 90, 90))
        return x0, y0 + 22

    def tile_px(gx, gy, n, rc):
        x, y = gx + rc[1] * S, gy + rc[0] * S
        d.rectangle([x + 2, y + 2, x + S - 4, y + S - 4], fill=tuple(int(255 * v) for v in COL[n]), outline=(30, 30, 30))
        d.text((x + 12, y + 6), str(n), fill=(255, 255, 255), font=font(20))

    gx, gy = grid(rx0 + 14, ry0 + 8, "now (live)")
    if not final and mv >= 0:                          # arrow for the current move in the 'now' grid (under the tiles)
        m = moves[mv]
        a, b = np.array(divmod(m["frm"], 3)), np.array(divmod(m["to"], 3))
        pa = (gx + a[1] * S + S / 2, gy + a[0] * S + S / 2)
        pb = (gx + b[1] * S + S / 2, gy + b[0] * S + S / 2)
        d.line([pa, pb], fill=(230, 140, 20), width=4)
        d.ellipse([pb[0] - 6, pb[1] - 6, pb[0] + 6, pb[1] + 6], fill=(230, 140, 20))
    for n in range(1, 6):
        rc = (ep["tiles"][i, n - 1, :2] - origin) / pitch      # fractional (row, col): tiles glide in the diagram
        tile_px(gx, gy, n, rc)
    gx2, gy2 = grid(rx0 + 14 + 3 * S + 40, ry0 + 8, "goal")
    for k, n in enumerate((1, 2, 3, 4, 5, 0)):
        if n:
            tile_px(gx2, gy2, n, divmod(k, meta["cols"]))
    if speed is not None:
        d.text((rx0 + 14 + 6 * S + 70, ry0 + 30), f"{speed}x", fill=(255, 210, 120) if speed < 2 else (170, 170, 170), font=font(26))
        d.text((rx0 + 14 + 6 * S + 70, ry0 + 64), "speed", fill=(170, 170, 170), font=font(15))
    # --- top-down inset
    ix, iy = W - 14 - SMALL[0], ry0 + 132 + 12
    im.paste(Image.fromarray(inset), (ix, iy))
    d.rectangle([ix - 1, iy - 1, ix + SMALL[0], iy + SMALL[1]], outline=(255, 255, 255))
    d.rectangle([ix, iy, ix + 92, iy + 22], fill=(0, 0, 0))
    d.text((ix + 6, iy + 3), "top view", fill=(255, 255, 255), font=font(15))
    # --- legend
    d.rectangle([14, H - 40, 640, H - 10], fill=(0, 0, 0))
    d.rectangle([24, H - 32, 40, H - 18], fill=(40, 215, 75))
    d.text((46, H - 35), "fingertip touching", fill=(230, 230, 230), font=font(16))
    d.rectangle([218, H - 32, 234, H - 18], fill=(240, 40, 25))
    d.text((240, H - 35), "knuckle / palm touching (not allowed)", fill=(230, 230, 230), font=font(16))
    if final:
        txt = f"SOLVED in {info['slides']} slides (optimal), fingertips only"
        note = (f"{info['draws']} fingertip draws, {info['contacts']['knuckle'] + info['contacts']['palm']} knuckle / palm contacts, "
                f"max tile twist {info['max_abs_yaw_deg']:.1f} deg, {info['replans']} re-plans")
        bw = int(max(d.textlength(txt, font=font(34)), d.textlength(note, font=font(19)))) + 60
        bx = (W - bw) // 2 - 120
        d.rectangle([bx, H - 160, bx + bw, H - 60], fill=(30, 140, 60))
        d.text((bx + (bw - d.textlength(txt, font=font(34))) // 2, H - 152), txt, fill=(255, 255, 255), font=font(34))
        d.text((bx + (bw - d.textlength(note, font=font(19))) // 2, H - 98), note, fill=(255, 255, 255), font=font(19))
    return np.asarray(im)


def intro(info):
    from PIL import Image, ImageDraw
    im = Image.new("RGB", (W, H), (20, 22, 26))
    d = ImageDraw.Draw(im)
    lines = [("SLIDING PUZZLE WITH FINGERTIPS ONLY", 42, (255, 255, 255)),
             (f"2 x 3 board, start {info['board0']} (0 = gap), shortest solution {info['optimal_slides']} slides (BFS planner)", 22, (170, 170, 170)),
             ("Every slide: the index + middle fingertips go down behind the tile and DRAW it into the gap.", 22, (170, 170, 170)),
             ("The draw is a learned PPO touch policy (fingertip touch + joint angles, no tile pose).", 22, (170, 170, 170)),
             ("Rule: only fingertips may touch a tile. Any knuckle or palm contact fails the run.", 22, (170, 170, 170)),
             ("Draws play at 1.5x speed, everything else at 4x.", 20, (110, 200, 255))]
    y = 170
    for txt, size, col in lines:
        d.text(((W - d.textlength(txt, font=font(size))) // 2, y), txt, fill=col, font=font(size))
        y += int(size * 1.9)
    return np.asarray(im)


def frames(ep, info, meta, scene, only=None):
    """Yield (k, frame). only = set of output frame numbers to actually render (for PNG checks)."""
    idx = frame_index(ep)
    z_look = float(ep["tiles"][0, :, 2].max()) + 0.01
    look, az = camera_track(ep, info, idx, z_look)
    top = free_cam(np.r_[ep["cells"].mean(axis=0), z_look - 0.01], 0.34, 180, -89.5)
    k = 0
    n_intro = int(FPS * 4)
    if only is None or any(j < n_intro for j in only):
        card = intro(info)
    for _ in range(n_intro):
        if only is None or k in only:
            yield k, card
        k += 1
    cls_bad = np.array([c[0] != "tip" for c in scene.cls])
    force = ep["force"]
    tip_any = (force[:, ~cls_bad] > TOUCH_N).any(axis=1)
    bad_any = (force[:, cls_bad] > TOUCH_N).any(axis=1)
    tip_cum = np.cumsum(tip_any)
    bad_cum = np.cumsum(bad_any)
    n_final = int(FPS * 5)
    seq = [(j, False, 0) for j in range(len(idx))] + [(len(idx) - 1, True, f) for f in range(n_final)]
    over = np.r_[ep["cells"].mean(axis=0), z_look - 0.01]
    for j, final, f in seq:
        if only is not None and k not in only:
            k += 1
            continue
        i = idx[j]
        scene.set(ep, i)
        if final:                                     # pull back to the whole solved board
            u = min(1.0, f / 40.0)
            u = u * u * (3 - 2 * u)
            cam = free_cam(look[j] + u * (over - look[j]), 0.32 + u * 0.20, az[j], -32 - u * 12)
            sp = None
        else:
            cam = free_cam(look[j], 0.32, az[j], -32)
            sp = round(STEP.get(int(ep["tag"][i, 2]), 16) * FPS / REC_HZ, 1)
            sp = int(sp) if sp == int(sp) else sp
        yield k, overlay(scene.render(cam), scene.render(top, True), ep, info, i, scene, meta, final, sp,
                         (int(tip_cum[i]), int(bad_cum[i])))
        k += 1


def total_frames(ep):
    return int(FPS * 4) + len(frame_index(ep)) + int(FPS * 5)


def main():
    import imageio.v2 as imageio
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["frame", "still", "video"])
    ap.add_argument("frac", nargs="?", type=float, default=0.5)
    ap.add_argument("--seed", type=int, default=3)
    a = ap.parse_args()
    ep, info = load(a.seed)
    meta = json.loads((CACHE / "meta.json").read_text())
    scene = Scene(meta, ep)
    n = total_frames(ep)
    if a.cmd == "frame":
        target = min(n - 1, int(a.frac * n))
        for k, f in frames(ep, info, meta, scene, only={target}):
            out = CACHE / f"frame_{int(a.frac * 1000):04d}.png"
            imageio.imwrite(out, f)
            print("saved", out, f"(frame {k} of {n}, {n / FPS:.1f} s)")
        return
    if a.cmd == "still":
        # mid-draw (pull phase, fingertips touching) of move 6, first draw: the board is half solved
        idx = frame_index(ep)
        tag, force = ep["tag"], ep["force"]
        tipc = np.array([c[0] == "tip" for c in scene.cls])
        cand = [j for j, i in enumerate(idx) if tag[i, 0] == 5 and tag[i, 1] == 0 and tag[i, 2] == 2
                and (force[i, tipc] > TOUCH_N).sum() >= 2]
        j = cand[len(cand) // 2] if cand else len(idx) // 2
        target = int(FPS * 4) + j
        for k, f in frames(ep, info, meta, scene, only={target}):
            imageio.imwrite(STILL, f)
            print("saved", STILL, f"(frame {k})")
        return
    VIDEOS.mkdir(exist_ok=True)
    wr = imageio.get_writer(OUT, fps=FPS, quality=8, macro_block_size=8)
    c = 0
    for k, f in frames(ep, info, meta, scene):
        wr.append_data(f)
        c += 1
        if c % 250 == 0:
            print(f"  {c}/{n} frames", flush=True)
    wr.close()
    print(f"saved {OUT} ({c} frames, {c / FPS:.1f} s)")


if __name__ == "__main__":
    main()
