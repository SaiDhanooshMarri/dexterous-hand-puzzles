"""Film of the hand grip task: fixed 3 N grip next to the learned grip on the same block, weight and shake.
    python film_grip.py record     # runs the episodes (physics), cache/grip_SEED_METHOD.npz
    python film_grip.py clip       # renders videos/grip_learned_vs_fixed3.mp4 (stops when the graphics chip is above 75 C)
Seeds are from the final test (already used up, so filming them changes nothing): 300016 (weight poured in), 300020 (arm shakes)."""
import subprocess
import sys

import numpy as np
from PIL import Image, ImageDraw

from hold import CDT, LOST, STEPS, Hold, make, HERE as RX

LAB = RX.parent
sys.path.insert(0, str(LAB))
from kin import R_quat  # noqa: E402

CACHE = LAB / "cache"
SEEDS = {300016: "weight is poured in while it is held", 300020: "the arm shakes while it holds"}
METHODS = (("3", "Fixed grip 3 N"), (str(RX / "runs" / "learned.npz"), "Learned grip (touch + joints, imitation + PPO)"))
FPS, SLOW = 30, 0.5                                                          # half speed


def record():
    e = Hold()
    for s in SEEDS:
        for m, _ in METHODS:
            pol, o = make(m), e.reset(s)
            rec = {k: [] for k in ("q", "obj", "F", "need", "slid", "mass")}
            lost_k = -1
            while e.k < STEPS:
                o, r, done, i = e.step(pol(e, o))
                x, R = e.st.pose(e.b)
                rec["q"].append(e.st.q()); rec["obj"].append(np.r_[x, R_quat(R)])
                rec["F"].append(i["F"]); rec["need"].append(i["need"]); rec["slid"].append(i["slid"]); rec["mass"].append(e.mass(e.t))
                if i["lost"] and lost_k < 0:
                    lost_k = e.k
            tag = "learned" if m.endswith(".npz") else "fixed" + m
            np.savez_compressed(CACHE / f"grip_{s}_{tag}.npz", lost_k=lost_k, **{k: np.array(v) for k, v in rec.items()})
            print(s, tag, "dropped at step", lost_k, flush=True)


def cool():
    t = int(subprocess.run(["nvidia-smi", "--query-gpu=temperature.gpu", "--format=csv,noheader"], capture_output=True, text=True).stdout.split()[0])
    if t > 75:
        raise SystemExit(f"stopped: graphics chip at {t} C, run again later")


def clip():
    import imageio.v2 as iio
    import panels as P
    import room
    from view import LabView
    v = LabView(2, "block", (960, 760), shadow=4096)
    BIG, MID = P.F[19, True], P.F[17, True]
    out = LAB / "videos" / "grip_learned_vs_fixed3.mp4"
    w = iio.get_writer(LAB / "videos" / "grip_part.mp4", fps=FPS, codec="libx264", quality=None, macro_block_size=8,
                       output_params=["-crf", "18", "-pix_fmt", "yuv420p", "-movflags", "+faststart"])
    n = 0
    for s, what in SEEDS.items():
        R = [np.load(CACHE / f"grip_{s}_{t}.npz") for t in ("fixed3", "learned")]
        look = [R[i]["obj"][0, :3] + room.offset(i, 2) for i in range(2)]
        steps = list(np.arange(0, STEPS - 1, 1 / (CDT * FPS) * SLOW).astype(int)) + [STEPS - 1] * 30
        for j in steps:
            if n % 60 == 0:
                cool()
            n += 1
            im = Image.new("RGB", (1920, 1080), P.BG); d = ImageDraw.Draw(im)
            d.text((24, 30), f"Hold it just firmly enough - {what}", font=BIG, fill=P.INK, anchor="lm")
            d.text((1896, 30), f"t = {(j + 1) * CDT:.2f} s   (half speed)", font=MID, fill=P.C2, anchor="rm")
            for i, (_, label) in enumerate(METHODS):
                z = R[i]
                v.pose(i, z["q"][j], {"block": z["obj"][j]})
            for i, (_, label) in enumerate(METHODS):
                z = R[i]
                img = v.shot(look[i] + [0, 0, .02], .55, 150, -14, fovy=40)
                img = (255 * (img / 255.0) ** .74).astype(np.uint8)
                im.paste(Image.fromarray(img), (i * 960, 60))
                x0 = i * 960
                d.text((x0 + 24, 850), label, font=BIG, fill=P.INK, anchor="lm")
                F, need, slid = z["F"][j], z["need"][j], z["slid"][j]
                d.text((x0 + 24, 890), f"grip {F:4.1f} N    needed at least {need:4.1f} N    block weight {1000 * z['mass'][j]:.0f} g", font=MID, fill=P.INK, anchor="lm")
                d.text((x0 + 24, 925), f"slid in the hand {min(slid, 99):5.1f} mm  (lost at {LOST:.0f} mm)", font=MID, fill=P.INK, anchor="lm")
                lk = int(z["lost_k"])
                if 0 <= lk <= j + 1:
                    d.text((x0 + 24, 975), f"DROPPED at {lk * CDT:.2f} s", font=BIG, fill=P.HOT, anchor="lm")
                elif j >= STEPS - 2:
                    d.text((x0 + 24, 975), "held to the end", font=BIG, fill=(120, 210, 140), anchor="lm")
                # force bar: grip (white) against the smallest force that holds (orange line), 0-8 N
                bx, by, bw = x0 + 24, 1030, 900
                d.rectangle([bx, by, bx + bw, by + 16], fill=P.GRID)
                d.rectangle([bx, by, bx + int(bw * min(F, 8) / 8), by + 16], fill=(200, 210, 220))
                nx = bx + int(bw * min(need, 8) / 8)
                d.line([nx, by - 6, nx, by + 22], fill=P.HOT, width=4)
            d.line([960, 60, 960, 1080], fill=(8, 12, 16), width=3)
            w.append_data(np.asarray(im))
    w.close()
    (LAB / "videos" / "grip_part.mp4").replace(out)
    print("ALL_DONE", n / FPS, "seconds", out)


if __name__ == "__main__":
    {"record": record, "clip": clip}[sys.argv[1]]()
