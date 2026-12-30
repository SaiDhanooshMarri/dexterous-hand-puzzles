"""Sensor showroom, part 2: pictures and the clip.
    python film.py cams      # wrist and head camera pictures of the episode, cache/show_cams.npz
    python film.py still     # pictures/sensors_row.jpg
    python film.py clip      # videos/sensors.mp4 in pieces of 60 frames; finished pieces are kept
Stops by itself when the graphics chip gets warmer than 75 C."""
import subprocess
import sys

import cv2
import numpy as np
from PIL import Image, ImageDraw

import panels as P
from kin import HERE, RobotKin
from sensors import SPEC
from view import LabView

FPS, SEG = 30, HERE / "cache" / "film"
PHASE = {"reach": "reach", "press": "press", "slide": "slide along the face", "lift": "lift", "hold": "hold", "slip": "grip loosens, block slips", "hold again": "hold again"}
VIEWH = 476


def cool():
    t = int(subprocess.run(["nvidia-smi", "--query-gpu=temperature.gpu", "--format=csv,noheader"], capture_output=True, text=True).stdout.split()[0])
    if t > 75:
        raise SystemExit(f"stopped: graphics chip at {t} C, run again later")


def cams():
    S = P.Show(HERE / "cache" / "show.npz", RobotKin())
    v = LabView(1, "block", (640, 480))
    r, out = np.random.default_rng(0), {k: [] for k in ("wr", "wd", "hr", "hd")}
    for j in range(S.n):
        v.pose(0, S.z["q"][j], {"block": S.z["obj"][j]})
        for a, b, c in (("wr", "wd", "wrist"), ("hr", "hd", "head")):
            s = SPEC[c + "_camera"]
            img, z = v.shot(cam=c + "0", size=tuple(s["pixels"]), depth=True)
            out[a].append(np.clip(img + r.normal(0, s["noise"], img.shape), 0, 255).astype(np.uint8))
            out[b].append((z + r.normal(0, s["depth_noise_m"], z.shape)).astype(np.float16))
    np.savez_compressed(HERE / "cache" / "show_cams.npz", **{k: np.array(x) for k, x in out.items()})


def load():
    from slip_cam import flow
    S = P.Show(HERE / "cache" / "show.npz", RobotKin())
    z = np.load(HERE / "cache" / "show_cams.npz")
    z = {k: z[k] for k in z.files}
    S.frames([(z["wr"][j], z["wd"][j].astype(float), z["hr"][j], z["hd"][j].astype(float)) for j in range(S.n)])
    S.trace[3] = [np.abs(flow(z["wr"], 5))]
    return S


def columns(v, S, j):
    """Five stations next to each other, each with its panel above."""
    im = Image.new("RGB", (1920, 1080), P.BG); d = ImageDraw.Draw(im)
    for i in range(5):
        o = (i - 2) * 2.0
        img = v.shot((.33, -.10 + o, .885), .66, 152, -12, size=(576, 714), fovy=40)
        img = (255 * (img / 255.0) ** .74).astype(np.uint8)                 # exposure: the robot is black
        im.paste(Image.fromarray(img).resize((W0, VIEWH), Image.LANCZOS), (i * W0, 60 + P.H))
        im.paste(P.panel(i, S, j), (i * W0, 54))
        if i:
            d.line([i * W0, 54, i * W0, 1080], fill=(8, 12, 16), width=3)
    d.text((18, 27), "Five stations, one identical physical episode, five ways of sensing", font=P.F[19, True], fill=P.INK, anchor="lm")
    d.text((1902, 27), PHASE[str(S.z["phase"][j])], font=P.F[19, True], fill=P.C2, anchor="rm")
    return im


W0 = P.W


def view(size):
    return LabView(5, "block", size, shadow=4096)


def put(v, S, j, screens=False):
    for i in range(5):
        v.pose(i, S.z["q"][j], {"block": S.z["obj"][j]})
        if screens:
            v.screen(i, P.live(i, S, j).resize((768, 432), Image.LANCZOS))


def plan(S):
    """Which recorded step each film frame shows: wide shot, then columns, the slip in slow motion."""
    ph = S.z["phase"].astype(str)
    a, b = np.flatnonzero(ph == "press")[0], np.flatnonzero(S.sliding & (ph == "slip"))
    s0, s1 = b[0] - 8, b[-1] + 12
    out, t = [], 0.0
    while t < S.n - 1:
        out.append(("wide" if t < a + 45 else "columns", int(t), s0 <= t <= s1))
        t += (50 / FPS) * (.16 if s0 <= t <= s1 else 1.0)
    return out + [out[-1]] * 20


def main(what):
    if what == "cams":
        return cams()
    S = load()
    if what == "still":
        cool()
        v = view((1536, 2 * VIEWH))
        j = int(np.argmax(np.where(S.z["phase"] == "slip", S.speed, 0))) + 3
        put(v, S, j)
        columns(v, S, j).save(HERE / "pictures" / "sensors_row.jpg", quality=93)
        return
    fr = plan(S)
    SEG.mkdir(exist_ok=True)
    print(len(fr) / FPS, "seconds", flush=True)
    v = view((1920, 1080))
    for a in range(0, len(fr), 60):
        f = SEG / f"{a:04d}.mp4"
        if f.exists():
            continue
        cool()
        import imageio.v2 as iio
        tmp = SEG / "part.mp4"
        w = iio.get_writer(tmp, fps=FPS, codec="libx264", quality=None, macro_block_size=8, output_params=["-crf", "17", "-pix_fmt", "yuv420p"])
        for n, (kind, j, slow) in enumerate(fr[a:a + 60], a):
            if kind == "wide":
                put(v, S, j, True)
                x = n / 90
                im = Image.fromarray(v.shot((-.2 - .1 * x, .25 - .25 * x, 1.32), 5.9 - .7 * x, 203 - 12 * x, -5, fovy=45))
            else:
                put(v, S, j)
                im = columns(v, S, j)
                if slow:
                    ImageDraw.Draw(im).text((960, 27), "slow motion x 0.16", font=P.F[17, True], fill=P.HOT, anchor="lm")
            w.append_data(np.asarray(im))
        w.close(); tmp.replace(f)
        print("piece", a, flush=True)
    import imageio_ffmpeg
    lst = SEG / "list.txt"
    lst.write_text("".join(f"file '{p.name}'\n" for p in sorted(SEG.glob("0*.mp4"))))
    subprocess.run([imageio_ffmpeg.get_ffmpeg_exe(), "-y", "-loglevel", "error", "-f", "concat", "-i", str(lst), "-c", "copy", "-movflags", "+faststart",
                    str(HERE / "videos" / "sensors.mp4")], check=True, cwd=SEG)
    print("ALL_DONE")


if __name__ == "__main__":
    main(sys.argv[1])
