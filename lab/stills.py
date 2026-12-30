"""Pictures of the lab: python stills.py [row|station]. Needs cache/ep_cube.npz (python demo.py cube 0)."""
import sys

import numpy as np
from PIL import Image

from kin import HERE
from view import LabView


def main(what="row"):
    ep = np.load(HERE / "cache" / "ep_cube.npz")
    n = 5 if what == "row" else 3
    v = LabView(n, "cube", (2560, 1440), goals=[ep["obs_task"][0, -2:]] * n)
    T = len(ep["t"])
    for i, k in enumerate((.36, .52, .62, .74, .20) if n == 5 else (.2, .60, .75)):
        j = int(k * (T - 1))
        v.pose(i, ep["q"][j], {"cube": ep["obj_cube"][j]})
    img = v.shot((.0, .62, 1.10), 6.6, 215, -7.5, fovy=47) if what == "row" else v.shot((.16, .02, 1.10), 2.1, 156, -13, fovy=46)
    img = (255 * (img / 255.0) ** .85).astype(np.uint8)                     # exposure
    im = Image.fromarray(img).resize((1920, 1080), Image.LANCZOS)
    im.save(HERE / "pictures" / f"lab_{what}.jpg", quality=92)


if __name__ == "__main__":
    main(*sys.argv[1:])
