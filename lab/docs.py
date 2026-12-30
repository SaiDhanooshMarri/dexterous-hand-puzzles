"""Fill the generated tables in README.md from config/sensors.json and results/*.json:  python docs.py"""
import json
import re

from kin import HERE

J = lambda n: json.loads((HERE / n).read_text(encoding="utf-8"))


def sensors():
    L = ["| Sensor (name in code) | Where | Size | Resolution | Range | Rate | Noise (1 sigma) | Delay | Units |", "|---|---|---|---|---|---|---|---|---|"]
    for k, s in J("config/sensors.json").items():
        if k == "about":
            continue
        n = f"{s['noise']}"
        n += f" (arm {s['noise_arm']})" if "noise_arm" in s else ""
        n += f"; depth {1000 * s['depth_noise_m']:g} mm" if "depth_noise_m" in s else ""
        n += f"; markers {s['marker_noise_px']} px, dent {s['dent_noise_mm']} mm" if "marker_noise_px" in s else ""
        size = "x".join(map(str, s["size_mm"])) + " mm" if s["size_mm"] else "-"
        r = f"{s['range'][0]} to {s['range'][1]}" + (" m" if "depth_noise_m" in s else "")
        L.append(f"| {s['label']} (`{k}`) | {s['place']} | {size} | {s['resolution']} | {r} | {s['rate_hz']} Hz | {n} | {1000 * s['delay_s']:g} ms | {s['units']} |")
    return L


def sees():
    L = ["| Sensing | Sees | Cannot see |", "|---|---|---|"]
    return L + [f"| {s['label']} | {s['sees']} | {s['misses']} |" for k, s in J("config/sensors.json").items() if k != "about"]


def speed():
    R = J("results/speed.json")
    L = ["| Stations | One process each | One shared scene, 1 thread | One shared scene, 4 threads |", "|---|---|---|---|"]
    f = lambda r: f"{r['steps_per_s']:.0f} steps/s, {r['memory_mb']:.0f} MB"
    return L + [f"| {n} | " + " | ".join(f(R[f"{k} {n}"]) for k in ("processes", "one scene", "one scene, 4 threads")) + " |" for n in (1, 2, 4, 5)]


def slip():
    return (HERE / "results" / "slip.md").read_text().strip().splitlines()


def main():
    p = HERE / "README.md"
    t = p.read_text(encoding="utf-8")
    for n, fn in dict(sensors=sensors, sees=sees, speed=speed, slip=slip).items():
        body = "\n".join(fn())
        t, k = re.subn(rf"(<!-- {n} -->\n).*?(<!-- end -->)", lambda m: m.group(1) + body + "\n" + m.group(2), t, flags=re.S)
        assert k == 1, n
    p.write_text(t, encoding="utf-8")


if __name__ == "__main__":
    main()
