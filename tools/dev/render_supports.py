"""Close-up renders of the protector's supports (the rubber mounts between the protector and the frame) and the
wheels' valves, written to build/renders/<variant>_support_<view>.jpg.

    python tools/dev/render_supports.py [rental ...] [--views a,b]
"""
import os
import sys

from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
import blender_bridge as bb  # noqa: E402
from kart_model import (PROTECTOR_FRONT, PROTECTOR_REAR, PROTECTOR_SIDE, PROTECTOR_SIDE_P, Y_FRONT,  # noqa: E402
                        Y_REAR, protector_front_y, warp_y)

ROOT = os.path.dirname(os.path.dirname(HERE))
OUT = os.path.join(ROOT, "build", "renders")
W = lambda y: float(warp_y(y))   # noqa: E731  (drawn y to the model's, stretched to the real wheelbase)
FD = (0.445, W(protector_front_y(0.445)))          # the front diagonal's support
SF = (PROTECTOR_SIDE_P, 0.237)                      # the side ones (real y)
SR = (PROTECTOR_SIDE, -0.281)
VIEWS = {  # camera, target, lens
    "front_diag": ((0.95, FD[1] + 0.55, 0.30), (FD[0], FD[1], 0.09), 55),
    "front_diag_top": ((0.30, FD[1] + 0.05, 0.75), (FD[0] - 0.05, FD[1] - 0.05, 0.06), 40),
    "front_centre": ((0.25, W(PROTECTOR_FRONT) + 0.45, 0.35), (0.0, W(PROTECTOR_FRONT) - 0.05, 0.08), 45),
    "front_inside": ((0.05, W(PROTECTOR_FRONT) - 0.45, 0.45), (0.30, W(PROTECTOR_FRONT) - 0.05, 0.07), 35),
    "side": ((1.30, 0.0, 0.35), (0.62, 0.0, 0.12), 40),
    "side_inside": ((0.30, -0.05, 0.55), (0.66, 0.0, 0.10), 30),
    "rear": ((0.55, W(PROTECTOR_REAR) - 0.70, 0.40), (0.42, W(PROTECTOR_REAR), 0.09), 45),
    "rear_inside": ((0.20, W(PROTECTOR_REAR) + 0.35, 0.55), (0.45, W(PROTECTOR_REAR) - 0.02, 0.08), 35),
    "valve": ((0.95, Y_FRONT + 0.25, 0.22), (0.62, Y_FRONT, 0.11), 70),
    # the rims nearly square on, over the protector (as 514273209)
    "rim_front": ((1.15, Y_FRONT + 0.12, 0.30), (0.56, Y_FRONT, 0.11), 70),
    "rim_rear": ((1.20, Y_REAR - 0.12, 0.30), (0.585, Y_REAR, 0.12), 70),
    # the nose wing's end ahead of the right front tyre, from outside-front and from inside-behind
    "wing_end": ((0.95, W(0.78) + 0.35, 0.30), (0.52, W(0.69), 0.20), 50),
    "wing_end_in": ((0.25, W(0.55), 0.40), (0.52, W(0.69), 0.19), 45),
    "wing_end_low": ((0.80, W(0.62), 0.10), (0.52, W(0.70), 0.20), 45),
    "wing_end_out": ((1.05, W(0.62), 0.34), (0.50, W(0.73), 0.17), 45),       # as the user's sketch: outside, behind
    "wing_end_on":((0.85, W(0.69) - 0.48, 0.24), (0.50, W(0.69), 0.21), 50),      # square onto the end cut
    "wing_end_cockpit": ((0.10, W(0.40), 0.55), (0.48, W(0.72), 0.18), 40),
    # the bodywork hidden ("bare_"): the frame, the protector and its supports
    "bare_top": ((0.0, 0.0, 4.0), (0.0, 0.001, 0.0), ("ortho", 2.4)),
    "bare_front": ((0.50, W(PROTECTOR_FRONT) - 0.15, 0.55), (0.38, W(PROTECTOR_FRONT) - 0.12, 0.07), ("ortho", 0.75)),
    "bare_front_q": ((-0.25, W(PROTECTOR_FRONT) - 0.75, 0.75), (0.35, W(PROTECTOR_FRONT) - 0.05, 0.05), 35),
    "bare_side_q": ((0.15, -0.55, 0.70), (0.66, 0.05, 0.08), 32),
    "bare_rear_q": ((0.05, W(PROTECTOR_REAR) + 0.70, 0.75), (0.45, W(PROTECTOR_REAR) - 0.02, 0.06), 35),
}
BODY = ("nose", "sidepod_", "rear_cover", "front_panel", "seat", "engine_", "floor_", "pod_", "fuel_", "air_", "carb",
        "exhaust_", "muffler", "steer_", "tyre_", "rim_", "nerf_")


def bare(on):
    import bpy
    for o in bpy.data.objects:
        if o.type == "MESH" and o.name.startswith(BODY) and not o.get("alternative"):
            o.hide_render = on


def main():
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    views = list(VIEWS)
    if "--views" in sys.argv:
        views = sys.argv[sys.argv.index("--views") + 1].split(",")
        args = [a for a in args if a != sys.argv[sys.argv.index("--views") + 1]]
    os.makedirs(OUT, exist_ok=True)
    for variant in args or ["rental"]:
        bb.open_source(os.path.join(ROOT, "source", variant, variant + ".blend"))
        for name in views:
            cam, target, lens = VIEWS[name]
            bare(name.startswith("bare_"))
            tmp = os.path.join(OUT, "_%s_support_%s.png" % (variant, name))
            kw = dict(ortho=lens[1]) if isinstance(lens, tuple) else dict(lens=lens)
            bb.render(tmp, cam, target, size=(1000, 700) if name != "bare_top" else (900, 1300), samples=24, **kw)
            out = os.path.join(OUT, "%s_support_%s.jpg" % (variant, name))
            Image.open(tmp).convert("RGB").save(out, quality=90)
            os.remove(tmp)
            print("render", out)


if __name__ == "__main__":
    main()
