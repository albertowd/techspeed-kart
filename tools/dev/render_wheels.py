"""Close-up renders of the wheels (tyre texture, the tyre meeting the rim) after a wheel change, written to
build/renders/<variant>_wheel_<view>.jpg.

    python tools/dev/render_wheels.py [rental|rental_v1|racing ...]
"""
import os
import sys

from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
import blender_bridge as bb  # noqa: E402
from kart_model import Y_FRONT, Y_REAR  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(HERE))
OUT = os.path.join(ROOT, "build", "renders")
F, R = Y_FRONT, Y_REAR
VIEWS = [  # name, camera, target, lens
    ("front_right", (1.05, F + 0.45, 0.32), (0.56, F, 0.11), 70),        # the right front tyre, 3/4 from ahead
    ("rear_right", (1.15, R - 0.50, 0.38), (0.585, R, 0.12), 70),        # the right rear tyre, 3/4 from behind
    # grazing over the top of each rim's outer flange from outside: the tyre rolled over the lip
    ("rim_joint", (0.80, F + 0.06, 0.25), (0.625, F, 0.18), 120),
    ("rear_joint", (0.86, R - 0.06, 0.27), (0.675, R, 0.193), 120),
]


def main():
    os.makedirs(OUT, exist_ok=True)
    for variant in sys.argv[1:] or ["rental"]:
        bb.open_source(os.path.join(ROOT, "source", variant, variant + ".blend"))
        for name, cam, target, lens in VIEWS:
            tmp = os.path.join(OUT, "_%s_wheel_%s.png" % (variant, name))
            bb.render(tmp, cam, target, lens=lens, size=(1200, 800), samples=48)
            out = os.path.join(OUT, "%s_wheel_%s.jpg" % (variant, name))
            Image.open(tmp).convert("RGB").save(out, quality=92)
            os.remove(tmp)
            print("render", out)


if __name__ == "__main__":
    main()
