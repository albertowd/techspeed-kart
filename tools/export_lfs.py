"""Live for Speed converter, first stage: source .blend -> build/lfs/<variant>/, what the LFS Editor's modeller and
vehicle editor start from, and the OBJ files copied into the LFS Editor's data/obj folder (where its modeller imports
from; the editor is an install of its own, D:\\LFS_EDITOR).

    python tools/export_lfs.py [rental|rental_v1 ...] [--no-install]

LFS vehicle mods are made in the LFS Editor (a separate download from lfs.net; mods need an S3 licence), tested from
the editor ("test mod in LFS", then garage > mods in single player) and published through lfs.net after a review.
Its modeller imports an OBJ's points and triangles only (no texture mapping, no materials), up to 32768 vertices a
file, in metres, Z up with the front towards +Y:

    obj/techspeed_<variant>_body.obj       LOD1: frame, bodywork, engine, seat, protector (all but the wheels and
                                           the steering wheel)
    obj/techspeed_<variant>_lod2.obj       LOD2, the shadow and distance mesh (under 8192 triangles)
    obj/techspeed_<variant>_collision.obj  LOD3, the physics / collision mesh: a closed box, 28 triangles, 16 points
    obj/techspeed_<variant>_steer.obj      the steering wheel subobject, flat in its own frame about its centre
    spec.json, README.md                   every figure the vehicle editor's pages ask for, from cars.py

LFS makes the wheels itself from figures (tyre width, aspect ratio, rim size, spokes), so they are in spec.json, not
in an OBJ, and it has its own driver. (LFS Editor docs: en.lfsmanual.net/wiki/LFS_Editor and lfs.net/ed_man.)

Axes: LFS is Z-up with +Y forward and +X to the right, the source's own frame, so the points go over as they are
(OBJ_AXES); the origin is on the ground halfway between the axles.
"""
import json
import math
import os
import shutil
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import blender_bridge as bb  # noqa: E402
from cars import CARS, BUILD_VARIANTS, governed_torque, kmh_per_rpm  # noqa: E402
from export_ac import AC_LODS, hardpoints, merge_baked  # noqa: E402

ROOT = os.path.dirname(HERE)
OUT = os.path.join(ROOT, "build", "lfs")
LFS_OBJ = r"D:\LFS_EDITOR\data\obj"    # the LFS Editor's import folder (the editor is its own install)
MAX_VERTS = 32768                       # the modeller's limit per OBJ
LOD2_TRIS = 8192                        # the shadow / distance LOD's limit
# source (x right, y forward, z up) -> the OBJ file's axes: LFS's frame is the source's
OBJ_AXES = np.eye(3)
# detail to try, highest first, until a part fits: the full source, then the AC LODs B and C (LOD1), D (LOD2)
DETAIL = [None, AC_LODS[1][3], AC_LODS[2][3]]
# (AC's LOD D keeps 500 triangles an object, too many over the kart's ~170 parts for LOD2's limit)
LOD2_DETAIL = [dict(AC_LODS[3][3], min_tris=40, drop=0.08), dict(AC_LODS[3][3], ratio=0.02, min_tris=16, drop=0.15),
               dict(AC_LODS[3][3], ratio=0.01, min_tris=12, drop=0.25, loose=0.1)]


def world(nodes, b):
    m = bb.node_world(nodes, b.node)
    return bb.Baked(b.name, b.node, b.material, b.pos @ m[:3, :3].T + m[:3, 3], b.nrm @ m[:3, :3].T, b.uv, b.tris)


def group(b):
    if b.node.startswith("STEER_HR"):
        return "steer"
    # a wheel is its rim and tyre (LFS makes those); what else hangs on the wheel nodes (the rear axle, its disc and
    # sprocket) is body
    if b.node.startswith("WHEEL_") and (b.material == "tyre" or b.material.startswith("rim")):
        return "wheel"
    return "body"


def write_obj(path, parts, comment=""):
    """parts: Baked -> one OBJ (an `o` per part) with normals (LFS works out smoothing from them). Returns the vertex
    count."""
    lines = ["# %s" % comment, "# metres; Z up, +Y forward, +X right (LFS); from tools/export_lfs.py"]
    base = 1
    for b in parts:
        p = b.pos @ OBJ_AXES.T
        n = b.nrm @ OBJ_AXES.T
        lines.append("o %s" % b.name)
        lines += ["v %.5f %.5f %.5f" % tuple(v) for v in p]
        lines += ["vn %.4f %.4f %.4f" % tuple(v) for v in n]
        lines += ["f %d//%d %d//%d %d//%d" % (a + base, a + base, c + base, c + base, d + base, d + base)
                  for a, c, d in b.tris]
        base += len(p)
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        f.write("\n".join(lines) + "\n")
    return base - 1


def collision(hp):
    """A closed octagonal box round the kart, floor to seat height, as the AC collider (16 points, 28 triangles)."""
    lo, hi = hp["bbox"]
    x0, x1, y0, y1 = lo[0], hi[0], lo[1], hi[1]
    z0, z1 = 0.03 + hp["lift"], 0.30 + hp["lift"]
    c = 0.18
    plan = [(x0 + c, y0), (x1 - c, y0), (x1, y0 + c), (x1, y1 - c), (x1 - c, y1), (x0 + c, y1), (x0, y1 - c), (x0, y0 + c)]
    pos = np.array([(x, y, z0) for x, y in plan] + [(x, y, z1) for x, y in plan], float)
    n = len(plan)
    tris = []
    for i in range(n):
        j = (i + 1) % n
        tris += [(i, j, n + j), (i, n + j, n + i)]
    for i in range(1, n - 1):
        tris += [(0, i + 1, i), (n, n + i, n + i + 1)]
    tris = np.array(tris)
    nrm = pos - pos.mean(0)
    nrm /= np.linalg.norm(nrm, axis=1)[:, None]
    return bb.Baked("collision", "BODY", "collision", pos, nrm, np.zeros((len(pos), 2)), tris)


def wheel_figures(W, key):
    """A wheel as the vehicle editor sets it: tyre width (mm), aspect ratio (%), rim diameter (inches)."""
    w = W[key]
    return {"tyre_width_mm": round(w["width"] * 1000),
            "aspect_ratio_pct": round(100 * (w["radius"] - w["rim_radius"]) / w["width"]),
            "rim_diameter_in": round(2 * w["rim_radius"] / 0.0254, 1), "overall_diameter_m": round(2 * w["radius"], 3)}


def engine_figures(car):
    """The vehicle editor's engine page (LFS draws its curve from these): peak torque and peak power with their rpm,
    from the governed curve, idle, and the redline where the governor has the throttle shut."""
    pts = governed_torque(car, step=25)
    t_rpm, t_max = max(pts, key=lambda p: p[1])
    p_rpm, p_max = max(((r, t * r * math.pi / 30 / 1000) for r, t in pts), key=lambda p: p[1])
    shut = car["governor"][1] if car.get("governor") else car["limiter"]
    return {"cylinders": 1, "displacement_cc": car["cc"], "idle_rpm": car["idle"], "redline_rpm": shut,
            "max_torque_nm": round(t_max, 1), "max_torque_rpm": int(t_rpm),
            "max_power_kw": round(p_max, 2), "max_power_rpm": int(p_rpm)}


def spec(variant, hp):
    """What the vehicle editor asks for, per engine, from cars.py (the same figures the AC and BeamNG builds use)."""
    W = hp["wheels"]
    out = {}
    for car_id, car in CARS.items():
        if car["source"] != variant:
            continue
        ratio = car["chain"][1] / car["chain"][0]
        out[car_id] = {
            "name": car["name"], "engine": car["engine"],
            "class": "kart", "suspension": "rigid (karts only)", "open_differential": False,
            "mass_kg_with_80kg_driver": car["mass"], "front_weight": car["front_weight"], "cg_height_m": car["cg_height"],
            "wheelbase_m": round(hp["wheelbase"], 3),
            "track_m": {"front": round(hp["track_f"], 3), "rear": round(hp["track_r"], 3)},
            "wheels": {"front": wheel_figures(W, "LF"), "rear": wheel_figures(W, "LR")},
            "engine_page": engine_figures(car),
            "engine_torque_nm_full_throttle": [[int(r), round(t, 2)] for r, t in governed_torque(car)],
            "torque_note": ("Honda's net figures at the crank, with the governor closing the throttle from %d to %d rpm"
                            % tuple(car["governor"])) if car.get("governor") else "crank torque",
            "engine_inertia_kgm2": car["engine_inertia"],
            "drive": {"gears": 1, "reverse": False, "neutral": False, "final_ratio": round(ratio, 4),
                      "chain": "%d/%d" % tuple(car["chain"]), "chain_efficiency": car["chain_eff"],
                      "clutch": "centrifugal, bites at %d rpm, locked at %d" % tuple(car["clutch_engage"]),
                      "km_h_per_rpm": round(kmh_per_rpm(car, W["LR"]["radius"]), 5), "rear_axle": "solid (locked)"},
            "brakes": {"torque_nm": car["brake_torque"], "front_share": car["brake_front_share"],
                       "note": "one disc on the rear axle" if car["brake_front_share"] == 0 else ""},
            "aero": {"drag_area_m2": car["drag_area"], "frontal_area_m2": car["frontal_area"], "lift": 0},
            "tyre_rolling_resistance": car["rolling_crr"],
            "steering": {"wheel_lock_deg": car["steer_lock"], "ratio": car["steer_ratio"]},
            "fuel_l": {"start": car["fuel_l"], "tank": car["fuel_max"]},
            "top_speed_kmh": car["top_kmh"],
        }
    return out


README = """# %(name)s for Live for Speed (first stage)

Made by `tools/export_lfs.py` from the kart's source. LFS vehicle mods are built in the **LFS Editor** (a separate
download from lfs.net; mods need an S3 licence), tested from the editor ("test mod in LFS", then garage > mods in
single player) and published on lfs.net after a review. Nothing here has been through the editor yet.

## The meshes (in `obj/`, and copied to the LFS Editor's `data\\obj` folder)

%(parts)s

The modeller imports points and triangles only: texture mapping, materials and colours are set in the editor, and
the skin is a 1024 or 2048 square JPG in `data\\skins`. The files are in metres, Z up, +Y forward, +X right, with the
origin on the ground halfway between the axles. LFS makes the wheels from the figures in `spec.json` and has its own
driver. The steering wheel is flat in its own frame (the editor sets its angle):

%(centres)s

## The figures

`spec.json` has, for each engine, everything the vehicle editor's pages ask for: the class (kart, rigid suspension, no
open differential: the solid axle), mass and its balance, the wheelbase and tracks, the wheels as the editor sets
them, the engine page (one cylinder, its cc, idle, the redline where the governor shuts the throttle, peak torque
and peak power with their rpm; LFS draws its curve from those) with Honda's full curve for reference, the single
chain ratio behind a centrifugal clutch, the rear-only brake, drag, rolling resistance, steering and fuel.
"""


def export(variant, install=True):
    src = os.path.join(ROOT, "source", variant, variant + ".blend")
    bb.open_source(src)
    out = os.path.join(OUT, variant)
    if os.path.isdir(out):
        shutil.rmtree(out)
    objdir = os.path.join(out, "obj")
    os.makedirs(objdir)
    nodes, full = bb.collect()
    hp = hardpoints(nodes, full)
    bakes = {None: full}
    files, centres = [], []

    def baked(detail):
        key = json.dumps(detail, sort_keys=True) if detail else None
        if key not in bakes:
            bakes[key] = bb.collect(detail)[1]
        return bakes[key]

    # LOD1: the body at the most detail that fits the import limit
    for detail in DETAIL:
        parts = [world(nodes, b) for b in merge_baked(baked(detail)) if group(b) == "body"]
        if sum(len(p.pos) for p in parts) <= MAX_VERTS:
            break
    name = "techspeed_%s_body.obj" % variant
    n = write_obj(os.path.join(objdir, name), parts, "%s LOD1 body" % variant)
    files.append("- `%s` (LOD1): %d vertices, %d triangles%s" % (name, n, sum(len(p.tris) for p in parts),
                                                             "" if detail is None else ", reduced to fit %d vertices" % MAX_VERTS))
    # LOD2: shadow and distance view, the body at low detail (LFS adds its own wheels), under LOD2_TRIS
    for detail in LOD2_DETAIL:
        parts = [world(nodes, b) for b in merge_baked(baked(detail)) if group(b) == "body"]
        if sum(len(p.tris) for p in parts) <= LOD2_TRIS:
            break
    name = "techspeed_%s_lod2.obj" % variant
    n = write_obj(os.path.join(objdir, name), parts, "%s LOD2 shadow / distance" % variant)
    files.append("- `%s` (LOD2, shadow and distance): %d vertices, %d triangles" % (name, n, sum(len(p.tris) for p in parts)))
    # LOD3: the physics / collision box
    name = "techspeed_%s_collision.obj" % variant
    write_obj(os.path.join(objdir, name), [collision(hp)], "%s LOD3 collision box" % variant)
    files.append("- `%s` (LOD3, physics and collision): 16 points, 28 triangles" % name)
    # the steering wheel subobject: flat in the wheel's own frame (the editor sets its angle), about its centre
    sw = bb.node_world(nodes, "STEER_HR")
    inv = np.linalg.inv(sw)
    parts = [world(nodes, b) for b in merge_baked(baked(None)) if group(b) == "steer"]
    parts = [bb.Baked(p.name, p.node, p.material, p.pos @ inv[:3, :3].T + inv[:3, 3], p.nrm @ inv[:3, :3].T, p.uv, p.tris)
             for p in parts]
    name = "techspeed_%s_steer.obj" % variant
    n = write_obj(os.path.join(objdir, name), parts, "%s steering wheel, in its own frame" % variant)
    files.append("- `%s` (steering wheel subobject): %d vertices, %d triangles" % (name, n, sum(len(p.tris) for p in parts)))
    centres.append("- steering wheel centre: (%.3f, %.3f, %.3f) m; its own axes in the kart: x (%.2f, %.2f, %.2f), "
                   "y (%.2f, %.2f, %.2f), z (%.2f, %.2f, %.2f)"
                   % tuple(float(v) for v in list(sw[:3, 3]) + list(sw[:3, 0]) + list(sw[:3, 1]) + list(sw[:3, 2])))

    json.dump(spec(variant, hp), open(os.path.join(out, "spec.json"), "w", encoding="utf-8"), indent=1)
    with open(os.path.join(out, "README.md"), "w", encoding="utf-8", newline="\n") as f:
        f.write(README % dict(name="Techspeed Rental " + ("v1" if variant.endswith("v1") else "v2"),
                              parts="\n".join(files), centres="\n".join(centres)))
    print("LFS: wrote", out)
    for line in files:
        print("  ", line)
    if install and os.path.isdir(os.path.dirname(LFS_OBJ)):
        os.makedirs(LFS_OBJ, exist_ok=True)
        for f in os.listdir(objdir):
            shutil.copy2(os.path.join(objdir, f), os.path.join(LFS_OBJ, f))
        print("LFS: copied the OBJ files to", LFS_OBJ)


if __name__ == "__main__":
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    for v in args or BUILD_VARIANTS:
        export(v, install="--no-install" not in sys.argv)
