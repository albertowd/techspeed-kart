"""rFactor 2 converter, first stage: source .blend -> build/rf2/Vehicles/TechspeedKart/, a vehicle folder for rF2's
Mod Mode (ModDev/Vehicles), installed there with --install.

    python tools/export_rf2.py [rental|rental_v1 ...] [--install]

What it writes (tools/gmt.py writes the meshes):

    maps/ts_<variant>_body_<lod>_<n>.gmt     the kart (frame, bodywork, engine, seat, protector) at three details,
                                            split where one file would pass the GMT's 65535 vertices
    maps/ts_<variant>_swheel.gmt             the steering wheel (the WHEEL instance), about its centre
    maps/ts_<variant>_<lf|rf|lr|rr>_tire.gmt the tyre and rim of each wheel (the xxTIRE instances), about its centre
    maps/ts_<variant>_<lf|rf>_spindle.gmt    the front knuckles (LFSPINDLE, RFSPINDLE), about the kingpin
    maps/ts_<variant>_coll.gmt               a closed box round the kart (collision)
    maps/ts_*.tga                            the textures: the livery and carbon, one solid colour per other material
    techspeed_<variant>.gen, teams/*.veh     the graphics file (instances and LODs) and a vehicle per engine

Physics are not made yet: the .veh files point at Studio 397's SkipBarber sample (ModDev/Vehicles/SkipBarber) for
the hdv, sounds, cameras and cockpit, so the kart can be looked at in Mod Mode. They drive and sit like the SkipBarber
(its wheels' places, its size).

Axes: rFactor 2 is Y-up with +X to the left and +Z backwards: (x, y, z) of the source -> (-x, z, -y). That turns the
source's counter-clockwise triangles clockwise, as rF2 has them, with the indices as they are.
"""
import os
import shutil
import sys

import numpy as np
from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import blender_bridge as bb  # noqa: E402
import gmt  # noqa: E402
from cars import CARS, BUILD_VARIANTS  # noqa: E402
from export_ac import AC_LODS, merge_baked  # noqa: E402
from export_evo import srgb8  # noqa: E402
from materials import MATERIALS  # noqa: E402

ROOT = os.path.dirname(HERE)
OUT = os.path.join(ROOT, "build", "rf2", "Vehicles", "TechspeedKart")
RF2_MODDEV = r"D:\SteamLibrary\steamapps\common\rFactor 2\ModDev\Vehicles"
SAMPLE = "SkipBarber"                       # the stand-in physics (ModDev/Vehicles/SkipBarber)
TO_RF2 = np.array([[-1.0, 0, 0], [0, 0, 1.0], [0, -1.0, 0]])
# body details: (suffix, AC LOD reduction, LOD in, LOD out) as the sample's MAX settings
BODY_LODS = [("max", None, 0, 15), ("med", AC_LODS[1][3], 15, 60), ("low", AC_LODS[2][3], 60, 400)]
CORNERS = {"LF": "lf", "RF": "rf", "LR": "lr", "RR": "rr"}


def world(nodes, b):
    m = bb.node_world(nodes, b.node)
    return bb.Baked(b.name, b.node, b.material, b.pos @ m[:3, :3].T + m[:3, 3], b.nrm @ m[:3, :3].T, b.uv, b.tris)


def part(b):
    """Which rF2 instance a baked piece goes in."""
    if b.node.startswith("STEER_HR"):
        return "swheel"
    if b.node.startswith("WHEEL_") and (b.material == "tyre" or b.material.startswith("rim")):
        return CORNERS[b.node[-2:]] + "_tire"
    if b.node in ("SUSP_LF", "SUSP_RF"):
        return CORNERS[b.node[-2:]] + "_spindle"
    return "body"


class Textures:
    """One TGA per material: the source's texture, or a solid colour."""

    def __init__(self, maps, tex_dir, prefix):
        self.maps, self.tex_dir, self.prefix, self.done = maps, tex_dir, prefix, {}

    def __call__(self, mat):
        if mat in self.done:
            return self.done[mat]
        spec = MATERIALS.get(mat, {})
        name = "%s_%s.tga" % (self.prefix, mat)
        path = os.path.join(self.maps, name)
        if spec.get("texture") and os.path.exists(os.path.join(self.tex_dir, spec["texture"])):
            Image.open(os.path.join(self.tex_dir, spec["texture"])).convert("RGB").save(path)
        else:
            metal = spec.get("metal", 0.0) > 0.5
            Image.new("RGB", (8, 8), srgb8(spec.get("color", (0.5, 0.5, 0.5)), hi=230 if metal else 210)).save(path)
        self.done[mat] = name
        return name


def to_rf2(parts, origin):
    """World Baked pieces -> rF2-frame meshes about `origin` (world, source frame)."""
    o = np.asarray(origin, float)
    return [bb.Baked(p.name, p.node, p.material, (p.pos - o) @ TO_RF2.T, p.nrm @ TO_RF2.T, p.uv, p.tris) for p in parts]


def write_part(path, name, origin, parts, tex):
    """One GMT of pieces (a sub-mesh per material); returns its triangle count."""
    mats, meshes = [], []
    for p in to_rf2(parts, origin):
        if p.material not in mats:
            mats.append(p.material)
        meshes.append((p.pos, p.nrm, p.uv, p.tris, mats.index(p.material)))
    gmt.write(path, name, tuple(float(v) for v in np.asarray(origin) @ TO_RF2.T), meshes,
              [("TS_" + m.upper(), tex(m)) for m in mats])
    return sum(len(p.tris) for p in parts)


def split(parts, limit=gmt.MAX_VERTS):
    """Pieces into groups under `limit` vertices and triangles each (one GMT per group: the face table's vertex and
    plane indices are 16-bit)."""
    groups, cur, n, t = [], [], 0, 0
    for p in sorted(parts, key=lambda p: -len(p.pos)):
        if cur and (n + len(p.pos) > limit or t + len(p.tris) > limit):
            groups.append(cur)
            cur, n, t = [], 0, 0
        cur.append(p)
        n += len(p.pos)
        t += len(p.tris)
    if cur:
        groups.append(cur)
    return groups


def collision(nodes, full):
    """The collision box (as the AC collider), in world coordinates."""
    from export_lfs import collision as box
    from export_ac import hardpoints
    return box(hardpoints(nodes, full))


GEN = """// %(name)s: graphics. Written by tools/export_rf2.py.
SearchPath=<VEHDIR>
SearchPath=TechspeedKart
SearchPath=<VEHDIR>TechspeedKart\\maps
SearchPath=TechspeedKart\\maps
// the stand-in physics' own files (cameras, cockpit, sounds) are found in the sample's folder
SearchPath=<VEHDIR>SkipBarber
SearchPath=SkipBarber
MASFile=SkipBarber\\SkipBarber_Sounds.mas
MASFile=cmaps.mas

Instance=SLOT<ID>
{
  Moveable=True
%(body)s
  MeshFile=%(coll)s Render=False CollTarget=True HATTarget=False LODIn=(0) LODOut=(200)
  Actor=VEHICLE

  Instance=WHEEL
  {
    Moveable=True
    MeshFile=%(swheel)s CollTarget=False HATTarget=False ShadowCaster=(True, Solid) LODIn=(0) LODOut=(40) Reflect=True
  }
%(tires)s
}
"""

TIRE = """  Instance=%(inst)s
  {
    Moveable=True
    MeshFile=%(mesh)s CollTarget=False HATTarget=False ShadowCaster=(True, Solid) LODIn=(0) LODOut=(300) Reflect=True
  }
"""

VEH = """// %(name)s. Written by tools/export_rf2.py: the physics, sounds, cameras and cockpit are still Studio 397's
// SkipBarber sample's (ModDev\\Vehicles\\SkipBarber), so the kart can be looked at in Mod Mode.
DefaultLivery="%(livery)s"
HDVehicle=%(sample)s\\%(sample)s.hdv
Graphics=TechspeedKart\\techspeed_%(variant)s.gen
Spinner=TechspeedKart\\techspeed_%(variant)s.gen
GenString=
Sounds=skipbarber_snd.json
Cameras=%(sample)s.cam
HeadPhysics=HeadPhysics.ini
Cockpit=%(sample)s_cockpitinfo.ini
Upgrades=%(sample)s_upgrades.ini
Number=%(number)d
Team="Techspeed"
PitGroup="Group1"
Driver="Techspeed %(number)d"
Description="%(name)s"
Engine="%(engine)s"
Manufacturer="Techspeed"
Classes="Techspeed_Rental"
FullTeamName="Techspeed"
Category="Techspeed, Rental"
"""


def export(variant):
    src = os.path.join(ROOT, "source", variant, variant + ".blend")
    bb.open_source(src)
    maps = os.path.join(OUT, "maps")
    os.makedirs(maps, exist_ok=True)
    os.makedirs(os.path.join(OUT, "teams"), exist_ok=True)
    prefix = "ts_" + variant
    tex = Textures(maps, os.path.join(ROOT, "source", variant, "textures"), prefix)
    nodes, full = bb.collect()
    report = []

    # the body at three details
    body_lines = []
    for suffix, red, lod_in, lod_out in BODY_LODS:
        baked = full if red is None else bb.collect(red)[1]
        parts = [world(nodes, b) for b in merge_baked(baked) if part(b) == "body"]
        for n, grp in enumerate(split(parts)):
            name = "%s_body_%s_%d" % (prefix, suffix, n)
            tris = write_part(os.path.join(maps, name + ".gmt"), name, (0, 0, 0), grp, tex)
            body_lines.append("  MeshFile=%s.gmt CollTarget=False HATTarget=False LODIn=(%d) LODOut=(%d) "
                              "ShadowCaster=(True, Solid) Reflect=NoLOD" % (name, lod_in, lod_out))
            report.append("%s: %d vertices, %d triangles" % (name, sum(len(p.pos) for p in grp), tris))

    # the steering wheel, the tyres and the front knuckles, each about its own centre
    singles = {}
    for b in merge_baked(full):
        k = part(b)
        if k != "body":
            singles.setdefault(k, []).append(world(nodes, b))
    origins = {"swheel": bb.node_world(nodes, "STEER_HR")[:3, 3]}
    for key, c in CORNERS.items():
        origins[c + "_tire"] = bb.node_world(nodes, "WHEEL_" + key)[:3, 3]
        if "SUSP_" + key in nodes:
            origins[c + "_spindle"] = bb.node_world(nodes, "SUSP_" + key)[:3, 3]
    files = {}
    for k, parts in sorted(singles.items()):
        name = "%s_%s" % (prefix, k)
        tris = write_part(os.path.join(maps, name + ".gmt"), name, origins[k], parts, tex)
        files[k] = name + ".gmt"
        report.append("%s: %d vertices, %d triangles" % (name, sum(len(p.pos) for p in parts), tris))
    name = "%s_coll" % prefix
    write_part(os.path.join(maps, name + ".gmt"), name, (0, 0, 0), [collision(nodes, full)], tex)

    tires = ""
    for key, c in CORNERS.items():
        tires += TIRE % dict(inst=key + "TIRE", mesh=files[c + "_tire"])
        if c + "_spindle" in files:
            tires += TIRE % dict(inst=key + "SPINDLE", mesh=files[c + "_spindle"])
    vname = "Techspeed Rental " + ("v1" if variant.endswith("v1") else "v2")
    with open(os.path.join(OUT, "techspeed_%s.gen" % variant), "w", newline="\r\n") as f:
        f.write(GEN % dict(name=vname, body="\n".join(body_lines), coll=name + ".gmt", swheel=files["swheel"],
                           tires=tires))
    livery = "%s_livery.dds" % prefix
    Image.open(os.path.join(ROOT, "source", variant, "textures", "body_livery.png")).convert("RGBA").save(
        os.path.join(OUT, "teams", livery))
    for n, (car_id, car) in enumerate(c for c in CARS.items() if c[1]["source"] == variant):
        with open(os.path.join(OUT, "teams", "%s.veh" % car_id), "w", newline="\r\n") as f:
            f.write(VEH % dict(name=car["name"], livery=livery, sample=SAMPLE, variant=variant, number=n + 1,
                               engine=car["engine"]))
    print("rF2: wrote", OUT, "(%s)" % variant)
    for line in report:
        print("  ", line)


def install():
    dst = os.path.join(RF2_MODDEV, "TechspeedKart")
    if not os.path.isdir(RF2_MODDEV):
        print("rF2: no ModDev\\Vehicles folder at", RF2_MODDEV)
        return
    if os.path.isdir(dst):
        shutil.rmtree(dst)
    shutil.copytree(OUT, dst)
    print("rF2: installed in", dst)


if __name__ == "__main__":
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    if os.path.isdir(OUT):
        shutil.rmtree(OUT)
    for v in args or BUILD_VARIANTS:
        export(v)
    if "--install" in sys.argv:
        install()
