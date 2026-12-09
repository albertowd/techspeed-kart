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
    ts_*.hdv, .pm, _engine.ini, .tbc, .tgm   the kart's physics (tools/rf2_physics.py), one .hdv and engine per car
    ts_<variant>_cockpitinfo.ini             the sample's, with the kart's steering wheel axis
    ts_kart_snd.json, .cam, ...              the sounds, cameras and head physics: still Studio 397's SkipBarber
                                            sample's, copied from the game's ModDev/Vehicles/SkipBarber (rF2 finds a
                                            vehicle's references only in its own folder); the sounds without the
                                            four samples its sound bank lacks (rF2 warned of each on loading)

The .veh names are kept short: rF2 skips a vehicle whose .veh file name is over 23 characters.

Axes: rFactor 2 is Y-up with +X to the left and +Z backwards: (x, y, z) of the source -> (-x, z, -y). That turns the
source's counter-clockwise triangles clockwise, as rF2 has them, with the indices as they are. The meshes are placed
with the reference plane (rF2's y 0) rf2_physics.REF_HEIGHT over the ground, the frame the physics is written in.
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
import rf2_physics  # noqa: E402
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
VEH_NAME_MAX = 23                          # rF2 skips a vehicle whose .veh file name is longer
# the sample's files not copied: its graphics, its .hdv and its sounds (written cleaned: kart_sounds). Its other
# physics files (engine, chassis, .pm, tyres, upgrades) are copied though the karts use their own (rf2_physics):
# without them in the folder the karts had no engine or tyre sounds in game (which one rF2 wants is not known)
SAMPLE_SKIP = {"skipbarber.gen", "skipbarber_spinner.gen", "skipbarber.mas", "skipbarber.hdv",
               "skipbarber_gears.ini", "skipbarber_national.tbc", "skipbarber_snd.json"}
SOUNDS = "ts_kart_snd.json"
# samples the sample's sound file plays that its SkipBarber_Sounds.mas doesn't hold (traction control, gear shifts,
# the outside starter): rF2 warned of each on loading the kart
MISSING_SAMPLES = {r"sounds\Skip_TC_in.wav", r"sounds\Skip_TC_ext.wav", r"sounds\Caterham_in_shift.wav",
                   r"sounds\Caterham_ext_startup.wav"}
# louder engine and tyres: with the sample's sounds the kart's were heard but far too quiet (the user). The sample's
# curves are a car's (engine to 7000 rpm, tyres and road to 120+ km/h); the kart runs below 4100 rpm and 85 km/h
SOUND_GAIN = {"engine": 2.0, "road": 2.0, "skid": 2.0, "scrub": 2.0}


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
    # the tie rods (both halves) with their knuckle: rF2 animates only the tyres, the knuckles and the steering wheel,
    # so a rod between two moving parts can't follow both. On the knuckle it moves with the wheel (the user's choice)
    # and its inner end swings off the plate as it steers
    if b.node.startswith("TIEROD_"):
        return CORNERS[b.node[7:9]] + "_spindle"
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
    # the reference plane (rF2's y 0) REF_HEIGHT over the ground: the frame the physics (rf2_physics) is written in
    pos = np.asarray(origin) @ TO_RF2.T - np.array([0.0, rf2_physics.REF_HEIGHT, 0.0])
    gmt.write(path, name, tuple(float(v) for v in pos), meshes,
              [("TS_" + m.upper(), tex(m)) for m in mats])
    return sum(len(p.tris) for p in parts)


def split(parts, limit=gmt.MAX_VERTS):
    """Pieces into groups under `limit` vertices and triangles each (one GMT per group: the face table's vertex and
    plane indices are 16-bit). A piece over the limit on its own (the v2's livery shell, merged per node and
    material) is first cut into runs of its triangles, each with only the points it uses."""
    pieces = []
    for p in parts:
        if len(p.pos) <= limit and len(p.tris) <= limit:
            pieces.append(p)
            continue
        start = 0
        while start < len(p.tris):
            end = min(len(p.tris), start + limit)
            while len(np.unique(p.tris[start:end])) > limit:      # shorten the run until its points fit
                end = start + (end - start) * 3 // 4
            used, tris = np.unique(p.tris[start:end], return_inverse=True)
            pieces.append(bb.Baked(p.name, p.node, p.material, p.pos[used], p.nrm[used], p.uv[used],
                                   tris.reshape(-1, 3)))
            start = end
    groups, cur, n, t = [], [], 0, 0
    for p in sorted(pieces, key=lambda p: -len(p.pos)):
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
// the sample's sound samples (ts_kart_snd.json plays them), copied into this folder
MASFile=TechspeedKart\\SkipBarber_Sounds.mas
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
// SkipBarber sample's (copied from ModDev\\Vehicles\\SkipBarber), so the kart can be looked at in Mod Mode.
DefaultLivery="%(livery)s"
HDVehicle=TechspeedKart\\%(hdv)s
Graphics=TechspeedKart\\techspeed_%(variant)s.gen
Spinner=TechspeedKart\\techspeed_%(variant)s.gen
GenString=
Sounds=%(sounds)s
Cameras=%(sample)s.cam
HeadPhysics=HeadPhysics.ini
Cockpit=%(cockpit)s
Upgrades=ts_upgrades.ini
Number=%(number)d
Team="Techspeed"
PitGroup="Group1"
Driver="Techspeed %(tag)s %(number)d"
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
    wheel_centres = {key: bb.node_world(nodes, "WHEEL_" + key)[:3, 3] for key in CORNERS}
    # the knuckles about their wheel's centre, as the tyres: rF2 draws an xxSPINDLE there, turning it with the steering
    # (as the sample's sit by their wheels). About the kingpin it was drawn 13.5 cm further out, inside the tyre
    for key, c in CORNERS.items():
        origins[c + "_tire"] = wheel_centres[key]
        origins[c + "_spindle"] = wheel_centres[key]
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
    with open(os.path.join(OUT, "techspeed_%s.gen" % variant), "w", encoding="utf-8", newline="\r\n") as f:
        f.write(GEN % dict(name=vname, body="\n".join(body_lines), coll=name + ".gmt", swheel=files["swheel"],
                           tires=tires))
    cockpit = cockpit_info(variant, nodes)
    cars = [c for c in CARS.items() if c[1]["source"] == variant]
    hdvs = rf2_physics.write_all(OUT, os.path.join(RF2_MODDEV, SAMPLE), variant, cars,
                                 {k: bb.node_world(nodes, "WHEEL_" + k)[:3, 3] for k in CORNERS},
                                 {k: bb.node_world(nodes, "SUSP_" + k)[:3, 3] for k in ("LF", "RF")})
    livery = "%s_livery.dds" % prefix
    save_dds(Image.open(os.path.join(ROOT, "source", variant, "textures", "body_livery.png")),
             os.path.join(OUT, "teams", livery))
    icons(variant, livery)
    for n, (car_id, car) in enumerate(cars):
        veh = "%s.veh" % car_id.replace("techspeed_", "ts_", 1)
        assert len(veh) <= VEH_NAME_MAX, veh
        with open(os.path.join(OUT, "teams", veh), "w", encoding="utf-8", newline="\r\n") as f:
            f.write(VEH % dict(name=car["name"], livery=livery, sample=SAMPLE, variant=variant, number=n + 1,
                               sounds=SOUNDS, engine=car["engine"], cockpit=cockpit, hdv=hdvs[car_id],
                               tag="v1" if variant.endswith("v1") else "v2"))
    print("rF2: wrote", OUT, "(%s)" % variant)
    for line in report:
        print("  ", line)


def save_dds(im, path):
    """A DXT5 .dds with its full mip chain, as Studio 397's own (the selector showed nothing for Pillow's plain,
    uncompressed RGBA files). Pillow encodes each level; the levels' data go after one header."""
    import io
    import struct
    im = im.convert("RGBA")
    levels, w, h = [], im.size[0], im.size[1]
    while True:
        b = io.BytesIO()
        im.resize((w, h), Image.LANCZOS).save(b, "DDS", pixel_format="DXT5")
        levels.append(b.getvalue())
        if w == 1 and h == 1:
            break
        w, h = max(1, w // 2), max(1, h // 2)
    head = bytearray(levels[0][:128])
    flags = struct.unpack_from("<I", head, 8)[0] | 0x20000              # DDSD_MIPMAPCOUNT
    struct.pack_into("<I", head, 8, flags)
    struct.pack_into("<I", head, 28, len(levels))
    struct.pack_into("<I", head, 108, 0x401008)                       # DDSCAPS_COMPLEX | MIPMAP | TEXTURE
    with open(path, "wb") as f:
        f.write(bytes(head) + b"".join(lv[128:] for lv in levels))


def icons(variant, livery):
    """The vehicle selector's pictures, named after the livery as the sample's (skipbarber_05.dds ->
    skipbarber_05icon.dds, skipbarber_05SMicon.dds): 512 x 512, the first livery's preview (render_previews.py,
    build/skins) centred on a clear background."""
    from textures import skins_dir, skins_for
    skins = sorted(skins_for(variant))
    src = os.path.join(skins_dir(variant), skins[0], "preview.jpg") if skins else ""
    if not os.path.exists(src):
        print("rF2: no livery preview for %s (python tools/build_all.py renders them): no selector icons" % variant)
        return
    im = Image.open(src).convert("RGBA")
    im.thumbnail((512, 512), Image.LANCZOS)
    icon = Image.new("RGBA", (512, 512), (0, 0, 0, 0))
    icon.paste(im, ((512 - im.size[0]) // 2, (512 - im.size[1]) // 2))
    # named after the livery and after each .veh (the sample's share one name, so which rF2 goes by is unknown)
    stems = [os.path.splitext(livery)[0]] + [cid.replace("techspeed_", "ts_", 1) for cid, c in CARS.items()
                                              if c["source"] == variant]
    for stem in stems:
        for suffix in ("icon", "SMicon"):
            save_dds(icon, os.path.join(OUT, "teams", "%s%s.dds" % (stem, suffix)))


def cockpit_info(variant, nodes):
    """The sample's cockpit info with the kart's own steering wheel axis: rF2 turns the WHEEL instance about
    SteeringWheelAxis (rF2 frame, pointing back at the driver; the sample's (0, 0.269, 0.963) is a car's nearly upright
    wheel, and the kart's, leaning ~52 degrees, swung about it). The axis is the source's STEER_HR node's local Y, the
    one it spins about (AC's local Z after export_ac's axis swap). Returns the file's name."""
    name = "ts_%s_cockpitinfo.ini" % variant
    src = os.path.join(RF2_MODDEV, SAMPLE, "%s_cockpitinfo.ini" % SAMPLE.lower())
    m = bb.node_world(nodes, "STEER_HR")
    axis = TO_RF2 @ (m[:3, 1] / np.linalg.norm(m[:3, 1]))
    if axis[2] < 0:                                  # towards the driver (+Z is backwards), as the sample's
        axis = -axis
    line = "SteeringWheelAxis=(%.4f, %.4f, %.4f) // the kart's column (tools/export_rf2.py)" % tuple(axis)
    text = open(src, encoding="latin-1").read() if os.path.exists(src) else ""
    lines = [line if ln.strip().lower().startswith("steeringwheelaxis") else ln for ln in text.splitlines()]
    if line not in lines:
        lines.append(line)
    with open(os.path.join(OUT, name), "w", newline="\r\n", encoding="latin-1") as f:
        f.write("\n".join(lines) + "\n")
    print("rF2: %s steering wheel axis %s" % (variant, np.round(axis, 3)))
    return name


def copy_sample():
    """The sounds, cameras and head physics: the SkipBarber sample's top-level files, but its graphics and physics."""
    src = os.path.join(RF2_MODDEV, SAMPLE)
    if not os.path.isdir(src):
        print("rF2: no %s sample at %s; the .veh files will not load without it" % (SAMPLE, src))
        return
    for f in sorted(os.listdir(src)):
        if os.path.isfile(os.path.join(src, f)) and f.lower() not in SAMPLE_SKIP:
            shutil.copy2(os.path.join(src, f), os.path.join(OUT, f))
    kart_sounds(os.path.join(src, "skipbarber_snd.json"), os.path.join(OUT, SOUNDS))
    print("rF2: copied the %s sample's sounds, cameras and head physics" % SAMPLE)


def kart_sounds(src, dst):
    """The sample's sound file without the events playing MISSING_SAMPLES (a random choice left empty goes too), the
    engine and tyres SOUND_GAIN louder."""
    import json

    def plays_missing(ev):
        return any(isinstance(v, dict) and v.get("sample") in MISSING_SAMPLES for v in ev.values())

    def clean(o):
        if isinstance(o, dict):
            return {k: clean(v) for k, v in o.items()}
        if isinstance(o, list):
            out = []
            for v in o:
                if isinstance(v, dict) and plays_missing(v):
                    continue
                v = clean(v)
                if isinstance(v, dict) and any(isinstance(e, dict) and e.get("events") == [] for e in v.values()):
                    continue
                out.append(v)
            return out
        return o

    def louder(ev, gain):            # a fixed volume, or a keyed table's volumes ([key, volume, shape] points)
        vol = ev.get("volume", 1.0)
        if isinstance(vol, dict):
            vol["value"] = [[p[0], p[1] * gain] + list(p[2:]) for p in vol["value"]]
        else:
            ev["volume"] = round(vol * gain, 3)

    d = clean(json.load(open(src, encoding="latin-1")))
    for top in d["events"]:
        for ev in (e for bank in top.values() for e in bank.get("events", [])):
            for body in ev.values():
                if body.get("name") in SOUND_GAIN:
                    louder(body, SOUND_GAIN[body["name"]])
    text = json.dumps(d, indent=2)
    assert not any(json.dumps(m) in text for m in MISSING_SAMPLES)
    open(dst, "w", encoding="utf-8", newline="\r\n").write(text + "\n")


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
    copy_sample()
    if "--install" in sys.argv:
        install()
