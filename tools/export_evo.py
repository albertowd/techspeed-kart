"""Assetto Corsa EVO converter, first stage: source .blend -> build/evo/<evo_id>/, the files the AC EVO SDK's car
editor (AssettoCorsaEVOEditor.exe) imports, laid out as Kunos' "AC EVO Car Modding Pipeline" (v1, 2026-06-03) asks.

    python tools/export_evo.py [rental|rental_v1 ...]

One EVO car per kart version: the three engines become its mechanical presets (9, 11 and 13 hp), as EVO keeps power
variants of a car. What the editor still does by hand (materials' shaders, physics assets, presets, the .kspkg) is in
the README.md written next to the files.

    Meshes/exterior_LOD0..4.fbx   CAR_BODY > HUB_xx > SUSP_xx, DISC_xx, WHEEL_xx, TYRE_xx (+ the steering linkage)
    Meshes/interior_LOD0..3.fbx   COCKPIT_HR > STEER_BASE (steering wheel), PEDAL_ACCEL, PEDAL_BRAKE
    Meshes/rim_front|rear_LOD0..1.fbx, rim_blur_front|rear.fbx, tyre_front|rear_LOD0..1.fbx  at the origin
    Textures/EXT_*_C|R|M.png      albedo (sRGB), roughness and metalness (linear)
    Physics/                      torque and coast curves as the editor's "Import JSON curve" takes them, per engine

Axes: the FBX files are Y-up with +Z forward and +X to the kart's left, as AC1 (the kn5's (-x, z, y)); the origin is on
the ground halfway between the axles, as in the source.
"""
import json
import os
import shutil
import sys

import numpy as np
from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import blender_bridge as bb  # noqa: E402
import bpy  # noqa: E402
from cars import CARS, BUILD_VARIANTS, governed_torque  # noqa: E402
from export_ac import AC_LODS, hardpoints, merge_baked  # noqa: E402
from materials import MATERIALS  # noqa: E402

ROOT = os.path.dirname(HERE)
OUT = os.path.join(ROOT, "build", "evo")
EVO_IDS = {"rental": "techspeed_rental_v2", "rental_v1": "techspeed_rental_v1"}
NAMES = {"rental": "Techspeed Rental v2", "rental_v1": "Techspeed Rental v1"}

# exterior stages: (stage, LOD-in distance in m from Kunos' table, the reduction blender_bridge.collect bakes it with).
# Stages 1-3 are the AC LODs B-D; stage 4 is CAR_BODY alone with two materials (the livery and one dark grey).
EXTERIOR_LODS = [(0, 0, None), (1, 10, AC_LODS[1][3]), (2, 20, AC_LODS[2][3]), (3, 50, AC_LODS[3][3]),
                 (4, 100, dict(subsurf=0, bevel=False, ratio=0.03, min_tris=120, drop=0.25, loose=0.08))]
INTERIOR_LODS = [(0, 0, None), (1, 5, AC_LODS[1][3]), (2, 10, AC_LODS[2][3]), (3, 20, AC_LODS[3][3])]
WHEEL_LODS = [(0, 0, None), (1, 20, AC_LODS[2][3])]     # rims and tyres: two stages, the second from 20 m
LOD4_GREY = (0.03, 0.03, 0.032)

# the materials Kunos names; the rest keep the source's name behind EXT_ (INT_ in the interior)
EVO_MATERIAL = {"body_livery": "EXT_SKIN", "rim_alu": "EXT_RIM", "brake_disc": "EXT_DISC"}
INTERIOR_NODES = ("STEER_HR", "PEDAL_GAS", "PEDAL_BRAKE")
EVO_NODE = {"STEER_HR": "STEER_BASE", "PEDAL_GAS": "PEDAL_ACCEL", "PEDAL_BRAKE": "PEDAL_BRAKE"}
KEYS = ("LF", "RF", "LR", "RR")


def evo_material_name(src, interior=False):
    if src in EVO_MATERIAL:
        return EVO_MATERIAL[src]
    return ("INT_" if interior else "EXT_") + src.upper()


def srgb8(linear, lo=20, hi=210):
    """Linear 0-1 -> sRGB 0-255 inside Kunos' albedo range (no black under 20, non-metals no brighter than 210)."""
    c = np.clip(np.asarray(linear, float), 0, 1)
    s = np.where(c <= 0.0031308, 12.92 * c, 1.055 * c ** (1 / 2.4) - 0.055)
    return tuple(int(round(v)) for v in np.clip(s * 255, lo, hi))


class Textures:
    """Writes Textures/<material>_C|R|M.png once per material and makes the matching Blender material, whose albedo
    image the FBX exporter references (relative path) from the Meshes folder."""

    def __init__(self, out, tex_dir):
        self.out, self.tex_dir, self.mats = out, tex_dir, {}
        os.makedirs(out, exist_ok=True)

    def material(self, src, interior=False, colour=None):
        name = evo_material_name(src, interior) if colour is None else src
        if name in self.mats:
            return self.mats[name]
        spec = MATERIALS.get(src, {})
        albedo = os.path.join(self.out, name + "_C.png")
        if colour is None and spec.get("texture"):
            Image.open(os.path.join(self.tex_dir, spec["texture"])).convert("RGB").save(albedo)
        else:
            metal = spec.get("metal", 0.0) > 0.5
            rgb = srgb8(colour if colour is not None else spec.get("color", (0.5, 0.5, 0.5)), hi=230 if metal else 210)
            Image.new("RGB", (4, 4), rgb).save(albedo)
        for suffix, value in (("R", spec.get("rough", 0.6)), ("M", spec.get("metal", 0.0))):
            Image.new("L", (4, 4), int(round(255 * value))).save(os.path.join(self.out, "%s_%s.png" % (name, suffix)))
        mat = bpy.data.materials.new(name)
        mat.use_nodes = True
        nt = mat.node_tree
        bsdf = nt.nodes["Principled BSDF"]
        img = nt.nodes.new("ShaderNodeTexImage")
        img.image = bpy.data.images.load(albedo)
        nt.links.new(img.outputs["Color"], bsdf.inputs["Base Color"])
        bsdf.inputs["Roughness"].default_value = spec.get("rough", 0.6)
        bsdf.inputs["Metallic"].default_value = spec.get("metal", 0.0)
        self.mats[name] = mat
        return mat


def frame_x_at(pos, target):
    """A world matrix at pos whose +X points at target, Z as near up as it can: the look-at bones' rule."""
    x = np.asarray(target, float) - pos
    x /= np.linalg.norm(x)
    z = np.array([0.0, 0.0, 1.0]) - x[2] * x
    z /= np.linalg.norm(z)
    m = np.eye(4)
    m[:3, 0], m[:3, 1], m[:3, 2], m[:3, 3] = x, np.cross(z, x), z, pos
    return m


def evo_skeleton(nodes):
    """EVO's exterior bones as {name: (parent, world 4x4)} and, for each source node, the EVO bone its meshes hang on
    with the matrix that re-expresses them there (source node world -> bone world)."""
    W = {n: bb.node_world(nodes, n) for n in nodes}
    bones = {"CAR_BODY": (None, np.eye(4))}
    hang = {"BODY": "CAR_BODY"}
    for key in KEYS:
        centre = np.eye(4)
        centre[:3, 3] = W["WHEEL_" + key][:3, 3]
        if key[1] == "F":                       # the front hub is the source's knuckle node, on the kingpin
            bones["HUB_" + key] = ("CAR_BODY", W["SUSP_" + key])
            hang["SUSP_" + key] = "HUB_" + key
        else:
            bones["HUB_" + key] = ("CAR_BODY", centre)
        for b in ("SUSP_", "DISC_", "WHEEL_", "TYRE_"):
            bones[b + key] = ("HUB_" + key, centre)
        hang["WHEEL_" + key] = "WHEEL_" + key
    # the steering linkage, as in the AC build: inner rods and plate on the body, the outer rods on the hubs with
    # their X at a DIR_ dummy on the inner rod's end
    for n in ("STEER_PLATE", "TIEROD_LF", "TIEROD_RF"):
        if n in W:
            bones[n] = ("CAR_BODY", W[n])
            hang[n] = n
    for key in ("LF", "RF"):
        out, inner = "TIEROD_%s_OUT" % key, "TIEROD_" + key
        if out in W and inner in W:
            bones[out] = ("HUB_" + key, frame_x_at(W[out][:3, 3], W[inner][:3, 3]))
            dir_ = np.eye(4)
            dir_[:3, 3] = W[inner][:3, 3]
            bones["DIR_" + out] = ("CAR_BODY", dir_)
            hang[out] = out
    remap = {n: np.linalg.inv(bones[b][1]) @ W[n] for n, b in hang.items()}
    return bones, hang, remap


def moved(b, m):
    """A Baked re-expressed by the 4x4 m."""
    return bb.Baked(b.name, b.node, b.material, b.pos @ m[:3, :3].T + m[:3, 3], b.nrm @ m[:3, :3].T, b.uv, b.tris)


def make_empties(bones):
    objs = {}
    for name, (parent, world) in bones.items():           # parents come first (dict order)
        e = bpy.data.objects.new(name, None)
        e.empty_display_size = 0.05
        bpy.context.scene.collection.objects.link(e)
        e.matrix_world = bb.Matrix(world.tolist())
        if parent:
            e.parent = objs[parent]
            e.matrix_parent_inverse = objs[parent].matrix_world.inverted()
        objs[name] = e
    return objs


def add_mesh(name, b, mat, parent):
    ob = bb.baked_object(name, b, mat)
    bpy.context.scene.collection.objects.link(ob)
    ob.parent = parent
    ob.matrix_parent_inverse.identity()
    ob.matrix_basis.identity()
    return ob


def export_fbx(path, objs):
    for o in bpy.context.scene.objects:
        o.select_set(False)
    for o in objs:
        o.select_set(True)
    bpy.ops.export_scene.fbx(filepath=path, use_selection=True, object_types={"EMPTY", "MESH"},
                             axis_forward="Z", axis_up="Y", apply_scale_options="FBX_SCALE_UNITS",
                             use_mesh_modifiers=False, mesh_smooth_type="OFF", use_custom_props=False,
                             add_leaf_bones=False, bake_anim=False, path_mode="RELATIVE", embed_textures=False)


def clear(objs):
    for o in objs:
        data = o.data
        bpy.data.objects.remove(o)
        if data is not None and data.users == 0:
            bpy.data.meshes.remove(data)


def wheel_part(baked, key, is_rim):
    """The rim (or the tyre) of wheel `key`, at its centre (WHEEL node frame), as one mesh."""
    parts = [b for b in baked if b.node == "WHEEL_" + key and (b.material.startswith("rim") if is_rim else b.material == "tyre")]
    return merge_baked(parts)[0] if parts else None


def export(variant):
    src = os.path.join(ROOT, "source", variant, variant + ".blend")
    bb.open_source(src)
    out = os.path.join(OUT, EVO_IDS[variant])
    if os.path.isdir(out):
        shutil.rmtree(out)
    meshes = os.path.join(out, "Meshes")
    os.makedirs(meshes)
    tex = Textures(os.path.join(out, "Textures"), os.path.join(ROOT, "source", variant, "textures"))
    nodes, full = bb.collect()
    reductions = [r for _, _, r in EXTERIOR_LODS + INTERIOR_LODS + WHEEL_LODS if r]
    bakes = {None: full}
    for r in reductions:
        key = json.dumps(r, sort_keys=True)
        if key not in bakes:
            bakes[key] = bb.collect(r)[1]

    def baked_for(r):
        return bakes[json.dumps(r, sort_keys=True) if r else None]

    # the source's empties carry the same names as EVO's bones (WHEEL_LF, SUSP_LF, ...): out of the way, or the new
    # bones would be called WHEEL_LF.001
    for o in list(bpy.data.objects):
        o.name = "src_" + o.name
    bones, hang, remap = evo_skeleton(nodes)
    report = []

    def is_wheel(b):
        return b.node.startswith("WHEEL_") and (b.material == "tyre" or b.material.startswith("rim"))

    # exterior: everything but the steering wheel, pedals, rims and tyres (their own files, culled at stage 4)
    for stage, lod_in, reduction in EXTERIOR_LODS:
        baked = baked_for(reduction)
        parts = [b for b in baked if stage == 4 or (b.node not in INTERIOR_NODES and not is_wheel(b))]
        empties = make_empties(bones if stage < 4 else {"CAR_BODY": bones["CAR_BODY"]})
        objs = list(empties.values())
        if stage == 4:                                 # everything on CAR_BODY, the livery and one grey
            world = [moved(b, bb.node_world(nodes, b.node)) for b in parts]
            for i, b in enumerate(merge_baked([bb.Baked(b.name, "BODY", "body_livery" if b.material == "body_livery"
                                                        else "lod4", b.pos, b.nrm, b.uv, b.tris) for b in world])):
                mat = tex.material("body_livery") if b.material == "body_livery" else tex.material("EXT_LOD4", colour=LOD4_GREY)
                objs.append(add_mesh("GEO_body_LOD4_%d" % i, b, mat, empties["CAR_BODY"]))
        else:
            for b in merge_baked(parts) if stage else parts:
                bone = hang.get(b.node, "CAR_BODY")
                if b.node.startswith("WHEEL_") and b.material == "brake_disc":
                    bone = "DISC_" + b.node[-2:]
                mb = moved(b, remap.get(b.node, np.linalg.inv(bones["CAR_BODY"][1]) @ bb.node_world(nodes, b.node)))
                objs.append(add_mesh("GEO_%s_LOD%d" % (b.name, stage), mb, tex.material(b.material), empties[bone]))
        export_fbx(os.path.join(meshes, "exterior_LOD%d.fbx" % stage), objs)
        tris = sum(len(o.data.polygons) for o in objs if o.type == "MESH")
        report.append("exterior LOD%d (in %d m): %d triangles" % (stage, lod_in, tris))
        clear(objs)

    # interior: the steering wheel on STEER_BASE, the pedals
    for stage, lod_in, reduction in INTERIOR_LODS:
        baked = baked_for(reduction)
        ib = {"COCKPIT_HR": (None, np.eye(4))}
        for n in INTERIOR_NODES:
            ib[EVO_NODE[n]] = ("COCKPIT_HR", bb.node_world(nodes, n))
        empties = make_empties(ib)
        objs = list(empties.values())
        for b in merge_baked([b for b in baked if b.node in INTERIOR_NODES]):
            objs.append(add_mesh("GEO_%s_LOD%d" % (b.name, stage), b, tex.material(b.material, interior=True),
                                 empties[EVO_NODE[b.node]]))
        export_fbx(os.path.join(meshes, "interior_LOD%d.fbx" % stage), objs)
        tris = sum(len(o.data.polygons) for o in objs if o.type == "MESH")
        report.append("interior LOD%d (in %d m): %d triangles" % (stage, lod_in, tris))
        clear(objs)

    # rims (and their blurred copies) and tyres, front and rear (different sizes), at the origin; the left wheels'
    for stage, _lod_in, reduction in WHEEL_LODS:
        baked = baked_for(reduction)
        for axle, key in (("front", "LF"), ("rear", "LR")):
            for kind, is_rim in (("rim", True), ("tyre", False)):
                b = wheel_part(baked, key, is_rim)
                if b is None:
                    continue
                mat = tex.material("rim_alu" if is_rim else "tyre")
                ob = add_mesh("GEO_%s_%s_LOD%d" % (kind, axle, stage), b, mat, None)
                export_fbx(os.path.join(meshes, "%s_%s_LOD%d.fbx" % (kind, axle, stage)), [ob])
                clear([ob])
                if is_rim and stage == 1:          # the blurred rim: the low rim with EXT_RIM_BLUR
                    blur = tex.material("EXT_RIM_BLUR", colour=MATERIALS["rim_alu"]["color"])
                    ob = add_mesh("GEO_rim_blur_%s" % axle, b, blur, None)
                    export_fbx(os.path.join(meshes, "rim_blur_%s.fbx" % axle), [ob])
                    clear([ob])

    physics(variant, nodes, full, os.path.join(out, "Physics"))
    readme(variant, out, report)
    print("EVO: wrote", out)
    for line in report:
        print("  ", line)


def physics(variant, nodes, baked, out):
    """The numbers the editor's physics assets need, per engine (mechanical preset), and the torque and coast curves in
    the editor's "Import JSON curve" form ({"values": [{"x", "y"}]})."""
    os.makedirs(out)
    hp = hardpoints(nodes, baked)
    W = hp["wheels"]
    sheet = {}
    for car_id, car in CARS.items():
        if car["source"] != variant:
            continue
        eff = car["chain_eff"]                      # chain losses, as AC's power.lut: EVO's curves are at the wheels
        curve = lambda pts: {"values": [{"x": float(x), "y": round(float(y), 2)} for x, y in pts]}   # noqa: E731
        json.dump(curve([(r, t * eff) for r, t in governed_torque(car)]),          # with the governor, as AC
                  open(os.path.join(out, car_id + "_power.json"), "w", encoding="utf-8"), indent=1)
        coast = 3.0                                  # Nm at the limiter, as the AC build's COAST_REF
        json.dump(curve([(0, 0), (car["idle"], -0.5), (car["limiter"], -coast)]),
                  open(os.path.join(out, car_id + "_coast.json"), "w", encoding="utf-8"), indent=1)
        cg_h = car["cg_height"] + hp["lift"]
        sheet[car_id] = {
            "name": car["name"], "engine_model": car["engine"], "total_mass_kg": car["mass"],
            "cg_height_m": round(cg_h, 3), "cg_from_front_axle_m": round((1 - car["front_weight"]) * hp["wheelbase"], 3),
            "base_y_wheel_centre_to_cg_m": {"front": round(cg_h - W["LF"]["radius"], 3), "rear": round(cg_h - W["LR"]["radius"], 3)},
            "wheelbase_m": round(hp["wheelbase"], 3), "track_m": {"front": round(hp["track_f"], 3), "rear": round(hp["track_r"], 3)},
            "body_box_m": [round(float(v), 3) for v in hp["bbox"][1] - hp["bbox"][0]],
            "tyres_m": {k: {"radius": round(W[k]["radius"], 3), "width": round(W[k]["width"], 3),
                            "rim_radius": round(W[k]["rim_radius"], 3)} for k in ("LF", "LR")},
            "engine": {"idle_rpm": car["idle"], "limiter_rpm": car["limiter"], "inertia": car["engine_inertia"],
                       "power_curve": car_id + "_power.json", "coast_curve": car_id + "_coast.json"},
            "drivetrain": {"traction": "RWD", "gears": 1, "gear_ratio": 1.0, "final_ratio": round(car["chain"][1] / car["chain"][0], 4),
                           "chain": "%d/%d" % car["chain"], "differential": "locked (solid axle): power 1.0, coast 1.0"},
            "clutch": {"autoclutch_min_rpm": car["clutch_engage"][0], "autoclutch_max_rpm": car["clutch_engage"][1],
                       "note": "centrifugal: engages with engine speed alone"},
            "brakes": {"total_torque_nm": car["brake_torque"], "front_bias": car["brake_front_share"]},
            "steering": {"lock_deg": car["steer_lock"], "ratio": car["steer_ratio"], "ff_mult": car["ffb"]},
            "aero": {"drag_area_m2": round(car["drag_area"], 3), "frontal_area_m2": car["frontal_area"],
                     "cd": round(car["drag_area"] / car["frontal_area"], 3), "lift": 0},
            "tyre_rolling_resistance": car["rolling_crr"],
            "governor_rpm": {"throttle_closing_from": car["governor"][0], "shut": car["governor"][1]} if car.get("governor") else None,
            "fuel_l": {"start": car["fuel_l"], "max": car["fuel_max"]},
        }
    json.dump(sheet, open(os.path.join(out, "physics.json"), "w", encoding="utf-8"), indent=2)


def readme(variant, out, report):
    text = """# {name} for Assetto Corsa EVO

Made by tools/export_evo.py from source/{variant}/{variant}.blend. The AC EVO SDK's car editor finishes it; the steps
follow Kunos' AC EVO Car Modding Pipeline (v1).

## In the editor

1. Make the car folder under the editor's content folder (SavedGames/ACE-Modder/mods/...) with Meshes, Materials,
   Textures, Animations and display, and copy these Meshes and Textures in.
2. Import the textures: *_C as Srgb BC7, *_R and *_M as Linear Greyscale.
3. Import the meshes. Exterior: exterior_LOD0..4 as LOD stages 0-4 (LOD-in 10, 20, 50, 100 m). Interior:
   interior_LOD0..3 (LOD-in 5, 10, 20 m; the exterior's stage 4 culls it). Rims and tyres: *_LOD0 and *_LOD1 (LOD-in
   20 m), the front ones on WHEEL_LF/RF and TYRE_LF/RF, the rear ones on WHEEL_LR/RR and TYRE_LR/RR. The blurred rims:
   rim_blur_front/rear. Turn on Cast Shadows on every LOD.
4. Materials: EXT_SKIN (the livery: nose, front panel, side pods), EXT_RIM, EXT_RIM_BLUR and EXT_DISC are Kunos'
   names; the others are EXT_<source material> (INT_ in the interior). Exterior parts: UberVehicle; rims: VehicleRim;
   disc: VehicleDisc; interior: UberVehicleInterior. Each has its _C, _R and _M textures.
5. Physics: New Asset -> Car Physics, with the figures in Physics/physics.json (one mechanical preset per engine) and
   the curves from Physics/*_power.json and *_coast.json (open the .curve, Import JSON curve). The kart has one gear,
   no neutral or reverse and a centrifugal clutch: EVO documents none of these, so first try one gear of 1.0 with
   the chain as final ratio and the autoclutch at the clutch's rpm.
6. Package: the editor's encrypt makes the .kspkg. Keep the car folder's name ({evo_id}, no version in it), so the
   package has the same name in every version and an update replaces the old one in Saved Games/ACE/mods/.

## Files

{files}

## Not done yet

- Never imported into the editor: the scale (metres), axes and bone frames need a first look there.
- The steering wheel turns about STEER_BASE's local axis as in the source (AC1 turned STEER_HR about its Z).
- The liveries (EVO's customisation: CarDesign, VisualPreset), the driver, the cameras and the sounds.
""".format(name=NAMES[variant], variant=variant, evo_id=EVO_IDS[variant], files="\n".join("- " + r for r in report))
    open(os.path.join(out, "README.md"), "w", encoding="utf-8").write(text)


if __name__ == "__main__":
    for v in sys.argv[1:] or list(BUILD_VARIANTS):
        export(v)
