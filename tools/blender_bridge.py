"""Blender (bpy) bridge.

The editable *source model* of each variant is a .blend (plus an .fbx copy)
holding one object per part, parented to empties that carry the game node
names (BODY, STEER_HR, WHEEL_LF, SUSP_LF, ...). Materials are named after
the keys in materials.py. Both game converters read the source through
collect(), so edits made in Blender reach AC and BeamNG alike.
"""
import ctypes
import json
import math
import os
import sys
from dataclasses import dataclass

import bpy
import numpy as np
from mathutils import Matrix, Vector

from materials import MATERIALS


def _full_speed():
    """Ask Windows 11 not to run this program in efficiency mode, which it does to one started behind other windows: Blender
    got 3.5 of 20 threads, and a preview took 24 s instead of 4. The program's priority stays as it is."""
    if sys.platform != "win32":
        return
    kernel = ctypes.WinDLL("kernel32")
    kernel.GetCurrentProcess.restype = ctypes.c_void_p
    kernel.SetProcessInformation.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_void_p, ctypes.c_ulong]
    state = (ctypes.c_ulong * 3)(1, 1, 0)          # PROCESS_POWER_THROTTLING_STATE: version 1, execution speed, off
    kernel.SetProcessInformation(kernel.GetCurrentProcess(), 4, state, ctypes.sizeof(state))    # 4: ProcessPowerThrottling


_full_speed()

INNER_BLACK = ("body_livery",)                   # painted shells: their solidified inner side is plain black


@dataclass
class Baked:
    name: str
    node: str
    material: str
    pos: np.ndarray      # (n, 3) node-local
    nrm: np.ndarray      # (n, 3)
    uv: np.ndarray       # (n, 2)  OpenGL convention
    tris: np.ndarray     # (m, 3) int
    optional: bool = False   # exported hidden, for the game to show (kart_model.Part.optional)


def reset():
    bpy.ops.wm.read_factory_settings(use_empty=True)


# ----------------------------------------------------------------- materials
def _faces_inward(m):
    """True if an open shell's faces mostly look in, towards the kart's middle (area-weighted)."""
    v = np.asarray(m.verts, float)
    s = 0.0
    for f in m.faces:
        p = v[list(f)]
        c = p.mean(0)
        n = np.zeros(3)
        for i in range(len(f)):                       # Newell: area-weighted normal of the polygon
            a, b = p[i], p[(i + 1) % len(f)]
            n += np.cross(a, b)
        s += n @ (c - (0.0, 0.0, 0.15))
    return s < 0


def _material(name, tex_dir):
    if name in bpy.data.materials:
        return bpy.data.materials[name]
    spec = MATERIALS.get(name, dict(color=(0.5, 0.5, 0.5), metal=0.0, rough=0.5))
    mat = bpy.data.materials.new(name)
    mat.use_nodes = True
    nt = mat.node_tree
    bsdf = nt.nodes.get("Principled BSDF")
    bsdf.inputs["Base Color"].default_value = (*spec["color"], 1)
    bsdf.inputs["Metallic"].default_value = spec["metal"]
    bsdf.inputs["Roughness"].default_value = spec["rough"]
    if spec.get("alpha", 1.0) < 1.0:                      # see-through (clear plastic)
        bsdf.inputs["Alpha"].default_value = spec["alpha"]
        if hasattr(mat, "surface_render_method"):
            mat.surface_render_method = "BLENDED"
        else:
            mat.blend_method = "BLEND"
    tex = spec.get("texture")
    if tex and tex_dir and os.path.exists(os.path.join(tex_dir, tex)):
        img = bpy.data.images.load(os.path.abspath(os.path.join(tex_dir, tex)))
        tn = nt.nodes.new("ShaderNodeTexImage")
        tn.image = img
        nt.links.new(tn.outputs["Color"], bsdf.inputs["Base Color"])
    # surface maps (textures._surface_maps): roughness and tangent-space normals
    for key in ("rough_map", "normal_map"):
        fn = spec.get(key)
        if not (fn and tex_dir and os.path.exists(os.path.join(tex_dir, fn))):
            continue
        tn = nt.nodes.new("ShaderNodeTexImage")
        tn.image = bpy.data.images.load(os.path.abspath(os.path.join(tex_dir, fn)))
        tn.image.colorspace_settings.name = "Non-Color"
        if key == "rough_map":
            nt.links.new(tn.outputs["Color"], bsdf.inputs["Roughness"])
        else:
            nm = nt.nodes.new("ShaderNodeNormalMap")
            nt.links.new(tn.outputs["Color"], nm.inputs["Color"])
            nt.links.new(nm.outputs["Normal"], bsdf.inputs["Normal"])
    return mat


# ----------------------------------------------------------------- source creation
def create_source(sc, tex_dir):
    """Create the editable source objects for a kart_model.Scene in the current file."""
    coll = bpy.context.scene.collection
    empties = {}
    for n in sc.nodes:
        e = bpy.data.objects.new(n.name, None)
        e.empty_display_type = "ARROWS" if n.name != "BODY" else "PLAIN_AXES"
        e.empty_display_size = 0.08
        coll.objects.link(e)
        if n.parent:
            e.parent = empties[n.parent]
        e.matrix_local = Matrix(n.matrix.tolist())
        empties[n.name] = e
    for part in sc.parts:
        m = part.mesh
        if part.material in INNER_BLACK and any(md[0] == "solidify" for md in m.modifiers) and _faces_inward(m):
            # the solidify grows the shell behind the faces: the faces must look out (the nose's looked in, so its
            # black inner shell came out on the outside)
            m = m.copy()
            m.faces = [tuple(reversed(f)) for f in m.faces]
            if m.uvs is not None:
                m.uvs = [tuple(reversed(u)) for u in m.uvs]
        me = bpy.data.meshes.new(part.name)
        me.from_pydata(m.verts.tolist(), [], [list(f) for f in m.faces])
        uvl = me.uv_layers.new(name="UVMap")
        if m.uvs is not None:
            uvl.data.foreach_set("uv", [c for face in m.uvs for uv in face for c in uv])
        me.validate()
        if m.smooth:
            me.shade_smooth()
            me.set_sharp_from_angle(angle=math.radians(m.sharp_angle))
            if m.sharp_edges:
                keep = {(min(a, b), max(a, b)) for a, b in m.sharp_edges}
                sharp = [(min(e.vertices), max(e.vertices)) in keep for e in me.edges]
                att = me.attributes.get("sharp_edge") or me.attributes.new("sharp_edge", "BOOLEAN", "EDGE")
                cur = [False] * len(me.edges)
                att.data.foreach_get("value", cur)
                att.data.foreach_set("value", [c or s for c, s in zip(cur, sharp)])
        else:
            me.shade_flat()
        me.materials.append(_material(part.material, tex_dir))
        obj = bpy.data.objects.new(part.name, me)
        coll.objects.link(obj)
        obj.parent = empties[part.node]
        obj.matrix_parent_inverse = Matrix.Identity(4)
        obj["sharp_angle"] = float(m.sharp_angle)
        if getattr(part, "hidden", False):
            # an alternative part (e.g. the other air cleaner): in the file to switch on, never exported
            obj.hide_render = obj.hide_viewport = True
            obj["alternative"] = True
        if getattr(part, "optional", False):
            # exported hidden for the game to show (the setup's ballast): out of the renders, collect(optional=True)
            obj.hide_render = obj.hide_viewport = True
            obj["optional"] = True
        for mod in m.modifiers:
            kind = mod[0]
            if kind == "subsurf":
                md = obj.modifiers.new("subsurf", "SUBSURF")
                md.levels = md.render_levels = mod[1]
                md.uv_smooth = "PRESERVE_BOUNDARIES"
            elif kind == "solidify":
                md = obj.modifiers.new("solidify", "SOLIDIFY")
                md.thickness = mod[1]
                md.offset = -1.0
                if part.material in INNER_BLACK:
                    # the livery is on the outside only: the inner shell and the rim in plain black plastic
                    # (they shared the outside's UVs, so the inside showed the livery mirrored)
                    me.materials.append(_material("black_plastic", tex_dir))
                    md.material_offset = md.material_offset_rim = 1
            elif kind == "bevel":
                md = obj.modifiers.new("bevel", "BEVEL")
                md.width = mod[1]
                md.segments = mod[2]
                md.limit_method = "ANGLE"
    bpy.context.scene["kart_meta"] = json.dumps(dict(variant=sc.variant, panels=sc.panels))


def save_blend(path):
    bpy.ops.wm.save_as_mainfile(filepath=os.path.abspath(path), check_existing=False)


def export_fbx(path):
    try:
        bpy.ops.preferences.addon_enable(module="io_scene_fbx")
    except Exception:
        pass
    bpy.ops.export_scene.fbx(filepath=os.path.abspath(path), use_selection=False, apply_unit_scale=True,
                             axis_forward="Y", axis_up="Z", use_mesh_modifiers=True, mesh_smooth_type="FACE",
                             add_leaf_bones=False, bake_anim=False, path_mode="COPY", embed_textures=False)


def open_source(path):
    if path.lower().endswith(".blend"):
        bpy.ops.wm.open_mainfile(filepath=os.path.abspath(path))
    else:
        reset()
        try:
            bpy.ops.preferences.addon_enable(module="io_scene_fbx")
        except Exception:
            pass
        bpy.ops.import_scene.fbx(filepath=os.path.abspath(path), axis_forward="Y", axis_up="Z")
    meta = bpy.context.scene.get("kart_meta")
    return json.loads(meta) if meta else {}


# ----------------------------------------------------------------- collect / bake
def _mat_name(obj, idx):
    if idx < len(obj.material_slots) and obj.material_slots[idx].material:
        name = obj.material_slots[idx].material.name
        return name.split(".")[0]          # "steel.001" -> "steel"
    return "black_plastic"


def _evaluate(obj):
    dg = bpy.context.evaluated_depsgraph_get()
    dg.update()
    return bpy.data.meshes.new_from_object(obj.evaluated_get(dg))


def _tris_without(obj, modifiers):
    """The object's triangles with these modifiers (their places in its stack) off: what goes into its shell."""
    off = [m for i, m in enumerate(obj.modifiers) if i in modifiers and m.show_viewport]
    for m in off:
        m.show_viewport = False
    try:
        me = _evaluate(obj)
    finally:
        for m in off:
            m.show_viewport = True
    me.calc_loop_triangles()
    n = len(me.loop_triangles)
    bpy.data.meshes.remove(me)
    return n


def _evaluated_mesh(obj, lod):
    """The object's mesh with its modifiers applied. For a LOD (dict(ratio, min_tris, drop, subsurf, bevel), and
    optionally max_tris and floors), its Subdivision modifiers are held to lod["subsurf"] levels, its Bevels left
    out unless lod["bevel"], and it is decimated to lod["ratio"] of its triangles (never over lod["max_tris"] nor
    under lod["min_tris"], or the higher floor lod["floors"] gives parts by name) by a Decimate modifier added for
    the moment before its Solidify and Bevel, so a shell keeps two even sides. What goes into those is never cut under
    half of lod["min_tris"]: a bevel makes many triangles of a plain box's 12, and cut by the bevelled box's count the
    box itself collapsed (the air box and the timing sensor were gone from LOD B, the Christmas hat floating over
    nothing). The object is left as it was."""
    if not lod:
        return _evaluate(obj)
    saved = []
    for m in obj.modifiers:
        if m.type == "SUBSURF" and m.levels > lod["subsurf"]:
            saved.append((m, "levels", m.levels))
            m.levels = lod["subsurf"]
        elif m.type == "BEVEL" and not lod["bevel"] and m.show_viewport:
            saved.append((m, "show_viewport", True))
            m.show_viewport = False
    try:
        me = _evaluate(obj)
        me.calc_loop_triangles()
        nt = len(me.loop_triangles)
        ratio = lod["ratio"]
        if lod.get("max_tris"):                               # a cap for the densest meshes (the v2's side pods)
            ratio = min(ratio, lod["max_tris"] / max(nt, 1))
        # a higher floor for the parts named in lod["floors"] (name start: triangles): long thin shells (the v1's
        # band) break apart and round ones (the tyres) turn square below it
        floor = max([lod["min_tris"]] + [n for start, n in lod.get("floors", {}).items() if obj.name.startswith(start)])
        ratio = max(ratio, floor / max(nt, 1))
        shell = [i for i, m in enumerate(obj.modifiers) if m.type in ("SOLIDIFY", "BEVEL")]
        if shell:
            ratio = max(ratio, lod["min_tris"] / 2 / max(_tris_without(obj, shell), 1))
        if ratio >= 0.999 or len(obj.data.polygons) <= 4:     # Decimate needs more than 3 faces
            return me
        bpy.data.meshes.remove(me)
        mod = obj.modifiers.new("_lod", "DECIMATE")
        mod.decimate_type = "COLLAPSE"
        mod.ratio = ratio
        mod.use_collapse_triangulate = True
        if shell:
            obj.modifiers.move(len(obj.modifiers) - 1, shell[0])
        try:
            return _evaluate(obj)
        finally:
            obj.modifiers.remove(mod)
    finally:
        for m, attr, value in saved:
            setattr(m, attr, value)


def _large_parts(tri_verts, co, drop):
    """Mask of the triangles that belong to loose parts (connected pieces of the mesh) at least `drop` metres
    across: the bolts of a bolt set, the nuts on a rim, too small to see from a LOD's distance."""
    n = len(co)
    label = np.arange(n)
    while True:                                       # connected components: spread the lowest vertex index
        low = label[tri_verts].min(axis=1)
        new = label.copy()
        for k in range(3):
            np.minimum.at(new, tri_verts[:, k], low)
        new = new[new]                                # pointer jumping, so long tubes don't take one pass per vertex
        if np.array_equal(new, label):
            break
        label = new
    lo = np.full((n, 3), np.inf)
    hi = np.full((n, 3), -np.inf)
    np.minimum.at(lo, label, co)
    np.maximum.at(hi, label, co)
    size = (hi - lo).max(axis=1)
    return size[label[tri_verts[:, 0]]] >= drop


def collect(lod=None, optional=False, hat=False):
    """Read nodes and baked meshes from the open source file.

    Returns (nodes, baked): nodes = {name: (parent_name, local 4x4 np)},
    baked = list of Baked in node-local coordinates (one per object+material).
    lod = dict(ratio, min_tris, drop, loose, subsurf, bevel) bakes a lower-detail copy: objects whose largest size is
    under `drop` metres and loose pieces under `loose` are left out, but for those whose names start with one of
    `keep`; those that start with one of `skip` are left out too, and the rest decimated (_evaluated_mesh). The
    source file is left as it was.
    optional: the optional parts too (the setup's ballast, hidden from render), their Baked.optional set.
    hat: the Christmas hat too (kart_model._christmas_hat), as an ordinary part; without it neither its meshes nor its
    nodes are there.
    """
    nodes, baked = {}, []
    for obj in bpy.data.objects:
        if obj.type == "EMPTY":
            if obj.name.startswith("HAT") and not hat:
                continue
            par = obj.parent.name if obj.parent else None
            m = (obj.parent.matrix_world.inverted() @ obj.matrix_world) if obj.parent else obj.matrix_world
            nodes[obj.name] = (par, np.array(m))
    if "BODY" not in nodes:
        nodes["BODY"] = (None, np.eye(4))
    for obj in bpy.data.objects:
        is_opt, is_hat = bool(obj.get("optional")), obj.name.startswith("hat_")
        if is_hat and not hat:
            continue
        if obj.type != "MESH" or obj.name.startswith("preview_") or (obj.hide_render and not (is_hat or optional and is_opt)):
            continue                                                                    # (preview_: render()'s floor)
        if lod and obj.name.startswith(tuple(lod.get("skip", ()))):
            continue
        kept = bool(lod) and obj.name.startswith(tuple(lod.get("keep", ())))
        if lod and not kept and max(obj.dimensions) < lod["drop"]:
            continue
        node = obj.parent.name if (obj.parent and obj.parent.type == "EMPTY") else "BODY"
        node_world = bpy.data.objects[node].matrix_world if node in bpy.data.objects else Matrix.Identity(4)
        world = obj.matrix_world
        if is_opt and obj.parent:                   # hidden in the viewport, its matrix_world was never worked out
            world = obj.parent.matrix_world @ obj.matrix_parent_inverse @ obj.matrix_basis
        to_local = np.array(node_world.inverted() @ world)
        was_hidden = obj.hide_viewport              # an optional part: hidden in the viewport, evaluated without its
        obj.hide_viewport = False                   # modifiers; shown for the moment
        try:
            me = _evaluated_mesh(obj, lod)
        finally:
            obj.hide_viewport = was_hidden
        me.calc_loop_triangles()
        nt = len(me.loop_triangles)
        if nt == 0:
            bpy.data.meshes.remove(me)
            continue
        loops = np.zeros(nt * 3, dtype=np.int32)
        me.loop_triangles.foreach_get("loops", loops)
        tmat = np.zeros(nt, dtype=np.int32)
        me.loop_triangles.foreach_get("material_index", tmat)
        nl = len(me.loops)
        vidx = np.zeros(nl, dtype=np.int32)
        me.loops.foreach_get("vertex_index", vidx)
        co = np.zeros(len(me.vertices) * 3)
        me.vertices.foreach_get("co", co)
        co = co.reshape(-1, 3) @ to_local[:3, :3].T + to_local[:3, 3]
        cn = np.zeros(nl * 3)
        me.corner_normals.foreach_get("vector", cn)
        rot = to_local[:3, :3]
        cn = cn.reshape(-1, 3) @ np.linalg.inv(rot)            # normal matrix = inverse-transpose
        cn /= np.maximum(np.linalg.norm(cn, axis=1), 1e-9)[:, None]
        uv = np.zeros(nl * 2)
        if me.uv_layers.active:
            me.uv_layers.active.data.foreach_get("uv", uv)
        uv = uv.reshape(-1, 2)
        if lod and not kept:
            keep = _large_parts(vidx[loops.reshape(-1, 3)], co, lod["loose"])
            loops, tmat = loops.reshape(-1, 3)[keep].reshape(-1), tmat[keep]
            if not len(tmat):
                bpy.data.meshes.remove(me)
                continue
        flip = np.linalg.det(rot) < 0
        for mi in np.unique(tmat):
            sel = loops.reshape(-1, 3)[tmat == mi]
            if flip:
                sel = sel[:, ::-1]
            sel = sel.reshape(-1)
            corner = np.c_[co[vidx[sel]], cn[sel], uv[sel]]
            uniq, inv = np.unique(np.round(corner, 5), axis=0, return_inverse=True)
            first = np.zeros(len(uniq), dtype=np.int64)
            first[inv[::-1]] = np.arange(len(inv))[::-1]
            data = corner[first]
            name = obj.name if len(np.unique(tmat)) == 1 else "%s_%d" % (obj.name, mi)
            baked.append(Baked(name, node, _mat_name(obj, mi), data[:, :3], data[:, 3:6], data[:, 6:8],
                               inv.reshape(-1, 3).astype(np.int32), is_opt and not is_hat))
        bpy.data.meshes.remove(me)
    return nodes, baked


def baked_object(name, b, material=None):
    """A new mesh object (not linked to a scene) holding a Baked mesh in its own coordinates, with its normals and UVs,
    and `material` (a bpy material; by default the scene's material named b.material, if there is one)."""
    me = bpy.data.meshes.new(name)
    me.from_pydata(b.pos.tolist(), [], b.tris.tolist())
    me.validate()                                     # decimation leaves a few degenerate triangles
    me.update()
    loops = np.zeros(len(me.loops), dtype=np.int32)
    me.loops.foreach_get("vertex_index", loops)
    uv = me.uv_layers.new(name="UVMap")
    uv.data.foreach_set("uv", b.uv[loops].reshape(-1))
    me.normals_split_custom_set(b.nrm[loops].tolist())
    mat = material or bpy.data.materials.get(b.material)
    if mat:
        me.materials.append(mat)
    return bpy.data.objects.new(name, me)


def node_world(nodes, name):
    m = np.eye(4)
    while name is not None and name in nodes:
        parent, local = nodes[name]
        m = local @ m
        name = parent
    return m


# ----------------------------------------------------------------- previews
def _stage_light(name, kind, energy, location, target, **settings):
    light = bpy.data.lights.new(name, kind)
    light.energy = energy
    for key, value in settings.items():
        setattr(light, key, value)
    obj = bpy.data.objects.new(name, light)
    obj.location = location
    obj.rotation_euler = (Vector(target) - Vector(location)).to_track_quat("-Z", "Y").to_euler()
    return obj


def _stage_world(name, colour, strength):
    world = bpy.data.worlds.new(name)
    world.use_nodes = True
    bg = world.node_tree.nodes["Background"]
    bg.inputs["Color"].default_value = (*colour, 1)
    bg.inputs["Strength"].default_value = strength
    return world


def _stage_floor(name, colour):
    """A 40 m floor; returns it and its material."""
    mesh = bpy.data.meshes.new(name)
    mesh.from_pydata([(-20, -20, 0), (20, -20, 0), (20, 20, 0), (-20, 20, 0)], [], [(0, 1, 2, 3)])
    mat = bpy.data.materials.new(name)
    mat.use_nodes = True
    mat.node_tree.nodes["Principled BSDF"].inputs["Base Color"].default_value = (*colour, 1)
    mesh.materials.append(mat)
    return bpy.data.objects.new(name, mesh), mat


def _white_stage():
    sun = bpy.data.lights.new("sun", "SUN")
    sun.energy = 3.5
    so = bpy.data.objects.new("preview_sun", sun)
    so.rotation_euler = (math.radians(40), math.radians(15), math.radians(30))
    floor, _ = _stage_floor("preview_floor", (0.8, 0.8, 0.8))
    return _stage_world("w", (0.85, 0.86, 0.88), 0.9), [so, floor]


# Assetto Corsa's previews have a round pool of light on the floor, the same in every one of them: its colour (linear)
# by the distance from its centre (m), measured in them and laid on the floor as render_previews.AC_CAM sees it
SHOWROOM_POOL = [(0.0, (0.0044, 0.0060, 0.0075)), (0.6, (0.0043, 0.0060, 0.0074)), (0.9, (0.0041, 0.0057, 0.0071)),
                 (1.15, (0.0039, 0.0054, 0.0068)), (1.25, (0.0036, 0.0051, 0.0064)), (1.35, (0.0035, 0.0045, 0.0055)),
                 (1.45, (0.0033, 0.0037, 0.0045)), (1.55, (0.0026, 0.0029, 0.0036)), (1.65, (0.0017, 0.0021, 0.0026)),
                 (1.75, (0.0011, 0.0012, 0.0015)), (1.85, (0.0006, 0.0006, 0.0006)), (2.5, (0.0005, 0.0005, 0.0005)),
                 (4.0, (0.0006, 0.0009, 0.0015))]
SHOWROOM_POOL_AT = (0.21, 0.19, 0)                  # its centre
SHOWROOM_POOL_TURN, SHOWROOM_POOL_DEPTH = math.radians(-37.9), 1 / 1.38    # away from AC_CAM it is this much shorter
SHOWROOM_GAIN = 20                                  # the floor's colour is this much lighter, and its light dimmer


def _showroom_stage():
    """Assetto Corsa's own previews: a black room, the round pool of light on the floor under the car, and soft boxes
    whose reflections draw the edges of the dark bodywork."""
    floor, mat = _stage_floor("preview_showroom_floor", (0, 0, 0))
    floor.location, floor.rotation_euler.z = SHOWROOM_POOL_AT, SHOWROOM_POOL_TURN
    floor.scale.y = SHOWROOM_POOL_DEPTH
    tree = mat.node_tree
    bsdf = tree.nodes["Principled BSDF"]
    bsdf.inputs["Specular IOR Level"].default_value = 0.0
    coord = tree.nodes.new("ShaderNodeTexCoord")
    dist = tree.nodes.new("ShaderNodeVectorMath")
    dist.operation = "LENGTH"
    span = tree.nodes.new("ShaderNodeMapRange")
    span.inputs["From Max"].default_value = SHOWROOM_POOL[-1][0]
    ramp = tree.nodes.new("ShaderNodeValToRGB")
    stops = ramp.color_ramp.elements
    stops[1].position = 1.0
    for i, (r, colour) in enumerate(SHOWROOM_POOL):
        stop = stops[i] if i in (0, len(SHOWROOM_POOL) - 1) else stops.new(r / SHOWROOM_POOL[-1][0])
        stop.color = (*(c * SHOWROOM_GAIN for c in colour), 1)
    tree.links.new(coord.outputs["Object"], dist.inputs[0])
    tree.links.new(dist.outputs["Value"], span.inputs["Value"])
    tree.links.new(span.outputs["Result"], ramp.inputs["Fac"])
    tree.links.new(ramp.outputs["Color"], bsdf.inputs["Base Color"])
    aim = (0, 0, 0.25)
    lights = [_stage_light("preview_showroom_top", "AREA", 100, (0, 0.3, 3.2), aim, shape="RECTANGLE", size=2.4, size_y=3.0),
              _stage_light("preview_showroom_key", "AREA", 85, (3.4, 1.6, 2.0), aim, shape="RECTANGLE", size=2.0, size_y=1.2),
              _stage_light("preview_showroom_front", "AREA", 55, (-1.2, 4.2, 1.8), aim, shape="RECTANGLE", size=2.0, size_y=1.2),
              _stage_light("preview_showroom_rim", "AREA", 70, (-2.6, -3.0, 2.0), aim, shape="RECTANGLE", size=2.5, size_y=0.8)]
    # the floor has a light of its own, even all over it, so that the pool keeps its shape: the kart only shades it
    even = _stage_light("preview_showroom_even", "SUN", math.pi / SHOWROOM_GAIN, (0, 0, 5), (0, 0, 0), angle=math.radians(50))
    for name, state, group in (("preview_floor_only", "INCLUDE", [even]), ("preview_not_floor", "EXCLUDE", lights)):
        receivers = bpy.data.collections.new(name)
        receivers.objects.link(floor)
        receivers.collection_objects[0].light_linking.link_state = state
        for light in group:
            light.light_linking.receiver_collection = receivers
    return _stage_world("preview_showroom", (0, 0, 0), 0.0), [floor, *lights, even]


_STAGES = {"white": _white_stage, "showroom": _showroom_stage}


def _set_stage(stage):
    """Light the scene with one of _STAGES, made on its first use in the open file, and hide the others."""
    sc = bpy.context.scene
    marker = "preview_stage_" + stage
    if marker not in bpy.data.collections:
        world, objs = _STAGES[stage]()
        coll = bpy.data.collections.new(marker)
        sc.collection.children.link(coll)
        for obj in objs:
            coll.objects.link(obj)
        world["preview_stage"] = stage
    for other in _STAGES:
        coll = bpy.data.collections.get("preview_stage_" + other)
        if coll is not None:
            coll.hide_render = other != stage
    sc.world = next(w for w in bpy.data.worlds if w.get("preview_stage") == stage)


def render(path, cam_pos, target, lens=50, size=(1280, 800), samples=48, ortho=None, stage="white", region=None):
    """stage: "white", a bright floor and sky, or "showroom", the dark room of Assetto Corsa's previews.
    region: render only this part of the picture, (left, top, right, bottom) in pixels; the file holds just the part."""
    sc = bpy.context.scene
    for o in bpy.data.objects:
        if o.type == "EMPTY":
            o.hide_render = True
    if "preview_cam" not in bpy.data.objects:
        sc.render.engine = "CYCLES"
        sc.cycles.device = "CPU"
        sc.cycles.use_denoising = True
        cam = bpy.data.cameras.new("cam")
        co = bpy.data.objects.new("preview_cam", cam)
        sc.collection.objects.link(co)
        sc.camera = co
    _set_stage(stage)
    sc.cycles.samples = samples
    # "Standard", like a photo: the default AgX washed the lemon number plates out to beige
    sc.view_settings.view_transform = "Standard"
    sc.render.resolution_x, sc.render.resolution_y = size
    sc.render.use_border = sc.render.use_crop_to_border = region is not None
    if region:
        # (Blender cuts the edges down to whole pixels: a hair over each, or rounding makes the part a pixel short)
        left, right = ((x + 0.01) / size[0] for x in (region[0], region[2]))
        bottom, top = ((size[1] - y + 0.01) / size[1] for y in (region[3], region[1]))
        sc.render.border_min_x, sc.render.border_max_x = left, right
        sc.render.border_min_y, sc.render.border_max_y = bottom, top
    cam = bpy.data.objects["preview_cam"]
    cam.data.type = "ORTHO" if ortho else "PERSP"
    if ortho:
        cam.data.ortho_scale = ortho
    cam.data.lens = lens
    cam.location = Vector(cam_pos)
    cam.rotation_euler = (Vector(target) - Vector(cam_pos)).to_track_quat("-Z", "Y").to_euler()
    sc.render.filepath = os.path.abspath(path)
    bpy.ops.render.render(write_still=True)
