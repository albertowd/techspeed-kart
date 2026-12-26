"""Preview renders.

    python tools/render_previews.py <rental|rental_v1> -> build/skins/<variant>/<skin>/: preview_ac.jpg (Assetto Corsa's),
                                                         for the Christmas kart's livery preview_hat.jpg, and
                                                         for the first livery preview.jpg (the other games')
    python tools/render_previews.py --beamng-thumbs   -> <config>.jpg in build/beamng/vehicles/techspeed_kart
"""
import os
import sys
import tempfile

import bpy
import numpy as np
from PIL import Image, ImageFilter

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import blender_bridge as bb  # noqa: E402
from cars import AC_CARS, ACTIVE_CARS, BUILD_VARIANTS, CHRISTMAS_CAR, CHRISTMAS_SKIN, built_skins  # noqa: E402
from textures import skins_dir as skins_dir_of  # noqa: E402

ROOT = os.path.dirname(HERE)
SIZE = (1022, 575)
CAM = ((-2.42, 2.2, 1.18), (0, 0.0, 0.2), 50)  # (from further ahead a light shone on the v2's pod, over TECHSPEED)
AC_CAM = ((2.45, 3.15, 1.35), (0, 0.0, 0.3), 47)       # facing right, as every car of the game does
# file: with the Christmas hat, blender_bridge.render's stage, camera
PREVIEWS = {"preview.jpg": (False, "white", CAM),
            "preview_ac.jpg": (False, "showroom", AC_CAM),
            "preview_hat.jpg": (True, "showroom", AC_CAM)}


def swap_skin_textures(skin_dir, base_dir, stems=("body_livery", "tyre")):
    """Point every image node at the skin's copy of its texture (livery, worn tyres), else the base one."""
    for stem in stems:
        path = os.path.join(skin_dir, stem + ".png")
        if not os.path.exists(path):
            path = os.path.join(base_dir, stem + ".png")
        new = bpy.data.images.load(path, check_existing=False)
        for mat in bpy.data.materials:
            if mat.node_tree:
                for nd in mat.node_tree.nodes:
                    # the colour image only, by its file name: the tyre's surface maps (tyre_rough.png, tyre_nrm.png)
                    # start with the same stem, and swapped for the colour they turned the tyres into mirrors
                    if (nd.type == "TEX_IMAGE" and nd.image is not None
                            and os.path.basename(bpy.path.abspath(nd.image.filepath)) == stem + ".png"):
                        nd.image = new


def show_hat(on):
    """The Christmas hat (kart_model._christmas_hat), hidden in the source, shown in the render or not."""
    for obj in bpy.data.objects:
        if obj.name.startswith("hat_"):
            obj.hide_render = obj.hide_viewport = not on
    bpy.context.view_layer.update()


def _picture(folder, view, region=None):
    """Render the open kart as it is; the picture, or its region."""
    stage, (cam, target, lens) = view
    tmp = os.path.join(folder, "_preview.png")
    bb.render(tmp, cam, target, lens=lens, size=SIZE, samples=48, stage=stage, region=region)
    with Image.open(tmp) as im:
        im = im.convert("RGB")
    os.remove(tmp)
    return im


def _livery_seen(folder, view, region, fine):
    """The livery's texel behind each point of a region of the picture, `fine` points a pixel each way: (u, v, whether
    it's livery at all). The kart is drawn in colours that say so: its livery in its own coordinates, the rest black."""
    was = []
    for mat in bpy.data.materials:
        if not mat.node_tree or not any(n.type == "OUTPUT_MATERIAL" for n in mat.node_tree.nodes):
            continue
        tree = mat.node_tree
        out = next(n for n in tree.nodes if n.type == "OUTPUT_MATERIAL")
        old = out.inputs["Surface"].links[0].from_socket if out.inputs["Surface"].links else None
        glow = tree.nodes.new("ShaderNodeEmission")
        glow.inputs["Color"].default_value = (0, 0, 0, 1)
        new = [glow]
        if mat.name == "body_livery":
            coords, cut, join = (tree.nodes.new("ShaderNode" + k) for k in ("UVMap", "SeparateXYZ", "CombineXYZ"))
            tree.links.new(coords.outputs["UV"], cut.inputs[0])
            for k in range(2):
                tree.links.new(cut.outputs[k], join.inputs[k])
            join.inputs[2].default_value = 1.0
            tree.links.new(join.outputs[0], glow.inputs["Color"])
            new += [coords, cut, join]
        tree.links.new(glow.outputs[0], out.inputs["Surface"])
        was.append((tree, out, old, new))
    sc = bpy.context.scene
    form = sc.render.image_settings
    kept = form.file_format, form.color_depth, sc.cycles.use_denoising, sc.cycles.pixel_filter_type
    form.file_format, form.color_depth = "OPEN_EXR", "32"              # (the numbers themselves, not colours)
    sc.cycles.use_denoising, sc.cycles.pixel_filter_type = False, "BOX"
    path = os.path.join(folder, "_seen.exr")
    stage, (cam, target, lens) = view
    bb.render(path, cam, target, lens=lens, size=tuple(s * fine for s in SIZE), samples=1, stage=stage,
              region=[c * fine for c in region])
    form.file_format, form.color_depth, sc.cycles.use_denoising, sc.cycles.pixel_filter_type = kept
    for tree, out, old, new in was:
        if old:
            tree.links.new(old, out.inputs["Surface"])
        for n in new:
            tree.nodes.remove(n)
    im = bpy.data.images.load(path, check_existing=False)
    im.colorspace_settings.name = "Non-Color"
    w, h = im.size
    seen = np.array(im.pixels[:], np.float32).reshape(h, w, -1)[::-1]
    bpy.data.images.remove(im)
    os.remove(path)
    return seen[..., 0], seen[..., 1], seen[..., 2] > 0.999


def _light(a):
    """Screen values (0-255, sRGB) as light (0-1)."""
    a = np.asarray(a, np.float32) / 255
    return np.where(a <= 0.04045, a / 12.92, ((a + 0.055) / 1.055) ** 2.4)


def _screen(a):
    """Light (0-1) as screen values (0-255, sRGB)."""
    a = np.clip(a, 0, 1)
    return 255 * np.where(a <= 0.0031308, a * 12.92, 1.055 * a ** (1 / 2.4) - 0.055)


def _fleet_previews(view, name, skins, skins_dir, base_dir):
    """The previews of a fleet from one camera, as the file name. The karts differ only in the number (and worn or
    new tyres), so the whole picture is rendered once for each look, without a number and all in the number's ink, and
    each kart's comes from the two: ink where its livery has ink (_livery_seen), the bare card elsewhere."""
    fine = 4
    folders = {skin: os.path.join(skins_dir, skin) for skin in skins}
    worn = {skin: os.path.exists(os.path.join(f, "tyre.png")) for skin, f in folders.items()}
    liveries = {skin: np.asarray(Image.open(os.path.join(f, "body_livery.png")).convert("RGB"))
                for skin, f in folders.items()}
    bare, ink = next(iter(liveries.values())).copy(), next(iter(liveries.values())).copy()
    for a in liveries.values():                    # (the ink is the darkest any kart has there)
        np.maximum(bare, a, out=bare)
        np.minimum(ink, a, out=ink)
    n = bare.shape[0]
    depth = bare.astype(np.float32).sum(2) - ink.astype(np.float32).sum(2)
    looks = {}
    with tempfile.TemporaryDirectory() as tmp:
        def swap(livery, skin):                    # the livery, on that kart's tyres
            folder = tempfile.mkdtemp(dir=tmp)     # (a path of its own each time: Blender kept the first picture's)
            Image.fromarray(livery).save(os.path.join(folder, "body_livery.png"))
            swap_skin_textures(folder, base_dir)
            if worn[skin]:
                swap_skin_textures(folders[skin], base_dir, stems=("tyre",))

        for tyres in sorted(set(worn.values())):
            swap(bare, next(s for s in skins if worn[s] == tyres))
            looks[tyres] = np.asarray(_picture(tmp, view), np.float32)
        tyres = next(iter(looks))
        swap(ink, next(s for s in skins if worn[s] == tyres))
        inked = np.asarray(_picture(tmp, view), np.float32)
        change = Image.fromarray((np.abs(inked - looks[tyres]).max(2) > 24).astype(np.uint8) * 255)
        change = change.filter(ImageFilter.MinFilter(3)).filter(ImageFilter.MaxFilter(9))
        x0, y0, x1, y1 = region = change.getbbox()
        u, v, livery = _livery_seen(tmp, view, region, fine)
    # what the ink does to each pixel, in light rather than screen values: mixed in those, the figures came out bolder
    shade = _light(inked[y0:y1, x0:x1]) - _light(looks[tyres][y0:y1, x0:x1])
    x, y = np.clip(u * n - 0.5, 0, n - 1.001), np.clip((1 - v) * n - 0.5, 0, n - 1.001)
    i, j = x.astype(int), y.astype(int)
    fx, fy = x - i, y - j

    def inside(a):                                 # a texel's value seen in each pixel
        at = (a[j, i] * (1 - fx) + a[j, i + 1] * fx) * (1 - fy) + (a[j + 1, i] * (1 - fx) + a[j + 1, i + 1] * fx) * fy
        return (at * livery).reshape(y1 - y0, fine, x1 - x0, fine).mean((1, 3))

    whole = inside(depth)
    for skin, folder in folders.items():
        has = inside(bare.astype(np.float32).sum(2) - liveries[skin].astype(np.float32).sum(2))
        part = np.where(whole > 1, has / np.maximum(whole, 1), 0)[..., None]
        im = looks[worn[skin]].copy()
        im[y0:y1, x0:x1] = _screen(_light(im[y0:y1, x0:x1]) + shade * part)
        Image.fromarray(np.clip(im + 0.5, 0, 255).astype(np.uint8)).save(os.path.join(folder, name), quality=92)


def skin_previews(variant, skins=None, files=None):
    """Render the previews of the liveries painted in build/skins/<variant> (tools/paint_skins.py), or of the named
    ones. files: which of PREVIEWS; by default Assetto Corsa's for every livery and the white one for the first only
    (the other games show no more), the hat's only for the Christmas kart's livery."""
    christmas = AC_CARS[CHRISTMAS_CAR]["variant"] == variant
    bb.open_source(os.path.join(ROOT, "source", variant, variant + ".blend"))
    bpy.context.scene.render.use_persistent_data = True             # (the same kart every time: only its livery changes)
    base_dir = os.path.join(ROOT, "source", variant, "textures")
    skins_dir = skins_dir_of(variant)
    skins = skins or built_skins(os.listdir(skins_dir))
    for name, (hat, stage, cam) in PREVIEWS.items():
        if (files and name not in files) or (hat and not christmas):
            continue
        fleet = [CHRISTMAS_SKIN] if hat else skins if files or stage != "white" else skins[:1]
        show_hat(hat)
        if len(fleet) > 1:
            _fleet_previews((stage, cam), name, fleet, skins_dir, base_dir)
        else:
            folder = os.path.join(skins_dir, fleet[0])
            swap_skin_textures(folder, base_dir)
            _picture(folder, (stage, cam)).save(os.path.join(folder, name), quality=92)
        print("previews", variant, name, "of", len(fleet))


def beamng_thumbs():
    vdir = os.path.join(ROOT, "build", "beamng", "vehicles", "techspeed_kart")
    for cid, car in ACTIVE_CARS.items():
        pc, variant = cid.replace("techspeed_", ""), car["variant"]
        skins_dir = skins_dir_of(variant)
        if variant not in BUILD_VARIANTS:
            continue
        first = sorted(os.listdir(skins_dir))[0]
        p = os.path.join(skins_dir, first, "preview.jpg")
        if os.path.exists(p):
            im = Image.open(p).resize((500, 281), Image.LANCZOS)
            im.save(os.path.join(vdir, pc + ".jpg"), quality=90)
    p = os.path.join(vdir, "rental_13hp.jpg")
    if os.path.exists(p):
        Image.open(p).save(os.path.join(vdir, "default.jpg"))


if __name__ == "__main__":
    if sys.argv[1] == "--beamng-thumbs":
        beamng_thumbs()
    else:
        skin_previews(sys.argv[1], files=("preview_hat.jpg",) if "--hat-only" in sys.argv else None)
