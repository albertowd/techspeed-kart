"""Preview renders.

    python tools/render_previews.py <rental|rental_v1> -> build/skins/<variant>/<skin>/preview.jpg, and for the rental
                                                         preview_hat.jpg, the Christmas kart's
    python tools/render_previews.py --beamng-thumbs   -> <config>.jpg in build/beamng/vehicles/techspeed_kart
"""
import os
import sys

import bpy
from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import blender_bridge as bb  # noqa: E402
from cars import AC_CARS, ACTIVE_CARS, BUILD_VARIANTS, CHRISTMAS_CAR, built_skins  # noqa: E402
from textures import skins_dir as skins_dir_of  # noqa: E402

ROOT = os.path.dirname(HERE)
CAM = ((-1.95, 2.5, 1.15), (0, 0.0, 0.2))      # (pulled back: the longer nose was cut off at the edge)


def livery_image():
    for img in bpy.data.images:
        if img.name.lower().startswith("body_livery") or img.filepath.replace("\\", "/").lower().endswith("/body_livery.png"):
            return img
    return None


def swap_skin_textures(skin_dir, base_dir):
    """Point every image node at the skin's copy of its texture (livery, worn tyres), else the base one."""
    for stem in ("body_livery", "tyre"):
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


def skin_previews(variant, skins=None, hats=None):
    """Render preview.jpg for the liveries painted in build/skins/<variant> (tools/paint_skins.py), or the named ones;
    and preview_hat.jpg where the Christmas kart is built on the variant. hats: only the ones with (True) or without."""
    christmas = AC_CARS[CHRISTMAS_CAR]["variant"] == variant
    src = os.path.join(ROOT, "source", variant, variant + ".blend")
    bb.open_source(src)
    img = livery_image()
    skins_dir = skins_dir_of(variant)
    for skin in skins or built_skins(os.listdir(skins_dir)):
        if img is not None:
            swap_skin_textures(os.path.join(skins_dir, skin), os.path.join(ROOT, "source", variant, "textures"))
        tmp = os.path.join(skins_dir, skin, "_preview.png")
        for hat in (False, True) if christmas else (False,):
            if hats is not None and hat != hats:
                continue
            show_hat(hat)
            bb.render(tmp, CAM[0], CAM[1], lens=50, size=(1022, 575), samples=48)
            Image.open(tmp).convert("RGB").save(os.path.join(skins_dir, skin, "preview_hat.jpg" if hat else "preview.jpg"),
                                                quality=92)
            os.remove(tmp)
        print("preview", skin)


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
        skin_previews(sys.argv[1], hats=True if "--hat-only" in sys.argv else None)
