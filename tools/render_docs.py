"""Showcase renders for the README and the overtake.gg page.

    python tools/render_docs.py

Writes docs/screens/<n>-<name>.jpg from the source models, docs/liveries.jpg from the first four liveries'
previews of each version, and docs/social_preview.jpg (the repository's picture on GitHub, 1280 x 640) from the
first screen with the Techspeed badge and a caption. The liveries it shows are painted into build/skins
(tools/paint_skins.py) as needed.
"""
import os
import sys

from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import blender_bridge as bb  # noqa: E402
import paint_skins  # noqa: E402
import techspeed_brand as brand  # noqa: E402
import textures  # noqa: E402
from render_previews import skin_previews, swap_skin_textures  # noqa: E402

ROOT = os.path.dirname(HERE)
OUT = os.path.join(ROOT, "docs", "screens")
SIZE = (1600, 900)

# (the first two from a little to the side: from further ahead a light shone on the v2's pod, over TECHSPEED)
SHOTS = [
    ("1-rental", "rental", "01_techspeed", (-2.2, 2.05, 1.08), (0, 0.0, 0.22), 48),
    ("2-rental-v1", "rental_v1", "07_techspeed", (-2.2, 2.05, 1.08), (0, 0.0, 0.22), 48),
    ("3-rental-rear", "rental", "12_techspeed", (1.9, -2.3, 1.15), (0, -0.05, 0.2), 50),
    ("4-rental-v1-side", "rental_v1", "23_techspeed", (3.4, 0.35, 0.55), (0, 0.0, 0.25), 60),
]


GRID = 4                                           # liveries per version in docs/liveries.jpg
SOCIAL = (1280, 640)                               # GitHub's social preview size
SOCIAL_CAPTION = "RENTAL KARTS - V1 AND V2"


def social_preview(screen):
    """docs/social_preview.jpg: the screen scaled to 1280 wide and cropped to 640 high, darkening to grey at the
    bottom, with the Techspeed badge over its lower left and the caption across the foot."""
    w, h = SOCIAL
    shot = Image.open(screen).convert("RGB")
    shot = shot.resize((w, round(shot.height * w / shot.width)), Image.LANCZOS)
    top = 40
    im = shot.crop((0, top, w, top + h)).convert("RGBA")
    fade = Image.linear_gradient("L").resize((w, h // 2))           # 0 at its top, 255 at its foot
    shade = Image.new("RGBA", (w, h // 2), (24, 24, 28, 255))
    shade.putalpha(fade.point(lambda a: int(a * 0.6)))
    im.alpha_composite(shade, (0, h - h // 2))
    badge = brand.badge(520)
    im.alpha_composite(badge, (55, 425))
    caption = brand.fit(lambda px: brand.text(SOCIAL_CAPTION, px, (250, 250, 250), weight=500), w - 2 * 60, 48)
    im.alpha_composite(caption, ((w - caption.width) // 2, 565 - caption.height // 2))
    im.convert("RGB").save(os.path.join(ROOT, "docs", "social_preview.jpg"), quality=90)
    print("wrote social preview")


def set_skin(variant, skin):
    swap_skin_textures(os.path.join(textures.skins_dir(variant), skin), os.path.join(ROOT, "source", variant, "textures"))


def main():
    os.makedirs(OUT, exist_ok=True)
    grid = {v: sorted(textures.skins_for(v))[:GRID] for v in ("rental", "rental_v1")}
    for v in grid:
        paint_skins.paint(v, sorted(set(grid[v]) | {s for _, sv, s, *_ in SHOTS if sv == v}))
    current = None
    for name, variant, skin, cam, target, lens in SHOTS:
        if current != variant:
            bb.open_source(os.path.join(ROOT, "source", variant, variant + ".blend"))
            current = variant
        set_skin(variant, skin)
        tmp = os.path.join(OUT, "_" + name + ".png")
        bb.render(tmp, cam, target, lens=lens, size=SIZE, samples=96)
        Image.open(tmp).convert("RGB").save(os.path.join(OUT, name + ".jpg"), quality=90)
        os.remove(tmp)
        print("wrote", name)
    # livery grid: the first 4 liveries of the rental v2 and v1
    tiles = []
    for variant, skins in grid.items():
        skin_previews(variant, skins, files=("preview.jpg",))
        for skin in skins:
            p = os.path.join(textures.skins_dir(variant), skin, "preview.jpg")
            if os.path.exists(p):
                tiles.append(Image.open(p).convert("RGB").resize((511, 287), Image.LANCZOS))
    if tiles:
        cols = 4
        rows = (len(tiles) + cols - 1) // cols
        grid = Image.new("RGB", (cols * 511, rows * 287), (230, 230, 232))
        for i, t in enumerate(tiles):
            grid.paste(t, ((i % cols) * 511, (i // cols) * 287))
        grid.save(os.path.join(ROOT, "docs", "liveries.jpg"), quality=88)
        print("wrote liveries")
    social_preview(os.path.join(OUT, SHOTS[0][0] + ".jpg"))


if __name__ == "__main__":
    main()
