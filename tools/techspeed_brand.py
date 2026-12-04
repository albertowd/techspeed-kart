"""The Techspeed brand, as techspeedkart.com has it, drawn at any size: the red T (the site's favicon), the
TECHSPEED wordmark and the navy and red KART EQUIPMENT badge (the site's footer logo).

The wordmark's face is a heavy extended grotesque (Eurostile Extended Black, as the karts' bodywork has it);
Orbitron Black stretched 1.3 times wide is its free (OFL) match (wordmark). The lines under it (RACING
EQUIPMENT on the karts' fronts) are Orbitron SemiBold 1.15 times wide (subline), and the small thin TECHSPEED
labels (the seat, the radiator) Michroma (label). Both fonts are in fonts/ beside this file, with their
licences. The same file is in techspeed-kart, techspeed-velopark and techspeed-taruma, and the editor
(top-race-editor) draws with the same fonts and measures.
"""
import math
import os

from PIL import Image, ImageDraw, ImageFont

HERE = os.path.dirname(os.path.abspath(__file__))
FONTS = os.path.join(HERE, 'fonts')
HEAVY = os.path.join(FONTS, 'Orbitron[wght].ttf')
LIGHT = os.path.join(FONTS, 'Michroma-Regular.ttf')
STRETCH = 1.3               # Orbitron's letters this many times as wide make the wordmark's

# the site's colours
T_RED = (193, 0, 31)        # the T
NAVY = (1, 13, 45)          # the badge's top
RED = (137, 1, 1)           # its bottom
GOLD = (177, 158, 67)       # the rule between
WHITE = (250, 250, 250)

SS = 4                      # drawn this many times over and scaled down, for smooth edges
TILDES = {'Ã': 'A', 'Õ': 'O', 'Ñ': 'N'}


def _font(path, px, weight=None):
    f = ImageFont.truetype(path, max(1, int(round(px))))
    if weight is not None:
        f.set_variation_by_axes([weight])
    return f


def text(s, height, color=WHITE, heavy=True, weight=900, stretch=None):
    """s as an RGBA image cut to its ink, its capitals height pixels tall: in the wordmark's face (heavy), or
    the lighter one. stretch (default: the wordmark's for the heavy face, none for the light) widens it."""
    path = HEAVY if heavy else LIGHT
    stretch = (STRETCH if heavy else 1.0) if stretch is None else stretch
    # the face's capital height, measured on an H, sets the size that makes the capitals height tall
    probe = _font(path, 1000, weight if heavy else None)
    l, t, r, b = probe.getbbox('H')
    f = _font(path, height * SS * 1000 / (b - t), weight if heavy else None)
    cap = height * SS
    # (Orbitron's tilde is a slanted stroke that reads as a grave accent: its Ã, Õ and Ñ drawn as their letter with a
    # wave over it, as Portuguese and Spanish write it)
    marks = [i for i, c in enumerate(s) if heavy and c in TILDES]
    base = ''.join(TILDES.get(c, c) if heavy else c for c in s)
    l, t, r, b = f.getbbox(base)
    pad = SS * 2
    top = int(cap * .5) if marks else 0
    im = Image.new('L', (r - l + 2 * pad, b - t + 2 * pad + top), 0)
    d = ImageDraw.Draw(im)
    d.text((pad - l, pad - t + top), base, font=f, fill=255)
    stem = cap * (.11 + .1 * (weight - 400) / 500)
    for i in marks:
        x0 = pad - l + f.getlength(base[:i])
        w = f.getlength(base[i])
        y = pad + top - cap * .26
        amp = cap * .07
        pts = [(x0 + w * (.18 + .64 * k / 24), y - amp * math.sin(2 * math.pi * k / 24)) for k in range(25)]
        d.line(pts, fill=255, width=max(1, int(stem * .8)), joint='curve')
    im = im.crop(im.getbbox() or (0, 0, 1, 1))
    w = max(1, int(round(im.width * stretch / SS)))
    h = max(1, int(round(im.height / SS)))
    mask = im.resize((w, h), Image.LANCZOS)
    out = Image.new('RGBA', mask.size, tuple(color[:3]) + (255,))
    out.putalpha(mask)
    return out


def fit(make, width, height):
    """make(h) (an image h pixels tall, as text, wordmark) at the largest h that fits width x height."""
    im = make(height)
    if im.width > width:
        im = make(max(1, int(height * width / im.width)))
    return im


def subline(s, height, color=WHITE):
    """A line under the wordmark (RACING EQUIPMENT), its capitals height pixels tall."""
    return text(s, height, color, weight=600, stretch=1.15)


def label(s, height, color=WHITE):
    """A small thin label (the seat's and the radiator's TECHSPEED), its capitals height pixels tall."""
    return text(s, height, color, heavy=False)


def wordmark(height, color=WHITE, registered=False):
    """TECHSPEED in the wordmark's face, height pixels tall; registered adds the site's small circled R."""
    w = text('TECHSPEED', height, color)
    if not registered:
        return w
    r = int(round(height * .42))
    out = Image.new('RGBA', (w.width + int(r * 1.35), w.height), (0, 0, 0, 0))
    out.alpha_composite(w)
    out.alpha_composite(_registered(r, color), (w.width + int(r * .35), 0))
    return out


def _registered(size, color):
    n = size * SS
    im = Image.new('L', (n, n), 0)
    d = ImageDraw.Draw(im)
    d.ellipse((SS, SS, n - SS, n - SS), outline=255, width=max(1, n // 9))
    f = _font(HEAVY, n * .55, 700)
    d.text((n / 2, n / 2), 'R', font=f, fill=255, anchor='mm')
    mask = im.resize((size, size), Image.LANCZOS)
    out = Image.new('RGBA', (size, size), tuple(color[:3]) + (255,))
    out.putalpha(mask)
    return out


def t_logo(size, color=T_RED, background=None, margin=.16):
    """The site's T, size pixels square: its bar 17 of the favicon's pixels wide, both strokes 3 thick, the stem
    13 more below the bar (32 x 32: the bar over x 6-22, y 7-9, the stem x 13-15 to y 22), centred, margin of the
    side clear round it. On background (an RGB colour), else see-through."""
    n = size * SS
    im = Image.new('RGBA', (n, n), tuple(background) + (255,) if background else (0, 0, 0, 0))
    d = ImageDraw.Draw(im)
    span = n * (1 - 2 * margin)
    u = span / 17                                   # a favicon pixel
    x0, y0 = (n - 17 * u) / 2, (n - 16 * u) / 2
    d.rectangle((x0, y0, x0 + 17 * u, y0 + 3 * u), fill=tuple(color[:3]))
    d.rectangle((x0 + 7 * u, y0, x0 + 10 * u, y0 + 16 * u), fill=tuple(color[:3]))
    return im.resize((size, size), Image.LANCZOS)


def badge(width, under='KART EQUIPMENT'):
    """The site's footer logo, width pixels wide (238 x 40 there): a rounded navy plate with TECHSPEED and its
    circled R in white, a gold rule, and a dark red band with under in white."""
    W, H = width * SS, int(round(width * 40 / 238)) * SS
    im = Image.new('RGBA', (W, H), (0, 0, 0, 0))
    plate = Image.new('L', (W, H), 0)
    ImageDraw.Draw(plate).rounded_rectangle((0, 0, W - 1, H - 1), radius=H * .16, fill=255)
    body = Image.new('RGBA', (W, H), NAVY + (255,))
    d = ImageDraw.Draw(body)
    split = H * .60                                 # navy above, red below
    d.rectangle((0, split + H * .02, W, H), fill=RED + (255,))
    d.rectangle((0, split - H * .02, W, split + H * .03), fill=GOLD + (255,))
    im.paste(body, (0, 0), plate)
    im = im.resize((width, H // SS), Image.LANCZOS)
    h = im.height
    w = wordmark(int(round(h * .36)), WHITE, registered=True)
    im.alpha_composite(w, ((width - w.width) // 2 - int(h * .05), int(round(h * .30 - w.height / 2 + h * .01))))
    u = text(under, int(round(h * .17)), WHITE, weight=700)
    im.alpha_composite(u, ((width - u.width) // 2, int(round(h * .81 - u.height / 2))))
    return im


def write_logos(folder):
    """The brand's two pictures in folder: logo.png, the badge 600 pixels wide (AC's and Content Manager's track
    logo, the editor's for the rF2 loading screens), and icon.png, the T on a white tile 256 square (the editor's
    for the rF2 venue icon)."""
    os.makedirs(folder, exist_ok=True)
    badge(600).save(os.path.join(folder, 'logo.png'))
    tile = Image.new('L', (256, 256), 0)
    ImageDraw.Draw(tile).rounded_rectangle((0, 0, 255, 255), 28, fill=255)
    icon = Image.new('RGBA', (256, 256), (0, 0, 0, 0))
    icon.paste(Image.new('RGBA', (256, 256), (246, 246, 246, 255)), (0, 0), tile)
    icon.alpha_composite(t_logo(256))
    icon.save(os.path.join(folder, 'icon.png'))
    return [os.path.join(folder, f) for f in ('logo.png', 'icon.png')]


def banner_words(width, height, under, box=None):
    """A banner's lettering on nothing, width x height: the T on a white tile, then TECHSPEED with under (the
    track's name) below it, in the box (x0, y0, x1, y1; default the banner but a sixth at each end)."""
    x0, y0, x1, y1 = box or (width * .14, height * .14, width * .97, height * .86)
    im = Image.new('RGBA', (width, height), (0, 0, 0, 0))
    side = int(y1 - y0)
    tile = Image.new('L', (side, side), 0)
    ImageDraw.Draw(tile).rounded_rectangle((0, 0, side - 1, side - 1), side * .11, fill=255)
    im.paste(Image.new('RGBA', (side, side), (246, 246, 246, 255)), (int(x0), int(y0)), tile)
    im.alpha_composite(t_logo(side), (int(x0), int(y0)))
    left = x0 + side * 1.18
    mark = fit(lambda h: wordmark(h, WHITE), int(x1 - left), int(side * .42))
    sub = fit(lambda h: subline(under, h, (236, 236, 238)), int(x1 - left), int(side * .22))
    gap = side * .14
    top = y0 + (side - mark.height - gap - sub.height) / 2
    cx = (left + x1) / 2
    im.alpha_composite(mark, (int(cx - mark.width / 2), int(top)))
    im.alpha_composite(sub, (int(cx - sub.width / 2), int(top + mark.height + gap)))
    return im


if __name__ == '__main__':
    # python tools/techspeed_brand.py: the logos in a track's source/track/ui, else in source/logos
    # python tools/techspeed_brand.py banner <name> <width> <height> <out.png> [x0 y0 x1 y1]: a banner's lettering
    import sys
    if sys.argv[1:2] == ['banner']:
        name, w, h, out = sys.argv[2], int(sys.argv[3]), int(sys.argv[4]), sys.argv[5]
        box = tuple(float(v) for v in sys.argv[6:10]) or None
        banner_words(w, h, name, box).save(out)
        print('wrote', out)
        sys.exit()
    root = os.path.dirname(HERE)
    ui = os.path.join(root, 'source', 'track', 'ui')
    for path in write_logos(ui if os.path.isdir(ui) else os.path.join(root, 'source', 'logos')):
        print('wrote', os.path.relpath(path, root))
