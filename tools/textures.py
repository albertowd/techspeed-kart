"""Procedural textures: livery atlas per skin, tyre, carbon, radiator, badges.

UV convention: OpenGL (v = 0 at the bottom of the image). The kn5 exporter
flips v for DirectX.
"""
import json
import math
import os

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont

import techspeed_brand as brand
from kart_model import ATLAS, TYRE_V_RIM, TYRE_V_SHOULDER, TYRE_V_SIDEWALL, TYRE_V_TREAD

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FONT_DIR = os.path.join(os.environ.get("WINDIR", "C:/Windows"), "Fonts")
LOGO_FONT = os.path.join(FONT_DIR, "ariblk.ttf")
TEXT_FONT = os.path.join(FONT_DIR, "arialbd.ttf")
# Techspeed's own lettering (techspeed_brand.py): TECHSPEED in its wordmark's face, RACING EQUIPMENT in the lighter
# one under it; (font, weight, stretch): drawn stretch times as wide unless a width is given
TS_FONT = (brand.HEAVY, 900, brand.STRETCH)
TS_SUB = (brand.HEAVY, 600, 1.15)


def _truetype(font, px):
    """A font file, or a (file, weight, stretch) face of a variable one, at px."""
    if isinstance(font, tuple):
        f = ImageFont.truetype(font[0], px)
        f.set_variation_by_axes([font[1]])
        return f
    return ImageFont.truetype(font, px)
NUM_FONT = os.path.join(FONT_DIR, "impact.ttf")

SIZE = 2048

SKINS = {
    "racing": {
        "01_techspeed_red":   dict(number="1", base=(14, 14, 16), main=(200, 16, 22), accent=(232, 150, 52),
                                  plate=(250, 232, 20), num=(10, 10, 10)),
        "07_techspeed_blue":  dict(number="7", base=(12, 16, 40), main=(25, 70, 190), accent=(240, 190, 40),
                                  plate=(250, 250, 250), num=(12, 16, 40)),
        "23_techspeed_white": dict(worn=True, number="23", base=(235, 235, 235), main=(200, 16, 22), accent=(20, 20, 22),
                                  plate=(250, 232, 20), num=(10, 10, 10)),
        "44_techspeed_green": dict(worn=True, number="44", base=(14, 14, 16), main=(20, 140, 60), accent=(230, 230, 230),
                                  plate=(250, 232, 20), num=(10, 10, 10)),
    },
}


class Panel:
    """Maps panel coordinates (metres) of one atlas rectangle to pixels."""

    def __init__(self, img, rect, u_range, v_range):
        self.img, self.draw = img, ImageDraw.Draw(img)
        self.rect, self.ur, self.vr = rect, u_range, v_range

    def px(self, u, v):
        u0, v0, u1, v1 = self.rect
        fu = (u - self.ur[0]) / (self.ur[1] - self.ur[0])
        fv = (v - self.vr[0]) / (self.vr[1] - self.vr[0])
        return ((u0 + fu * (u1 - u0)) * SIZE, (1 - (v0 + fv * (v1 - v0))) * SIZE)

    def scale(self):
        """pixels per metre along u and v."""
        u0, v0, u1, v1 = self.rect
        return ((u1 - u0) * SIZE / (self.ur[1] - self.ur[0]), (v1 - v0) * SIZE / (self.vr[1] - self.vr[0]))

    def fill(self, color):
        u0, v0, u1, v1 = self.rect
        self.draw.rectangle([u0 * SIZE, (1 - v1) * SIZE, u1 * SIZE, (1 - v0) * SIZE], fill=color)

    def poly(self, pts, color):
        self.draw.polygon([self.px(u, v) for u, v in pts], fill=color)

    def band(self, curve_a, curve_b, color):
        """Fill between two curves given as lists of (u, v)."""
        self.poly(list(curve_a) + list(reversed(curve_b)), color)

    def text(self, s, u, v, height_m, color, font=LOGO_FONT, shear=0.18, width_m=None, outline=None, angle=0.0):
        """Draw text centred at (u, v), height in metres (along v); angle (deg) turns it anticlockwise as painted."""
        su, sv = self.scale()
        h_px = max(8, int(height_m * sv))
        f = _truetype(font, h_px)
        l, t, r, b = f.getbbox(s)
        w, h = r - l, b - t
        pad = int(h * 0.4) + 4
        layer = Image.new("RGBA", (w + 2 * pad + int(h * shear), h + 2 * pad), (0, 0, 0, 0))
        d = ImageDraw.Draw(layer)
        if outline:
            d.text((pad - l, pad - t), s, font=f, fill=outline, stroke_width=max(2, h_px // 12), stroke_fill=outline)
        d.text((pad - l, pad - t), s, font=f, fill=color)
        if shear:
            layer = layer.transform(layer.size, Image.AFFINE, (1, shear, -shear * layer.size[1] * 0.5, 0, 1, 0),
                                    resample=Image.BICUBIC)
        # stretch u so that the text has the requested width (or keeps aspect in metres)
        stretch = font[2] if isinstance(font, tuple) else 1.0
        target_w = int((width_m * su) if width_m else layer.size[0] * su / sv * stretch)
        layer = layer.resize((max(1, target_w), layer.size[1]), Image.LANCZOS)
        if angle:
            layer = layer.rotate(angle, resample=Image.BICUBIC, expand=True)
        cx, cy = self.px(u, v)
        self.img.alpha_composite(layer, (int(cx - layer.size[0] / 2), int(cy - layer.size[1] / 2)))

    def rounded(self, u0, v0, u1, v1, radius_m, color):
        a, b = self.px(u0, v1), self.px(u1, v0)
        r = int(radius_m * self.scale()[0])
        self.draw.rounded_rectangle([min(a[0], b[0]), min(a[1], b[1]), max(a[0], b[0]), max(a[1], b[1])], r, fill=color)


def _swoosh(n, u_start, u_end, v_lo, v_hi, bend, thick):
    """Curved stripe as a polygon: n points along u."""
    top, bot = [], []
    for i in range(n + 1):
        t = i / n
        u = u_start + (u_end - u_start) * t
        v = v_lo + (v_hi - v_lo) * t + bend * math.sin(math.pi * t)
        w = thick * math.sin(math.pi * min(1, t * 1.2 + 0.05)) ** 0.6
        top.append((u, v + w / 2))
        bot.append((u, v - w / 2))
    return top + list(reversed(bot))


def livery(sc, skin, out_path):
    style = skin.get("style")
    if style:                                     # the rental fleets
        img = Image.new("RGBA", (SIZE, SIZE), BLACK + (255,))
        _nose_fleet(img, sc, style == "v1")
        _panel_fleet(img, sc, skin, style == "v1")
        if style == "v2":
            _pods_fleet(img, sc, skin)
            _rear_fleet_v2(img, sc, skin)
        else:
            _pods_fleet_v1(img, sc)
            _rear(img, sc, skin)                  # the v1's own cover (onboard frames)
        img = img.filter(ImageFilter.GaussianBlur(0.6))
        img.convert("RGB").save(out_path)
        return
    img = Image.new("RGBA", (SIZE, SIZE), skin["base"] + (255,))
    base, main, acc = skin["base"], skin["main"], skin["accent"]
    white = (245, 245, 245)

    # ---------------- nose (u = viewer's left->right from the front, v rows along the profile)
    pn = sc.panels["nose"]
    P = Panel(img, ATLAS["nose"], pn["u"], pn["v"])
    rows = pn["rows"]
    P.fill(base)
    vtop1, vfront = rows[6], rows[9]
    for s in (-1, 1):
        # red side wings with an orange swoosh
        P.poly([(s * 0.20, rows[0]), (s * 0.52, rows[0]), (s * 0.52, rows[-1]), (s * 0.30, rows[-1]),
                (s * 0.24, vfront), (s * 0.20, vtop1)], main)
        P.poly([(s * u, v) for u, v in _swoosh(24, 0.24, 0.50, vtop1 + 0.01, rows[2], 0.03, 0.035)], acc)
        P.poly([(s * u, v) for u, v in _swoosh(24, 0.28, 0.52, vfront - 0.01, vtop1 + 0.02, 0.02, 0.018)], base)
    P.text("TECHSPEED", 0.0, (rows[6] + rows[8]) / 2 + 0.005, 0.042, white, font=TS_FONT, width_m=0.36)
    P.text("RACING EQUIPMENT", 0.0, (rows[7] + rows[9]) / 2 - 0.012, 0.018, white, font=TS_SUB, shear=0, width_m=0.27)

    # ---------------- front panel (u = viewer left->right, v from the bottom up)
    pp = sc.panels["panel"]
    P = Panel(img, ATLAS["panel"], pp["u"], pp["v"])
    P.fill(base)
    total = pp["v"][1]
    plate_lo, plate_hi = total * 0.60, total * 0.93
    P.poly([(u, v) for u, v in _swoosh(20, -0.02, 0.10, 0.02, plate_lo - 0.02, 0.04, 0.05)], main)
    P.poly([(u, v) for u, v in _swoosh(20, 0.00, 0.07, 0.06, plate_lo - 0.05, 0.03, 0.02)], acc)
    P.poly([(u, v) for u, v in _swoosh(20, 0.02, -0.12, 0.10, plate_lo - 0.01, -0.03, 0.035)], main)
    P.rounded(-0.135, plate_lo, 0.135, plate_hi, 0.04, skin["plate"])
    P.text(skin["number"], 0.0, (plate_lo + plate_hi) / 2, (plate_hi - plate_lo) * 0.72, skin["num"], font=NUM_FONT,
           shear=0.12)
    P.text("TECHSPEED", 0.0, (plate_hi + total) / 2 + 0.004, 0.018, white, font=TS_FONT, width_m=0.15)

    # ---------------- side pods (u: metres, panel 'front' tells which end is the front)
    for key in ("pod_L", "pod_R"):
        if key not in sc.panels or sc.panels[key].get("kind") == "v1":     # the v1's: _pods_fleet_v1
            continue
        pd = sc.panels[key]
        P = Panel(img, ATLAS[key], pd["u"], pd["v"])
        P.fill(base)
        f = pd["front"]                       # +1: front at +u (right pod), -1: front at -u (left pod)
        tops = pd["top"]
        if pd.get("kind") == "rental":
            def Uy(y):
                return f * y
            # red band under the top edge, sloping up towards the rear, thin orange line under it
            P.poly([(Uy(y), z - 0.075) for y, z in tops] + [(Uy(y), 0.47) for y, z in reversed(tops)], main)
            P.poly([(Uy(y), z - 0.083) for y, z in tops] + [(Uy(y), z - 0.075) for y, z in reversed(tops)], acc)
            # swoosh from the front bottom
            P.poly([(Uy(y), v) for y, v in _swoosh(30, 0.30, -0.10, 0.13, 0.21, 0.03, 0.05)], main)
            a, b = sorted((Uy(0.14), Uy(0.28)))
            P.rounded(a, 0.135, b, 0.27, 0.02, skin["plate"])
            P.text(skin["number"], (a + b) / 2, 0.20, 0.11, skin["num"], font=NUM_FONT, shear=0.12)
            if key == "pod_L":
                P.text("VELOPARK", Uy(-0.04), 0.17, 0.045, acc, width_m=0.22)
            continue

        def U(t):                             # t = 0 rear end .. 1 front end
            return f * (-0.34 + 0.67 * t)

        # top edge stripe in main colour (the pod top is smeared by the side projection)
        P.poly([(U((y + 0.34) / 0.67), z - 0.035) for y, z in tops] +
               [(U((y + 0.34) / 0.67), 0.30) for y, z in reversed(tops)], main)
        # swooshes running forward from the plate
        P.poly([(U(t), v) for t, v in _swoosh(30, 0.20, 1.02, 0.07, 0.10, 0.06, 0.07)], main)
        P.poly([(U(t), v) for t, v in _swoosh(30, 0.24, 1.0, 0.125, 0.12, 0.05, 0.03)], acc)
        P.poly([(U(t), v) for t, v in _swoosh(30, 0.35, 1.0, 0.035, 0.06, 0.02, 0.025)], main)
        a, b = sorted((U(0.02), U(0.21)))
        P.rounded(a, 0.055, b, 0.235, 0.02, skin["plate"])
        P.text(skin["number"], (a + b) / 2, 0.145, 0.15, skin["num"], font=NUM_FONT, shear=0.12)
        P.text("TECHSPEED", U(0.55), 0.165, 0.040, white, font=TS_FONT, width_m=0.30)
        P.text("RACING EQUIPMENT", U(0.57), 0.125, 0.016, white, font=TS_SUB, shear=0, width_m=0.20)

    _rear(img, sc, skin)

    img = img.filter(ImageFilter.GaussianBlur(0.6))
    img.convert("RGB").save(out_path)


TYRE_LINE_V = 0.43     # the new-tyre red line: on the tread, a little towards the inner side


def _rear(img, sc, skin):
    """The rear cover's print for the racing kart and the rental v1."""
    white = (245, 245, 245)
    base = skin.get("base", BLACK)
    rental = sc.family == "rental"
    # ---------------- rear bumper (u = x seen from behind)
    pr = sc.panels["rear"]
    P = Panel(img, ATLAS["rear"], pr["u"], pr["v"])
    rows = pr["rows"]
    P.fill((22, 22, 24) if not rental else base)
    if pr.get("kind") == "rental_cover_v1":
        # the v1's cover (onboard frames): dark plastic, red over the rounded top of the rear, an orange reflector
        # on each side of the rear face, and "CURTA VENCER" in yellow across the straight rear face; nothing else
        # rows (kart_model._rear_cover_rental, v1): 2-4 the top panel to its rear edge, 5-6 the vertical step in
        # the middle / the slope at the sides, 7-8 the shelf, 9-11 the lower face
        P.fill((16, 16, 18))                                  # the same black as the rest of the kart
        P.rounded(-0.43, rows[5] - 0.004, 0.43, rows[4] + 0.030, 0.024, (196, 44, 36))     # red round the top edge
        P.text("CURTA VENCER", 0.0, (rows[5] + rows[6]) / 2, 0.030, (240, 200, 30), font=TEXT_FONT, shear=0,
               width_m=0.38)                                  # on the vertical step, under the red edge
        # round orange decals (as the v2's) on the side slopes curving up over the tyres, facing back and up
        su, sv = P.scale()
        for x in (-0.50, 0.50):
            cx, cy = P.px(x, rows[6])
            r = 0.034
            P.draw.ellipse([cx - r * su, cy - r * sv, cx + r * su, cy + r * sv], fill=(238, 96, 40))
        # TECHSPEED on the top deck behind the seat
        P.text("TECHSPEED", 0.0, (rows[2] + rows[3]) / 2, 0.024, (235, 235, 235), font=TS_FONT, width_m=0.24)
    elif rental:
        black = (16, 16, 18)
        P.fill(black)                                         # the rental cover is plain black plastic
        # yellow number plate on the rear face, over the exhaust tips (rear.jpg)
        vb0, vb1 = rows[6] - 0.01, rows[5] + 0.025
        P.rounded(-0.085, vb0, 0.085, vb1, 0.02, skin["plate"])
        P.text(skin["number"], 0.0, (vb0 + vb1) / 2, (vb1 - vb0) * 0.7, skin["num"], font=NUM_FONT, shear=0.12)
        # web address across the deck behind the seat (rear-3q.jpg)
        P.text("WWW.TECHSPEEDKART.COM", 0.0, (rows[3] + rows[4]) / 2, 0.026, white, font=TEXT_FONT, shear=0,
               width_m=0.42)
        # four round orange stickers on the rear face, two each side (decals, not lights)
        su, sv = P.scale()
        vc = (rows[5] + rows[6]) / 2
        for x in (-0.46, -0.36, 0.36, 0.46):
            cx, cy = P.px(x, vc)
            r = 0.038
            P.draw.ellipse([cx - r * su, cy - r * sv, cx + r * su, cy + r * sv], fill=(235, 70, 20))
            if abs(x) > 0.4:                                  # the outer ones carry a V mark
                P.poly([(x - 0.022, vc + 0.012), (x, vc - 0.018), (x + 0.022, vc + 0.012), (x + 0.012, vc + 0.012),
                        (x, vc - 0.004), (x - 0.012, vc + 0.012)], (250, 170, 60))
    else:
        P.text("TECHSPEED", 0.0, (rows[5] + rows[6]) / 2, 0.03, white, font=TS_FONT, width_m=0.30)


# ---------------------------------------------------------------- rental fleet liveries
# The rental fleets as photographed, numbered 1 to FLEET_SIZE: the same livery on every kart, only the number
# changes. v2 (steel protector, front.jpg, front-panel-nose.jpg, side-right.jpg, sidepod-ballast-fuel.jpg,
# rear.jpg, rear-3q.jpg): gloss black (the bluish sheen in the photos is the sky reflected) with red-to-orange
# flames, a pale orange hook and gold pinstripes, lemon plates with a serif number, Velopark logos. v1 (rubber band, protector-v1-top.jpg,
# protector-v1-side-3q.jpg): gloss black with red and gold, a condensed number.
FLEET_SIZE = 36
WORN_EVERY = 3            # every third kart (3, 6, 9...) runs worn tyres, in both games
BLACK = (16, 16, 18)
RED = (222, 34, 26)
ORANGE = (246, 122, 30)
PALE = (250, 184, 96)     # the pale orange inside the flames
GOLD = (214, 164, 70)
LEMON = (255, 236, 0)
WHITE = (245, 245, 245)


def _font(name, fallback):
    path = os.path.join(FONT_DIR, name)
    return path if os.path.exists(path) else fallback


SERIF_NUM = _font("COOPBL.TTF", NUM_FONT)          # the v2's plates: a fat serif figure
NARROW_NUM = _font("ARIALNB.TTF", NUM_FONT)        # the v1's: tall and condensed


def _fleet(style):
    return {"%02d_techspeed" % n: dict(number=str(n), style=style, worn=n % WORN_EVERY == 0, plate=LEMON,
                                       num=(12, 12, 12)) for n in range(1, FLEET_SIZE + 1)}


def skins_for(variant):
    """The skins of a variant: its own list, else its family's (rental_v1 has its own fleet livery)."""
    from kart_model import family
    return SKINS.get(variant) or SKINS[family(variant)]


def _mix(a, b, t):
    return tuple(int(round(x + (y - x) * t)) for x, y in zip(a, b))


def _grad_poly(P, pts, c0, c1, u0, u1):
    """Fill a polygon with a colour running from c0 at u0 to c1 at u1."""
    x0, x1 = P.px(u0, 0)[0], P.px(u1, 0)[0]
    mask = Image.new("L", P.img.size, 0)
    ImageDraw.Draw(mask).polygon([P.px(u, v) for u, v in pts], fill=255)
    box = mask.getbbox()
    if not box:
        return
    xs = np.arange(box[0], box[2])
    t = np.clip((xs - x0) / ((x1 - x0) or 1), 0, 1)
    row = np.array([_mix(c0, c1, k) for k in t], np.uint8)
    grad = Image.fromarray(np.repeat(row[None], box[3] - box[1], 0), "RGB").convert("RGBA")
    P.img.paste(grad, box[:2], mask.crop(box))


def _curve(n, f):
    return [f(i / n) for i in range(n + 1)]


VELOPARK_LOGO = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "source", "logos", "velopark.png")


def _velopark_px(img, cx, cy, h, aspect=1.0):
    """The Velopark logo (source/logos/velopark.png: the orange V with chequered flags and the VELOPARK
    badge, from the track's site) centred at pixel (cx, cy), h pixels tall (aspect: x pixels per y pixel)."""
    logo = Image.open(VELOPARK_LOGO).convert("RGBA")
    w = max(1, int(round(h * logo.size[0] / logo.size[1] * aspect)))
    logo = logo.resize((w, max(1, int(round(h)))), Image.LANCZOS)
    img.alpha_composite(logo, (int(cx - logo.size[0] / 2), int(cy - logo.size[1] / 2)))


def _velopark(P, u, v, size, angle=0.0):
    """The Velopark logo on a panel, size (m) tall; angle (deg) turns it anticlockwise as painted (-90: its top
    towards +u)."""
    su, sv = P.scale()
    cx, cy = P.px(u, v)
    if not angle:
        _velopark_px(P.img, cx, cy, size * sv, su / sv)
        return
    logo = Image.open(VELOPARK_LOGO).convert("RGBA")
    wm, hm = size * logo.size[0] / logo.size[1], size              # metres
    a = math.radians(angle)
    bw, bh = abs(wm * math.cos(a)) + abs(hm * math.sin(a)), abs(wm * math.sin(a)) + abs(hm * math.cos(a))
    logo = logo.rotate(angle, resample=Image.BICUBIC, expand=True)
    logo = logo.resize((max(1, int(round(bw * su))), max(1, int(round(bh * sv)))), Image.LANCZOS)
    P.img.alpha_composite(logo, (int(cx - logo.size[0] / 2), int(cy - logo.size[1] / 2)))


def _roundel(P, u, v, r, logo):
    """A round sticker: red-orange, with the Velopark logo (or plain)."""
    su, sv = P.scale()
    cx, cy = P.px(u, v)
    # drawn 4x over and scaled down, for a smooth edge (it stepped, the rear atlas being coarse along v)
    w, h, ss = int(2 * r * su) + 4, int(2 * r * sv) + 4, 4
    lay = Image.new("L", (w * ss, h * ss), 0)
    ImageDraw.Draw(lay).ellipse([2 * ss, 2 * ss, (w - 2) * ss, (h - 2) * ss], fill=255)
    lay = lay.resize((w, h), Image.LANCZOS)
    P.img.paste(Image.new("RGBA", (w, h), (238, 78, 30, 255)), (int(cx - w / 2), int(cy - h / 2)), lay)
    if logo:
        _velopark(P, u, v, r * 1.6)


def _plate(P, u0, v0, u1, v1, r, skin, font, scale=0.72, shear=0.10):
    P.rounded(u0, v0, u1, v1, r, skin["plate"])
    P.text(skin["number"], (u0 + u1) / 2, (v0 + v1) / 2, (v1 - v0) * scale, skin["num"], font=font, shear=shear)


PAINT_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "source", "paint")


def _traced(P, sc, key):
    """Lay a part's paint traced off the photos (tools/dev/photo_paint.py: source/paint/<variant>_<key>.png) over its
    panel; False if there is none. Returns the traced image as well (to place the vector parts by)."""
    meta = os.path.join(PAINT_DIR, sc.variant + ".json")
    if not os.path.exists(meta):
        return None
    with open(meta, encoding="utf-8") as fh:
        m = json.load(fh).get(key)
    if not m:
        return None
    im = Image.open(os.path.join(PAINT_DIR, m["file"])).convert("RGB")
    (u0, u1), (v0, v1) = m["u"], m["v"]
    x0, y0 = P.px(u0, v1)
    x1, y1 = P.px(u1, v0)
    P.img.paste(im.resize((int(round(x1 - x0)), int(round(y1 - y0))), Image.LANCZOS), (int(round(x0)), int(round(y0))))
    return im, m


def _nose_fleet(img, sc, v1):
    pn = sc.panels["nose"]
    P = Panel(img, ATLAS["nose"], pn["u"], pn["v"])
    rows = pn["rows"]
    r = lambda k: float(np.interp(k, range(len(rows)), rows))       # noqa: E731  (fractional profile row)
    P.fill(BLACK)                    # black (the blue in the photos is the light on the gloss, the user)
    traced = None if v1 else _traced(P, sc, "nose")
    for s in (-1, 1):
        if traced:
            # the logo between the brake duct's notch and the wing end's round cut, low on the band (the photos; the
            # user: it ran into the cut and sat too high)
            _velopark(P, s * 0.477, r(8.0), 0.05)
            continue
        if v1:
            # red over each fin's top and front, a black slash across it and two gold chevrons
            P.poly([(s * 0.21, r(2.6)), (s * 0.59, r(2.2)), (s * 0.59, r(8.6)), (s * 0.40, r(8.6)),
                    (s * 0.30, r(6.0)), (s * 0.21, r(4.4))], RED)
            P.poly([(s * 0.34, r(3.0)), (s * 0.40, r(3.0)), (s * 0.50, r(8.6)), (s * 0.44, r(8.6))], BLACK)
            for _k, off in enumerate((0.0, 0.035)):
                a = 0.47 + off
                P.poly([(s * a, r(3.4)), (s * (a + 0.02), r(3.4)), (s * (a + 0.06), r(5.6)), (s * (a + 0.02), r(7.6)),
                        (s * a, r(7.6)), (s * (a + 0.04), r(5.6))], GOLD)
            continue
        # v2 (the studio front and 3/4 shots, the paddock shot): on each wing's sloping top a red band, orange towards
        # its inner end, from the wing's outer end along the slope and then sweeping down over the crease to a point on
        # the front band near the end of TECHSPEED; a thin gold pinstripe along its upper edge, a black gap between; a
        # yellow hook inside the band near its inner end, following its lower edge, outlined in black; the Velopark logo
        # small, under the wing's outer top corner. (The band was a straight strip on the crease with a pale stripe.)
        xb = lambda t: s * (0.555 - 0.31 * t)                     # noqa: E731  outer end (t 0) to the inner point (t 1)
        up = lambda t: 3.25 + 1.2 * t + 4.3 * t ** 3                 # noqa: E731  the band's upper edge (row)
        lo = lambda t: 6.5 + 0.5 * t + 1.95 * t ** 3                 # noqa: E731  its lower edge
        band = (_curve(24, lambda t: (xb(t), r(up(t)))) + [(s * 0.238, r(8.9))] +
                _curve(24, lambda t: (xb(1 - t), r(lo(1 - t)))))
        _grad_poly(P, band, RED, (240, 92, 26), s * 0.555, s * 0.25)
        P.band(_curve(20, lambda t: (xb(0.85 * t), r(up(0.85 * t) - 0.30))),
               _curve(20, lambda t: (xb(0.85 * t), r(up(0.85 * t) - 0.17))), GOLD)
        hk = lambda t: 0.50 + 0.36 * t                              # noqa: E731
        wd = lambda t: 0.55 * math.sin(math.pi * t) ** 0.7           # noqa: E731
        for grow, col in ((0.13, BLACK), (0.0, (244, 194, 64))):
            hook = (_curve(16, lambda t: (xb(hk(t)), r(lo(hk(t)) - 0.28 + grow))) +
                    _curve(16, lambda t: (xb(hk(1 - t)), r(lo(hk(1 - t)) - 0.28 - wd(1 - t) - grow))))
            P.poly(hook, col)
        # the logo between the brake duct's notch and the wing end's round cut (the user, 514401612: it ran into the cut)
        _velopark(P, s * 0.477, r(7.55), 0.046)
    # low on the face, just over the protector's top tube (the studio front and 3/4 shots; it sat in the face's upper half)
    P.text("TECHSPEED", 0.0, r(9) + (r(8) - r(9)) * 0.62, 0.055, WHITE, font=TS_FONT, shear=0, width_m=0.40)


def _pods_fleet_v1(img, sc):
    """The v1's small side pods (kart_model._pods_v1; u: drawn y, the front at +u on the right and -u on the left, v:
    height; protector-v1-side-3q.jpg): red over the rounded top and down the outer face's upper edge, a gold pinstripe
    under it, black below with TECHSPEED and RACING EQUIPMENT in white just over the band (its top 0.155)."""
    for key in ("pod_L", "pod_R"):
        pd = sc.panels.get(key)
        if not pd or pd.get("kind") != "v1":
            continue
        P = Panel(img, ATLAS[key], pd["u"], pd["v"])
        P.fill(BLACK)
        f = pd["front"]
        u0, u1 = sorted((f * pd["y"][0], f * pd["y"][1]))
        _zb, zt = pd["z"]
        red = zt - 0.035
        P.poly([(u0 - 0.02, red), (u1 + 0.02, red), (u1 + 0.02, pd["v"][1]), (u0 - 0.02, pd["v"][1])], RED)
        P.poly([(u0 - 0.02, red - 0.006), (u1 + 0.02, red - 0.006), (u1 + 0.02, red - 0.003),
                (u0 - 0.02, red - 0.003)], GOLD)
        mid = (u0 + u1) / 2
        width = min(0.26, (u1 - u0) * 0.8)
        P.text("TECHSPEED", mid, 0.187, 0.024, WHITE, font=TS_FONT, width_m=width)
        P.text("RACING EQUIPMENT", mid, 0.166, 0.010, WHITE, font=TS_SUB, shear=0, width_m=width * 0.75)


def _panel_fleet(img, sc, skin, v1):
    pp = sc.panels["panel"]
    P = Panel(img, ATLAS["panel"], pp["u"], pp["v"])
    total = pp["v"][1]
    ws = np.array(pp["width"])
    w = lambda v: float(np.interp(v, ws[:, 0], ws[:, 1]))          # noqa: E731  half width up the panel
    P.fill(BLACK)
    traced = None if v1 else _traced(P, sc, "panel")
    if traced:
        # the plate drawn over the traced one, where the photo has it (the traced yellow's top block)
        im, m = traced
        a = np.asarray(im).astype(int)
        yel = (np.abs(a - np.array([244, 194, 64])).sum(2) < 30)
        H, W = yel.shape
        rows = np.nonzero(yel[: H // 2].sum(1) > W * 0.3)[0]
        cols = np.nonzero(yel[rows[0]: rows[-1] + 1].sum(0) > (rows[-1] - rows[0]) * 0.5)[0]
        (mu0, mu1), (mv0, mv1) = m["u"], m["v"]
        U = lambda x: mu0 + (mu1 - mu0) * x / (W - 1)                # noqa: E731
        V = lambda y: mv1 - (mv1 - mv0) * y / (H - 1)                # noqa: E731
        pu0, pu1, pv1, pv0 = U(cols[0]), U(cols[-1]), V(rows[0]), V(rows[-1])
        P.rounded(pu0 - 0.003, pv0 - 0.003, pu1 + 0.003, pv1 + 0.003, 0.033, BLACK)
        _plate(P, pu0, pv0, pu1, pv1, 0.03, skin, SERIF_NUM, 0.70, 0.06)
        P.text("TECHSPEED", 0.0, (pv1 + total) / 2 + 0.002, 0.018, WHITE, font=TS_FONT, shear=0, width_m=0.16)
        return
    if not v1:
        _panel_v2(P, pp, w, total, skin)
        return
    lo, hi = total * 0.61, total * 0.93
    # red down the right edge beside the plate, then flames from under the plate down across the waist
    # (it stops short of the top: the panel's sides and back take their colour from its top right corner)
    P.poly([(w(hi) * 0.80, total * 0.955), (w(hi) * 1.1, total * 0.955), (w(lo) * 1.1, lo - 0.02), (w(lo) * 0.80, lo)], RED)
    end = total * (0.16 if v1 else 0.12)

    def flame(c0, c1, half0, half1, t_bend=0.5):
        a = _curve(18, lambda t: (w(lo - (lo - end) * t) * (c0 + (c1 - c0) * t - half0 * (1 - t) - half1 * t),
                                  lo - (lo - end) * t))
        b = _curve(18, lambda t: (w(lo - (lo - end) * t) * (c0 + (c1 - c0) * t + half0 * (1 - t) + half1 * t),
                                  lo - (lo - end) * t ** 1.15))
        return a + b[::-1]

    P.poly(flame(0.25, -0.30, 0.80, 0.10), RED)
    P.poly(flame(0.45, 0.05, 0.28, 0.04), GOLD if v1 else PALE)
    P.poly(flame(-0.08, -0.50, 0.06, 0.02), BLACK)
    P.poly(flame(-0.62, -0.85, 0.10, 0.02), RED)
    if v1:
        _plate(P, -w(hi) * 0.62, lo + 0.01, w(hi) * 0.62, hi, 0.02, skin, NARROW_NUM, 0.80, 0.0)
    else:
        _plate(P, -w(hi) * 0.80, lo, w(hi) * 0.72, hi, 0.035, skin, SERIF_NUM, 0.70, 0.06)
    P.text("TECHSPEED", 0.0, (hi + total) / 2 + 0.003, 0.018, WHITE, font=TS_FONT, shear=0, width_m=0.16)


def _panel_v2(P, pp, w, total, skin):
    """The v2's front panel livery, traced off the studio front shot (514401612) in the panel's own coordinates (u across
    from the viewer's left, v up the spine from the bill's tip): TECHSPEED over the yellow plate; under the plate a red
    flame filling the neck's right half down to a point just below the stud, a pale orange J inside it curving down the
    neck's middle and hooking right at the bottom, two thin red strokes on the black to its left; the bill plain black.
    (It was a set of vertical flames running down the whole neck into the bill.)"""
    ys = [84, 91, 108, 141, 184, 235, 295, 358, 422, 482, 583, 671]                 # the photo's rows (2x crop) ...
    vs = [0.745, 0.731, 0.683, 0.617, 0.551, 0.484, 0.415, 0.345, 0.277, 0.213, 0.114, 0.029]   # ... and v there
    sv = total / 0.745
    V = lambda y: float(np.interp(y, ys, vs)) * sv                    # noqa: E731
    U = lambda x: (x - 320) / 1393.0                                   # noqa: E731  (1393 px a metre, centre at 320)
    T = lambda pts: [(U(x), V(y)) for x, y in pts]                     # noqa: E731
    edge = lambda v, k=1.06: w(v) * k                                  # noqa: E731
    v_pl = V(282)                                                      # the plate's bottom
    # the red flame: from under the plate's left-middle round the panel's right edge down to its point
    left = T([(318, 288), (296, 340), (272, 400), (256, 455), (259, 505), (284, 548), (330, 568), (392, 574)])   # (just left of the J)
    right = [(edge(v), v) for v in np.linspace(V(574) + 0.01, total * 0.86, 14)]
    P.poly(left + right + [(U(330), total * 0.86), (U(330), v_pl)], RED)
    # thin red strokes on the black, left of the flame
    for a, b, wd in (((292, 286), (205, 398), 0.0045), ((254, 286), (203, 350), 0.0035)):
        (u0, v0), (u1, v1_) = T([a, b])
        n = np.array([v1_ - v0, -(u1 - u0)])
        n = n / np.linalg.norm(n) * wd
        P.poly([(u0 - n[0], v0 - n[1]), (u0 + n[0], v0 + n[1]), (u1 + n[0] * 0.3, v1_ + n[1] * 0.3),
                (u1 - n[0] * 0.3, v1_ - n[1] * 0.3)], RED)
    # a black stroke through the red, from under the plate's right down to the flame's right edge
    P.band(T([(400, 288), (382, 330), (360, 380)]), T([(414, 288), (394, 330), (366, 382)]), BLACK)
    # the pale orange J
    jc = [(342, 292), (318, 340), (294, 400), (278, 455), (281, 505), (302, 540), (338, 553), (372, 556)]
    jw = [22, 21, 19, 17, 15, 13, 10, 3]
    pts = T(jc)
    out_, in_ = [], []
    for k_, (q, wd) in enumerate(zip(pts, jw)):
        a_ = pts[max(k_ - 1, 0)]
        b_ = pts[min(k_ + 1, len(pts) - 1)]
        t = np.array([b_[0] - a_[0], b_[1] - a_[1]])
        n = np.array([-t[1], t[0]]) / np.linalg.norm(t) * wd / 1393.0
        out_.append((q[0] + n[0], q[1] + n[1]))
        in_.append((q[0] - n[0], q[1] - n[1]))
    P.poly(out_ + in_[::-1], PALE)
    # the plate, with a thin black rim, and TECHSPEED over it
    u0, u1 = U(165), U(472)
    P.rounded(u0 - 0.004, v_pl - 0.004, u1 + 0.004, V(92) + 0.004, 0.034, BLACK)
    _plate(P, u0, v_pl, u1, V(92), 0.03, skin, SERIF_NUM, 0.70, 0.06)
    P.text("TECHSPEED", 0.0, (V(92) + total) / 2 + 0.003, 0.018, WHITE, font=TS_FONT, shear=0, width_m=0.16)


def _pod_left_v2(P, pd, skin, v_at):
    """The left pod (u: front to rear, -real y; v round the section from the outer top corner, the outer face negative;
    514252952, sidepod-ballast-fuel.jpg, the user): every colour is on its top: a big red patch with rounded corners from
    just behind the front end to ahead of the fuel well, the Velopark logo at its rear end (its top towards the rear,
    reading across the pod), a gold pinstripe along the top's outer edge and two gold chevrons pointing forward at the
    front end. The outer face is black, with VELOPARK in orange and the yellow plate at the rear end. (A red band ran down
    the outer face to the rear: the real one has none.)"""
    uf, uw = -0.29, 0.125                                  # the front end, the well's front edge (u)
    P.rounded(uf + 0.07, 0.022, uw - 0.01, 0.158, 0.03, RED)
    _velopark(P, uw - 0.06, 0.092, 0.075, angle=-90)
    us = np.linspace(uf + 0.01, uw - 0.01, 40)
    P.band([(u, 0.008) for u in us], [(u, 0.013) for u in us], GOLD)
    for a in (uf + 0.012, uf + 0.038):                    # the chevrons across the top's front end, pointing forward
        vc = 0.09
        P.poly([(a, vc), (a + 0.02, vc + 0.055), (a + 0.032, vc + 0.055), (a + 0.012, vc),
                (a + 0.032, vc - 0.055), (a + 0.02, vc - 0.055)], GOLD)
    P.text("VELOPARK", 0.05, v_at(0.05, 0.17), 0.030, ORANGE, font=LOGO_FONT, shear=0.15, width_m=0.20)
    _plate(P, 0.19, v_at(-0.25, 0.12), 0.31, v_at(-0.25, 0.26), 0.02, skin, SERIF_NUM, 0.70, 0.06)


def _pod_right_v2(img, P, sc, pd, skin):
    """The right pod as one moulding (kart_model._pod_right; u real y, v round the section from the outer top corner):
    its outer face traced off the side photos (red band, pinstripe, the plate) with VELOPARK over it, and on its top
    (the paddock shots 514277469): a broad red stripe from the pod's front back to where the hood rises, the Velopark
    logo at its rear end, a gold pinstripe along its inner edge; the hood plain black."""
    secs = pd["secs"]
    yrs = [s_[0] for s_ in secs]

    def v_at(yr, z):                              # v on the outer face at height z (over the frame)
        s_ = secs[int(np.argmin(np.abs(np.array(yrs) - yr)))]
        return float(np.interp(z, s_[2], s_[1]))

    def v_top(yr):                                # v at the top's inner edge
        return float(np.interp(yr, yrs, [s_[3] for s_ in secs]))

    if pd["front"] < 0:
        _pod_left_v2(P, pd, skin, v_at)
        return
    # the outer face (the studio side shot 514414380 and the paddock one 514273209, laid on the model through their
    # fitted cameras): a black strip under the top edge; a red band from the round hole forward, orange at its rear end,
    # a gold pinstripe under it running down to the plate; the plate a slanted yellow card; ahead of it red down the
    # front end with a black stroke curving down inside the edge and an orange flame under it; VELOPARK in orange under
    # the pinstripe. (It was the photo trace itself, ragged and blotchy.)
    ys_ = np.array(yrs)

    def V(y, z):                                  # (real y, height) on the outer face -> v, between the sections
        k = int(np.clip(np.searchsorted(ys_, y), 1, len(ys_) - 1))
        a, b = secs[k - 1], secs[k]
        t = float(np.clip((y - a[0]) / ((b[0] - a[0]) or 1), 0, 1))
        return float(np.interp(z, a[2], a[1])) * (1 - t) + float(np.interp(z, b[2], b[1])) * t

    def yz(pts, smooth=0):
        out = [(y, V(y, z)) for y, z in pts]
        if smooth:                                # (the sections step round the hole: even the long edges out)
            vs = np.array([v for _, v in out])
            k = np.ones(2 * smooth + 1) / (2 * smooth + 1)
            vs = np.convolve(np.pad(vs, smooth, mode="edge"), k, mode="valid")
            out = [(y, float(v)) for (y, _), v in zip(out, vs)]
        return out

    rim = -0.013                                  # the black strip along the top edge (round the front end too)
    gold = lambda y: float(np.interp(y, [-0.17, -0.12, -0.04, 0.13], [0.352, 0.318, 0.256, 0.186]))   # noqa: E731
    yb_ = np.linspace(-0.165, 0.128, 48)
    lower = yz([(y, gold(y) + 0.007) for y in yb_], 4)
    yt = np.linspace(-0.165, 0.33, 60)
    upper = [(y, rim) for y in yt]
    tip = _curve(10, lambda t: (-0.165 - 0.012 * math.sin(t * math.pi), rim + (lower[0][1] - rim) * t))
    ahead = [(0.33, V(0.33, 0.09)), (0.24, V(0.24, 0.10)), (0.13, V(0.13, 0.10))]
    band = upper + ahead + lower[::-1] + tip[::-1]
    _grad_poly(P, band, (236, 72, 22), RED, -0.12, 0.16)
    P.band(yz([(y, gold(y)) for y in yb_], 4), yz([(y, gold(y) - 0.0045) for y in yb_], 4), GOLD)
    # an orange flame under the plate's front corner, a black slash through it
    P.poly(yz([(0.236, 0.104), (0.240, 0.136), (0.262, 0.150), (0.300, 0.140), (0.296, 0.104)]), ORANGE)
    P.poly(yz([(0.252, 0.104), (0.258, 0.148), (0.268, 0.149), (0.264, 0.104)]), BLACK)
    # the plate: a card leaning forward, over the band's lower edge, its left edge at the pinstripe's end
    plate = yz([(0.121, 0.229), (0.223, 0.221), (0.241, 0.125), (0.139, 0.125)])
    _rounded_quad(P, plate, 0.012, skin["plate"])
    cu, cv = sum(p[0] for p in plate) / 4, sum(p[1] for p in plate) / 4
    P.text(skin["number"], cu, cv, (plate[0][1] - plate[3][1]) * 1.05, skin["num"], font=SERIF_NUM, shear=0.12)
    # VELOPARK under the pinstripe, falling with it
    a_, b_ = (0.0, V(0.0, 0.200)), (0.118, V(0.118, 0.140))      # (clear of the fan housing's cut-out)
    P.text("VELOPARK", (a_[0] + b_[0]) / 2, (a_[1] + b_[1]) / 2, 0.028, ORANGE, font=LOGO_FONT, shear=0.15,
           width_m=0.135, angle=math.degrees(math.atan2(b_[1] - a_[1], b_[0] - a_[0])))
    # the top's stripe: from the front end back to beside the hood's front, over the outer band, its rear end round,
    # the Velopark logo in it there (its top to the rear), a gold pinstripe just inside its inner edge (514277469, 515935974)
    ya, yb = -0.165, 0.375
    w_ = lambda u: 0.085 + 0.015 * _smooth01((u - ya) / 0.25)                       # noqa: E731
    us = np.linspace(ya + 0.03, yb, 40)
    end = _curve(16, lambda t: (ya + 0.03 - 0.03 * math.sin(t * math.pi), 0.012 + w_(ya) * (1 - t)))
    inner = [(u, 0.012 + w_(u)) for u in us]
    P.poly([(u, 0.012) for u in us[::-1]] + end[::-1][:-1] + inner, RED)
    P.band([(u, v + 0.007) for u, v in inner], [(u, v + 0.011) for u, v in inner], GOLD)
    _velopark(P, ya + 0.050, 0.012 + w_(ya) / 2, 0.046, angle=90)


def _rounded_quad(P, pts, r, color):
    """A convex polygon (panel coordinates) with its corners rounded to r metres."""
    su, _ = P.scale()
    cx, cy = sum(p[0] for p in pts) / len(pts), sum(p[1] for p in pts) / len(pts)
    inset = []
    for u, v in pts:                                      # each corner pulled in by ~r towards the centre
        d = math.hypot(u - cx, v - cy)
        inset.append((u + (cx - u) * r * 1.4 / d, v + (cy - v) * r * 1.4 / d))
    q = [P.px(u, v) for u, v in inset]
    rp = r * su
    P.draw.polygon(q, fill=color)
    P.draw.line(q + [q[0]], fill=color, width=int(2 * rp), joint="curve")
    for x, y in q:
        P.draw.ellipse([x - rp, y - rp, x + rp, y + rp], fill=color)


def _smooth01(t):
    t = min(max(t, 0.0), 1.0)
    return t * t * (3 - 2 * t)


def _pods_fleet(img, sc, skin):
    for key in ("pod_L", "pod_R"):
        if key not in sc.panels:
            continue
        pd = sc.panels[key]
        P = Panel(img, ATLAS[key], pd["u"], pd["v"])
        P.fill(BLACK)
        if pd.get("kind") == "rental2":
            _pod_right_v2(img, P, sc, pd, skin)
            continue
        f = pd["front"]
        tops = pd["top"]
        y0, y1 = tops[0][0], tops[-1][0]                      # rear end, front end
        Uy = lambda y: f * y                                   # noqa: E731
        top = lambda y: float(np.interp(y, [t[0] for t in tops], [t[1] for t in tops]))  # noqa: E731
        # black along the top edge; under it a narrow flame band, red at the rear turning orange at the front, its lower
        # edge dropping a little towards the front, a gold pinstripe under it, and black below with VELOPARK in orange
        # (the studio side shot, 514252952, 515336126). The yellow plate low at the pod's front on the right, at its rear,
        # just ahead of the rear tyre, on the left. (The band was twice as tall and hid the lettering, with a pale tongue
        # and gold chevrons the real pods don't have, and the left plate was at the front.)
        P.poly([(Uy(y), z + 0.05) for y, z in tops] + [(Uy(y), z - 0.022) for y, z in reversed(tops)], BLACK)
        ys = np.linspace(y0, y1, 24)
        bottom = lambda y: float(np.interp(y, [b[0] for b in pd["bottom"]], [b[1] for b in pd["bottom"]]))  # noqa: E731
        lower = lambda y: max(top(y) - 0.075 - 0.02 * (y - y0) / (y1 - y0), bottom(y) + 0.10)          # noqa: E731
        band = [(Uy(y), top(y) - 0.022) for y in ys] + [(Uy(y), lower(y)) for y in ys[::-1]]
        _grad_poly(P, band, RED, ORANGE, Uy(y0), Uy(y1))
        P.band([(Uy(y), lower(y)) for y in ys], [(Uy(y), lower(y) - 0.007) for y in ys], GOLD)
        if f > 0:                                              # right: the plate at the front, the lettering behind it
            pa, pb, tv = 0.12, 0.27, 0.03
        else:                                                  # left: the plate at the rear, the lettering ahead of it
            pa, pb, tv = y0 + 0.03, y0 + 0.17, y0 + 0.30
        a, b = sorted((Uy(pa), Uy(pb)))
        plate = (a, 0.12, b, 0.26)
        _plate(P, *plate, 0.02, skin, SERIF_NUM, 0.70, 0.06)
        P.text("VELOPARK", Uy(tv), 0.17, 0.036, ORANGE, font=LOGO_FONT, shear=0.15, width_m=0.20)


def _rear_fleet_v2(img, sc, skin):
    pr = sc.panels["rear"]
    P = Panel(img, ATLAS["rear"], pr["u"], pr["v"])
    P.fill(BLACK)                                          # the rear cover is plain black plastic
    mk = pr["marks"]                                       # kart_model.REAR_ROWS
    # the recess in the middle of the face in its own shadow, darkest at the back (rear.jpg): a wedge from the
    # crease down to the exhaust, matching kart_model's pocket widths row by row, softened
    shade = Image.new("L", img.size, 0)
    sd = ImageDraw.Draw(shade)
    cen = min(pr["cols"], key=lambda c: abs(c[0]))[1]
    # the recess's trapezoid: wide at its top edge, the sides sloping in to the tunnel round the tips
    sd.polygon([P.px(-0.25, cen[10]), P.px(0.25, cen[10]), P.px(0.17, cen[12]), P.px(0.145, cen[13]),
                P.px(-0.145, cen[13]), P.px(-0.17, cen[12])], fill=210)
    # a vent slot either side of the plate, ~5.5 x 1.8 cm, just over the plate's bottom (rear.jpg zoomed: one slot each
    # side 14-20 cm out; there were two narrow ones 21-25 cm out)
    for sx in (-1, 1):
        c0 = min(pr["cols"], key=lambda c: abs(c[0] - sx * 0.178))[1]
        sd.rounded_rectangle([P.px(sx * 0.178 - 0.0275, c0[10] + 0.006), P.px(sx * 0.178 + 0.0275, c0[10] - 0.012)], 5,
                             fill=255)
    shade = shade.filter(ImageFilter.GaussianBlur(6))
    img.paste(Image.new("RGBA", img.size, (2, 2, 3, 255)), (0, 0), shade)
    P.text("WWW.TECHSPEEDKART.COM", 0.0, (mk["deck_front"] + mk["dish"]) / 2, 0.026, WHITE, font=TEXT_FONT, shear=0,
           width_m=0.42)
    for x in (-0.43, -0.34, 0.34, 0.43):                   # a plain red dot inboard, a Velopark roundel outboard
        # at their height on the face, 21 cm over the frame, 8 cm across (rear.jpg scaled by the rear tyres and the
        # plate, and the solved rear camera: centres at +-0.34 / +-0.43, level with the plate's bottom; at +-0.40 /
        # +-0.49 they sat ~6 cm too far out)
        cv = min(pr["cols"], key=lambda c: abs(c[0] - x))[1]
        cz = min(pr["colz"], key=lambda c: abs(c[0] - x))[1]
        k = list(range(8, 15))
        vc = float(np.interp(0.21, [cz[i] for i in k][::-1], [cv[i] for i in k][::-1]))
        _roundel(P, x, vc, 0.040, abs(x) > 0.39)
    # the number painted on the face over the exhaust (the user: not a plate), up the face and over the round as one
    # shape, v being the length along each section (kart_model.REAR_PLATE): a yellow shield with rounded top corners,
    # its sides tapering in over its lowest 5.5 cm to 13 cm across at the bottom, the number in black
    from kart_model import REAR_PLATE
    z0, H, pw = REAR_PLATE
    cv = min(pr["cols"], key=lambda c: abs(c[0]))[1]
    cz = min(pr["colz"], key=lambda c: abs(c[0]))[1]
    k = list(range(9, 15))
    vb = float(np.interp(z0, [cz[i] for i in k][::-1], [cv[i] for i in k][::-1]))
    rc = 0.025

    def width(t):
        if t < 0.055:
            return pw * (0.76 + 0.24 * t / 0.055)
        if t <= H - rc:
            return pw
        return pw - rc + math.sqrt(max(rc * rc - (t - (H - rc)) ** 2, 0.0))

    ts = np.linspace(0.0, H, 40)
    big = Image.new("L", (img.size[0] * 2, img.size[1] * 2), 0)
    ImageDraw.Draw(big).polygon([tuple(2 * c for c in P.px(width(t), vb + t)) for t in ts] +
                                [tuple(2 * c for c in P.px(-width(t), vb + t)) for t in ts[::-1]], fill=255)
    sh = big.resize(img.size, Image.LANCZOS)
    img.paste(Image.new("RGBA", img.size, tuple(skin["plate"]) + (255,)), (0, 0), sh)
    # the number's figures ~3/4 of the shield's height, narrowed to fit two digits across it (Panel.text sizes the
    # font, whose figures are only ~57 % of it: the number came out half as tall as meant)
    f = ImageFont.truetype(SERIF_NUM, 200)
    l_, t_, r_, b_ = f.getbbox(skin["number"])
    fig = (b_ - t_) / 200.0
    g = min(H * 0.74, 0.125 / ((r_ - l_) / (b_ - t_)))
    P.text(skin["number"], 0.0, vb + H * 0.47, g / fig, skin["num"], font=SERIF_NUM, shear=0.08)


def _pod_top_fleet(out_path):
    """The v2 pods' top (u front->rear, v inner->outer): black, a long red decal with the Velopark logo and a
    gold pinstripe (sidepod-ballast-fuel.jpg)."""
    w, h = 1024, 128
    img = Image.new("RGBA", (w, h), BLACK + (255,))
    d = ImageDraw.Draw(img)
    d.rounded_rectangle([60, 18, w - 120, h - 30], 22, fill=RED)
    d.line([(40, h - 16), (w - 60, h - 16)], fill=GOLD, width=3)
    _velopark_px(img, w * 0.62, h * 0.46, 92, 1.6)
    img.convert("RGB").save(out_path)


SKINS["rental"] = _fleet("v2")
SKINS["rental_v1"] = _fleet("v1")


def _tyre_layers(used):
    """The tyre texture's layers on a 4096 x 1024 canvas (u round the tyre, v across it: kart_model.TYRE_V_*, the
    image's top row v = 1, the outer bead): albedo (sRGB 0-255), height (mm, the moulded relief) and roughness."""
    W, H = 4096, 1024
    rng = np.random.default_rng(1)
    vs = 1 - (np.arange(H) + 0.5) / H                     # v of each row
    row = lambda v: int(round((1 - v) * H))                                         # noqa: E731
    mirror = np.minimum(vs, 1 - vs)                       # distance in v from the nearer bead: both sides alike

    def band(v0, v1, soft=0.004):                          # 1 between v0 and v1 (on both sides), soft edges
        return np.clip(np.minimum(mirror - v0, v1 - mirror) / soft + 0.5, 0, 1)[:, None] * np.ones((1, W))

    def ridge(v, half, soft=0.0015):                       # a rounded ring at v (both sides)
        d = np.abs(mirror - v)
        return (np.clip(1 - (d / (half + soft)) ** 2, 0, 1))[:, None] * np.ones((1, W))

    def lowfreq(scale, amp, seed):                         # soft mottling
        r = np.random.default_rng(seed).normal(0, 1, (max(2, H // scale), max(2, W // scale)))
        im = Image.fromarray(((r * 40) + 128).clip(0, 255).astype(np.uint8)).resize((W, H), Image.BICUBIC)
        return (np.asarray(im, float) - 128) / 40 * amp

    tread = band(TYRE_V_TREAD, 0.51, 0.03)                 # 1 on the tread, fading over the shoulders
    shoulder = band(TYRE_V_SHOULDER, TYRE_V_TREAD, 0.02) * (1 - tread)
    wall = band(TYRE_V_SIDEWALL, TYRE_V_SHOULDER, 0.01)
    # albedo: one rubber, the sidewalls a touch cooler and lighter than the tread; mottled, a little grey-brown
    # dust down by the rim
    base = 25.0 + lowfreq(64, 1.6, 2) + rng.normal(0, 1.2, (H, W))
    rgb = np.stack([base, base, base], -1)
    rgb += (wall * 2.5)[..., None] * np.array([0.9, 1.0, 1.15])
    dust = (np.clip(1 - (mirror - TYRE_V_RIM) / (TYRE_V_SIDEWALL + 0.05 - TYRE_V_RIM), 0, 1) * (mirror > 0.02))[:, None]
    rgb += (dust * (4 + lowfreq(32, 2.5, 4)))[..., None] * np.array([1.15, 1.0, 0.8])
    # roughness: satin sidewalls (fresh moulding), a matte tread, the shoulders between
    rough = 0.52 + 0.30 * tread + 0.14 * shoulder + lowfreq(48, 0.03, 6)
    height = np.zeros((H, W))
    if used:
        # raced: the rubber stays black (only a tyre left on the shelf goes grey; the user, after a grey used tyre in
        # game). Close up, a raced slick's tread is worn to an open, granular surface (a KZ's rear tyre on the grid
        # at Velopark, from the user's onboard video): scrubbed matte, a shade lighter, an even grain of rubber
        # beads ~0.5-1 mm (+-6% in tone) with darker pits between them over ~6% of it, faint streaks along the tyre
        # where it slid, grit and dry grass picked up in pale specks; and marbles, pellets of picked-up rubber,
        # black and tacky, mostly at the tread's edges and over the shoulders. No graining ridges
        scrub = tread + 0.4 * shoulder
        streaks = np.repeat(rng.normal(0, 1.0, (H, 1)), W, 1) + lowfreq(16, 0.8, 7)
        rgb += (scrub * (3.0 + 0.5 * streaks))[..., None]
        rough += 0.06 * scrub
        beads = lowfreq(3, 1.0, 8)                                          # ~0.6 mm (a texel here is ~0.2 mm)
        pits = np.clip((lowfreq(5, 1.0, 9) - 1.55) / 0.4, 0, 1) * scrub     # ~6% of the tread
        rgb *= (1 + 0.07 * beads * scrub - 0.35 * pits)[..., None]
        height += 0.04 * beads * scrub - 0.08 * pits
        rough += 0.04 * pits
        edges = np.exp(-((mirror - TYRE_V_TREAD) / 0.035) ** 2)[:, None] * np.ones((1, W))
        where = 0.0007 * (0.12 * tread + edges + 0.5 * shoulder)
        cy, cx = np.nonzero(rng.random((H, W)) < where)
        marble = Image.new("L", (W, H), 0)          # each lump a few overlapping blobs, mostly small, its own shade
        md = ImageDraw.Draw(marble)
        for y, x, r in zip(cy, cx, 1.2 + rng.gamma(2.0, 0.9, len(cy))):
            shade = int(rng.uniform(150, 255))
            for _ in range(rng.integers(1, 4)):
                bx, by = x + rng.normal(0, r * 0.6), y + rng.normal(0, r * 0.4)
                rx, ry = r * rng.uniform(0.6, 1.4), r * rng.uniform(0.5, 1.0)
                for dx in (-W, 0, W):                                       # wrap round the seam
                    if -rx < bx + dx < W + rx:
                        md.ellipse([bx + dx - rx, by - ry, bx + dx + rx, by + ry], fill=shade)
        mb = np.asarray(marble.filter(ImageFilter.GaussianBlur(0.8)), float) / 255
        lit = np.clip(np.roll(mb, 2, 0) - mb, 0, 1)                         # a lighter rim on their top side
        rgb = rgb * (1 - mb[..., None]) + 13.0 * mb[..., None] + (lit * 7.0)[..., None]
        rough = rough * (1 - mb) + 0.55 * mb
        # grit and dry grass stuck in the tread: small pale specks, a few longer slivers, sparse
        grit = Image.new("RGBA", (W, H), (0, 0, 0, 0))
        gd = ImageDraw.Draw(grit)
        cy, cx = np.nonzero(rng.random((H, W)) < 0.00012 * (tread + 0.3 * shoulder))
        tones = ((112, 108, 100), (132, 126, 114), (92, 90, 86), (122, 118, 100))    # dust grey, sand, straw
        for y, x in zip(cy, cx):
            rx, ry = rng.uniform(1.5, 6.0), rng.uniform(0.8, 2.0)    # flakes, smeared round the tyre
            c = tones[rng.integers(len(tones))]
            for dx in (-W, 0, W):
                if -rx < x + dx < W + rx:
                    gd.ellipse([x + dx - rx, y - ry, x + dx + rx, y + ry], fill=c + (int(rng.uniform(140, 210)),))
        ga = np.asarray(grit.filter(ImageFilter.GaussianBlur(0.6)), float)
        a = ga[..., 3:] / 255
        rgb = rgb * (1 - a) + ga[..., :3] * a
        rough = rough * (1 - a[..., 0]) + 0.85 * a[..., 0]
    else:
        # new: one thin red line on the tread, a little to the inner side, and the mould's skin a touch glossier
        y = row(TYRE_LINE_V)
        rgb[y - 4:y + 4] = (150, 22, 20)
        rough -= 0.10 * tread
    # the grain along the tread (it rolls one way), as fine streaks in the shine and a faint relief
    grain = np.repeat(rng.normal(0, 1, (H, 1)), W, 1) * 0.5 + rng.normal(0, 1, (H, W)) * 0.5
    rough += 0.05 * grain * tread
    height += 0.01 * grain * tread
    # the moulding: a rim line ridge round each sidewall by the flange, fine rings under it, the mould's parting
    # line round the middle of the sidewall
    rim_line = ridge(TYRE_V_RIM + 0.028, 0.0045)
    height += 0.55 * rim_line
    rough += 0.06 * rim_line
    rings = band(TYRE_V_RIM + 0.004, TYRE_V_RIM + 0.022, 0.002)
    height += 0.05 * rings * np.sin(vs * 2 * np.pi * 220)[:, None]
    height += 0.12 * ridge(1 - 0.835, 0.0012)               # parting line (v 0.835 / 0.165)
    # raised lettering and marks, drawn into masks (the outer sidewall's upside down: the text's top points out of
    # the tyre, towards the shoulder, down the image; the inner sidewall's upright, which reads right from inside)
    relief = Image.new("L", (W, H), 0)          # raised moulding
    hole = Image.new("L", (W, H), 0)            # recessed (wear indicators)
    decal = Image.new("RGBA", (W, H), (0, 0, 0, 0))   # printed badges and labels
    rd, hd = ImageDraw.Draw(relief), ImageDraw.Draw(hole)

    def text(s, font, px, u, v, outer_side, spacing=0):
        f = ImageFont.truetype(font, px)
        _x0, y0, _x1, y1 = f.getbbox(s)
        tw = int(f.getlength(s) + spacing * (len(s) - 1))
        lab = Image.new("L", (tw + 8, y1 - y0 + 8), 0)
        ld = ImageDraw.Draw(lab)
        x = 4.0
        for ch in s:
            ld.text((x, 4 - y0), ch, font=f, fill=255)
            x += f.getlength(ch) + spacing
        if outer_side:
            lab = lab.rotate(180)
        cx, cy = int(u * W), row(v)
        for dx in (-W, 0, W):                   # wrap round the seam
            relief.paste(255, (cx - lab.width // 2 + dx, cy - lab.height // 2), lab)

    for k in range(2):
        o = k * 0.5
        # outer sidewall: the brand moulded big, the compound and TUBELESS, a rotation arrow
        text("MG  KART TYRES", LOGO_FONT, 54, 0.02 + o, 0.800, True, spacing=6)
        text("SH  COMPOUND", TEXT_FONT, 30, 0.13 + o, 0.865, True, spacing=4)
        text("TUBELESS", TEXT_FONT, 34, 0.40 + o, 0.800, True, spacing=6)
        text("ROTATION", TEXT_FONT, 24, 0.43 + o, 0.865, True, spacing=3)
        ax, ay = int((0.465 + o) * W), row(0.865)
        rd.polygon([(ax - 46, ay - 4), (ax - 10, ay - 4), (ax - 10, ay - 12), (ax, ay), (ax - 10, ay + 12),
                    (ax - 10, ay + 4), (ax - 46, ay + 4)], fill=255)
        # inner sidewall: smaller moulding
        text("MG", LOGO_FONT, 40, 0.10 + o, 0.20, False, spacing=4)
        text("TUBELESS  SH", TEXT_FONT, 26, 0.30 + o, 0.20, False, spacing=4)
        text("MOUNT THIS SIDE IN", TEXT_FONT, 20, 0.30 + o, 0.14, False, spacing=3)
    # wear indicator holes along both shoulders, a moulded triangle beside every fourth on the outside
    for k in range(64):
        x = (k + 0.5) / 64 * W
        for v in (1 - TYRE_V_SHOULDER - 0.035, TYRE_V_SHOULDER + 0.035):
            hd.ellipse([x - 5, row(v) - 5, x + 5, row(v) + 5], fill=255)
        if k % 4 == 0:
            y = row(1 - TYRE_V_SHOULDER + 0.012)
            rd.polygon([(x - 14, y + 11), (x + 14, y + 11), (x, y - 13)], outline=255, width=3)
    # the printed MG badges near the shoulder and a barcode label down by the rim
    badge_h = row(0.770) - row(0.835)
    dd = ImageDraw.Draw(decal)
    for u in (0.25, 0.75):
        bw, bh = int(badge_h * 2.2), badge_h
        lab = Image.new("RGBA", (bw, bh), (0, 0, 0, 0))
        ld = ImageDraw.Draw(lab)
        cream = (236, 226, 204) if not used else (190, 182, 166)
        ld.rounded_rectangle([0, 0, bw - 1, bh - 1], bh // 2, fill=cream + (255,))
        f = ImageFont.truetype(LOGO_FONT, int(bh * 0.74))
        ld.text((bw / 2, bh / 2), "MG", font=f, fill=(196, 28, 30, 255), anchor="mm")
        lab = lab.transform(lab.size, Image.AFFINE, (1, -0.25, 0.25 * bh / 2, 0, 1, 0), resample=Image.BICUBIC)
        lab = lab.rotate(180)
        decal.paste(lab, (int(u * W - bw / 2), row(0.835)), lab)
        bx = int((u + 0.06) * W)
        y0, y1 = row(0.900), row(0.872)
        dd.rectangle([bx, y0, bx + 60, y1], fill=(222, 222, 216, 255))
        for i in range(14):
            if (i * 7) % 3:
                dd.line([(bx + 6 + i * 3.6, y0 + 5), (bx + 6 + i * 3.6, y1 - 6)], fill=(30, 30, 30, 255), width=2)
    rel = np.asarray(relief.filter(ImageFilter.GaussianBlur(1.2)), float) / 255
    hol = np.asarray(hole.filter(ImageFilter.GaussianBlur(1.5)), float) / 255
    dec = np.asarray(decal, float)
    da = dec[..., 3:] / 255
    height += 0.6 * rel - 0.9 * hol + 0.05 * da[..., 0]
    rgb += (rel * 6.0)[..., None]                    # the raised letters' tops matte, so a little lighter
    rgb -= (hol * 10.0)[..., None]
    if used:
        rgb += (rel * 4.0)[..., None]                # dust caught on them
    rgb = rgb * (1 - da) + dec[..., :3] * da
    rough += 0.18 * rel + 0.3 * hol
    rough = rough * (1 - da[..., 0]) + 0.36 * da[..., 0]     # the badges' print a satin
    return rgb, height, np.clip(rough, 0.05, 1.0)


def tyre(out_path, used=False, maps=False):
    """Kart slick (the rentals' MG tyres: steering-pedals-front-axle.jpg, side-right.jpg). u runs once round the
    tyre, v across it from the inner bead (0) over the tread to the outer bead (1), the rows kart_model.TYRE_V_*
    (the same on the front and rear tyres). Black rubber with moulded relief: raised lettering, a rim line ridge
    and fine rings by the rim, the parting line round the sidewall, wear indicator holes on the shoulders; two
    cream MG badges printed near the outer shoulder and a barcode label by the rim. Satin sidewalls, a matte tread.
    New tyres carry one thin red line on the tread, slightly to the inner side; used tyres have none, and a black
    tread scrubbed matte, grained and marbled, with its own roughness beside it (<name>_rough.png). With maps, the
    surface maps beside it (_surface_maps: tyre_rough.png, tyre_nrm.png, tyre_maps.png; the normals shared by the new
    and used tyres)."""
    rgb, height, rough = _tyre_layers(used)
    im = Image.fromarray(np.clip(rgb, 0, 255).astype(np.uint8)).resize((2048, 512), Image.LANCZOS)
    im.save(out_path)
    if used:            # its own shine, grained and marbled (the colour textures' alpha in AC: export_ac.tyre_colour)
        rm = Image.fromarray(np.clip(rough * 255, 0, 255).astype(np.uint8)).resize((2048, 1024), Image.BOX)
        rm.save(out_path[:-4] + "_rough.png")
    if maps:
        hm = np.asarray(Image.fromarray(height.astype(np.float32)).resize((2048, 1024), Image.BOX), float)
        rm = np.asarray(Image.fromarray(rough.astype(np.float32)).resize((2048, 1024), Image.BOX), float)
        # the relief in mm, a texel ~0.39 mm round the tyre and ~0.22 mm across the sidewall
        _surface_maps(out_path, hm, rm, (1 / 0.39, 1 / 0.22))


def carbon(out_path):
    n = 512
    y, x = np.mgrid[0:n, 0:n]
    cell = 32
    cx, cy = (x // cell) % 2, (y // cell) % 2
    phase = np.where(cx ^ cy, np.sin((x % cell) / cell * np.pi), np.sin((y % cell) / cell * np.pi))
    v = 18 + 26 * phase
    Image.fromarray(np.stack([v, v, v * 1.05], -1).clip(0, 255).astype(np.uint8)).save(out_path)


GRIP_DIMPLE_TILE = 0.027        # metres one tile of grip_dimple.png covers (16 dimples across: ~1.7 mm pitch)
GRIP_CARBON_TILE = 0.032        # metres one tile of grip_carbon.png covers (12 diagonal cells: ~1.9 mm blocks)


def _surface_maps(out_path, height, rough, strength):
    """Next to a tileable texture (out_path), its surface maps from a height field (any units) and a roughness field
    (0 mirror .. 1 matte), both wrapping: <name>_rough.png (roughness, grey), <name>_nrm.png (tangent-space normals,
    +x right, +y up the image, DirectX green) and <name>_maps.png (Assetto Corsa's txMaps: specular, gloss and
    reflection, each 1 - roughness, the reflection weaker)."""
    root = out_path[:-4]
    sx, sy = strength if isinstance(strength, tuple) else (strength, strength)    # (across, up the image)
    gx = (np.roll(height, -1, 1) - np.roll(height, 1, 1)) * 0.5 * sx
    gy = (np.roll(height, -1, 0) - np.roll(height, 1, 0)) * 0.5 * sy
    nz = 1.0 / np.sqrt(1 + gx ** 2 + gy ** 2)
    nrm = np.stack([0.5 - 0.5 * gx * nz, 0.5 + 0.5 * gy * nz, 0.5 + 0.5 * nz], -1)
    Image.fromarray((nrm * 255).clip(0, 255).astype(np.uint8)).save(root + "_nrm.png")
    r = np.clip(rough, 0, 1)
    Image.fromarray((r * 255).astype(np.uint8)).save(root + "_rough.png")
    sh = 1 - r
    Image.fromarray((np.stack([sh, sh, sh * 0.5], -1) * 255).astype(np.uint8)).save(root + "_maps.png")


def grip_dimple(out_path):
    """The steering wheel's pebbled rubber grip (515417588): a dark grey skin covered in small round dimples on a
    staggered grid, each shaded as a hollow lit from above (a dark upper half, a light rim along its lower edge);
    the skin a soft satin, the dimples matte (the user: the spec was the same all over). Tileable;
    GRIP_DIMPLE_TILE metres a tile. Writes its surface maps beside it (_surface_maps)."""
    n, cols, rows = 256, 16, 18
    y, x = np.mgrid[0:n, 0:n].astype(float)
    py, px = n / rows, n / cols
    val = np.full((n, n), 26.0)                # (darker: at 40 the grips read light grey in game)
    height = np.zeros((n, n))
    pit = np.zeros((n, n))
    for dy in (-1, 0, 1):                      # the nearest dimple centre, on a staggered grid that wraps
        for dx in (-1, 0, 1):
            r = np.floor(y / py) + dy
            off = (r % 2) * px / 2
            c = np.floor((x - off) / px) + dx
            cy, cx = (r + 0.5) * py, (c + 0.5) * px + off
            ey, ex = y - cy, x - cx
            d = np.hypot(ex, ey) / (px * 0.36)
            inside = d < 1
            shade = np.where(inside, -11 * (1 - d ** 2) - 7 * (-ey / (px * 0.36)) * (1 - d ** 2), 0)
            rim = np.where((d >= 1) & (d < 1.35), 6 * np.clip(ey / (px * 0.5), 0, 1) * (1.35 - d) / 0.35, 0)
            val += shade + rim
            height -= np.where(inside, np.sqrt(np.clip(1 - d ** 2, 0, 1)), 0)
            pit = np.maximum(pit, np.where(inside, 1 - d ** 2, 0))
    val += np.random.default_rng(3).normal(0, 1.5, (n, n))
    v = val.clip(0, 255).astype(np.uint8)
    Image.fromarray(np.stack([v, v, v], -1)).filter(ImageFilter.GaussianBlur(0.6)).save(out_path)
    hb = np.array(Image.fromarray(((height + 1) * 120).astype(np.uint8)).filter(ImageFilter.GaussianBlur(0.8)), float)
    _surface_maps(out_path, hb / 120, 0.55 + 0.40 * pit, 1.5)


def grip_carbon(out_path):
    """Matte carbon fibre, 2x2 twill laid at 45 degrees to the rim (the steering wheel's top and bottom grips, 515417588;
    the user): short blocks in diagonal steps, the tows one way catching the light more than the others, dark seams
    between them. Each float is shaded as two short blocks (one long block each read too long). The tows one way
    shinier than the other, the seams matte (the user: the spec was the same all over). Tileable (the diagonal cells
    divide the tile exactly); GRIP_CARBON_TILE metres a tile. Writes its surface maps beside it (_surface_maps). (It
    was laid square to the rim.)"""
    n = 512
    t = n / 12.0                                # cell size along the diagonals: 12 cells per tile, a multiple of 4
    y, x = np.mgrid[0:n, 0:n].astype(float)
    a_, b_ = (x + y) / t, (x - y) / t           # coordinates along the two diagonals, in cells
    i, j = np.floor(a_), np.floor(b_)
    fa, fb = a_ - i, b_ - j
    along = ((i + j) % 4) < 2                   # 2x2 twill: the tow on top alternates every two cells, stepping
    across_tow = np.where(along, fb, fa)        # position across the tow on top
    length = np.where(along, fa, fb)            # position along it within the cell
    body = np.sin(np.pi * across_tow) ** 0.5
    dip = 1 - np.sin(np.pi * length) ** 0.3
    val = np.where(along, 19 + 17 * body, 14 + 9 * body)   # (darker: it was 30 + 26 / 22 + 14, light grey in game)
    val -= 7 * dip
    val += np.random.default_rng(5).normal(0, 1.2, (n, n))
    v = val.clip(0, 255).astype(np.uint8)
    Image.fromarray(np.stack([v, v, (v * 1.04).clip(0, 255).astype(np.uint8)], -1)).filter(
        ImageFilter.GaussianBlur(0.7)).save(out_path)
    height = body - 0.6 * dip
    rough = np.where(along, 0.32, 0.50) + 0.45 * (1 - body) + 0.3 * dip
    _surface_maps(out_path, height, rough, 0.08)            # nearly flat: the weave shows in its shine (1.2 read as scales)


def radiator(out_path):
    n = 256
    img = np.full((n, n, 3), 150, np.uint8)
    img[:, ::4] = 95
    img[::24] = 70
    Image.fromarray(img).save(out_path)


def shroud(out_path):
    img = Image.new("RGBA", (512, 256), (190, 18, 22, 255))
    _centred(img, brand.fit(lambda h: brand.wordmark(h, (245, 245, 245)), 360, 40), 256, 128)
    img.convert("RGB").save(out_path)


def _centred(img, mark, cx, cy):
    img.alpha_composite(mark, (int(round(cx - mark.width / 2)), int(round(cy - mark.height / 2))))


def badge(out_path):
    """The steering wheel's hub: Techspeed's red T over TECHSPEED in red, on black."""
    img = Image.new("RGBA", (256, 170), (10, 10, 10, 255))
    _centred(img, brand.t_logo(96, brand.T_RED, margin=0.08), 128, 62)
    _centred(img, brand.fit(lambda h: brand.wordmark(h, (230, 30, 30)), 220, 22), 128, 136)
    img.convert("RGB").save(out_path)


def pedal_plate(out_path):
    """The rental's pedal plates: TECH in the wordmark's face, white on black."""
    img = Image.new("RGBA", (256, 256), (14, 14, 16, 255))
    _centred(img, brand.fit(lambda h: brand.text("TECH", h, (235, 235, 235)), 200, 80), 128, 128)
    img.convert("RGB").save(out_path)


def pod_stripe(out_path):
    """The rental v2 pods' tops (u front->rear, v inner->outer): see _pod_top_fleet."""
    _pod_top_fleet(out_path)


def recoil_cover(out_path):
    """Red recoil starter cover seen face on: radial slots in two rings, black centre badge."""
    n = 512
    img = Image.new("RGB", (n, n), (185, 16, 20))
    d = ImageDraw.Draw(img)
    c = n / 2
    for _ring, (r0, r1, count, wdeg) in enumerate(((0.30, 0.44, 36, 4.0), (0.18, 0.28, 24, 5.0))):
        for k in range(count):
            a = 2 * math.pi * k / count
            da = math.radians(wdeg) / 2
            pts = [(c + n * r0 * math.cos(a - da), c + n * r0 * math.sin(a - da)),
                   (c + n * r1 * math.cos(a - da * 0.6), c + n * r1 * math.sin(a - da * 0.6)),
                   (c + n * r1 * math.cos(a + da * 0.6), c + n * r1 * math.sin(a + da * 0.6)),
                   (c + n * r0 * math.cos(a + da), c + n * r0 * math.sin(a + da))]
            d.polygon(pts, fill=(25, 12, 12))
    d.ellipse([c - n * 0.13, c - n * 0.13, c + n * 0.13, c + n * 0.13], fill=(18, 18, 18))
    img.save(out_path)


def tread_plate(out_path, size=1024, lugs=8):
    """Aluminium tread ("diamond") plate, tileable (the onboard frames of the rental's floor): brushed silver
    with raised lugs on a square grid, alternate ones turned 90 degrees, each lit from the top left with a
    shadow on its lower right. One tile is kart_model.TREAD_TILE across."""
    import numpy as np
    rng = np.random.default_rng(7)
    base = 168 + rng.normal(0, 6, (size, 1)) + rng.normal(0, 3, (size, size))       # brushed along u
    base = np.clip(base, 0, 255)
    img = Image.fromarray(np.dstack([base, base + 2, base + 5]).clip(0, 255).astype("uint8"), "RGB")
    img = img.filter(ImageFilter.GaussianBlur(0.6))
    d = ImageDraw.Draw(img)
    pitch = size / lugs
    half, w = pitch * 0.34, max(4, int(pitch * 0.17))

    def lug(cx, cy, ang, off, col, width):
        dx, dy = math.cos(ang) * half, math.sin(ang) * half
        for ox in (-size, 0, size):                      # wrap round the tile's edges
            for oy in (-size, 0, size):
                a = (cx - dx + off + ox, cy - dy + off + oy)
                b = (cx + dx + off + ox, cy + dy + off + oy)
                d.line([a, b], fill=col, width=width)
                for q in (a, b):
                    d.ellipse([q[0] - width / 2, q[1] - width / 2, q[0] + width / 2, q[1] + width / 2], fill=col)

    for i in range(lugs):
        for j in range(lugs):
            cx, cy = (i + 0.5) * pitch, (j + 0.5) * pitch
            ang = math.radians(45 if (i + j) % 2 == 0 else -45)
            lug(cx, cy, ang, 3, (96, 98, 102), w)          # shadow, lower right
            lug(cx, cy, ang, -1.5, (232, 234, 238), w)     # lit edge, upper left
            lug(cx, cy, ang, 0, (196, 198, 202), w - 3)    # lug top
    img.save(out_path)


def skins_dir(variant):
    """Where a build's liveries are painted: build/skins/<variant>/<skin>/ (body_livery.png, the worn liveries'
    tyre.png, the preview.jpg). They are not kept in the source: tools/paint_skins.py paints them from SKINS on
    every build, only the ones the build carries (cars.built_skins)."""
    return os.path.join(ROOT, "build", "skins", variant)


def paint_skins(sc, names, out_dir):
    """Paint the named skins of sc's variant into out_dir/<skin>/. Returns {skin_name: livery path}."""
    every = skins_for(sc.variant)
    skins = {}
    for name in names:
        skin = every[name]
        skin_dir = os.path.join(out_dir, name)
        os.makedirs(skin_dir, exist_ok=True)
        path = os.path.join(skin_dir, "body_livery.png")
        livery(sc, skin, path)
        if skin.get("worn"):                        # these liveries come on worn tyres
            tyre(os.path.join(skin_dir, "tyre.png"), used=True)
        skins[name] = path
    return skins


def generate(sc, out_dir):
    """Write the source textures of one variant; body_livery.png is the fleet's first livery, the one the .blend
    shows (the build paints the others, see skins_dir)."""
    os.makedirs(out_dir, exist_ok=True)
    tyre(os.path.join(out_dir, "tyre.png"), maps=True)
    tyre(os.path.join(out_dir, "tyre_used.png"), used=True)
    carbon(os.path.join(out_dir, "carbon.png"))
    grip_dimple(os.path.join(out_dir, "grip_dimple.png"))
    grip_carbon(os.path.join(out_dir, "grip_carbon.png"))
    radiator(os.path.join(out_dir, "radiator.png"))
    shroud(os.path.join(out_dir, "radiator_shroud.png"))
    badge(os.path.join(out_dir, "logo_badge.png"))
    pedal_plate(os.path.join(out_dir, "pedal_plate.png"))
    pod_stripe(os.path.join(out_dir, "pod_stripe.png"))
    recoil_cover(os.path.join(out_dir, "recoil_cover.png"))
    tread_plate(os.path.join(out_dir, "tread_plate.png"))
    first = sorted(skins_for(sc.variant))[0]
    livery(sc, skins_for(sc.variant)[first], os.path.join(out_dir, "body_livery.png"))
