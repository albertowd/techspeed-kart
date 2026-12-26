"""Procedural textures: livery atlas per skin, tyre, carbon, radiator, badges.

UV convention: OpenGL (v = 0 at the bottom of the image). The kn5 exporter
flips v for DirectX.
"""
import math
import os
import shutil

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont

import techspeed_brand as brand
from kart_model import ATLAS, TAPE_SIZE, TYRE_V_RIM, TYRE_V_SHOULDER, TYRE_V_SIDEWALL, TYRE_V_TREAD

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
        self.paint(pts, color)

    def paint(self, pts, color):
        """Fill the outline pts, its edges smooth (drawn four times as large); color: a colour, or an image of the
        whole atlas to show through it."""
        k = 4
        q = np.array([self.px(u, v) for u, v in pts])
        x0, y0 = np.maximum(np.floor(q.min(0)).astype(int) - 1, 0)
        x1, y1 = np.minimum(np.ceil(q.max(0)).astype(int) + 2, self.img.size)
        if x1 <= x0 or y1 <= y0:
            return
        mask = Image.new("L", (int(x1 - x0) * k, int(y1 - y0) * k), 0)
        ImageDraw.Draw(mask).polygon([tuple(c) for c in ((q - (x0, y0) + 0.5) * k - 0.5).tolist()], fill=255)
        box = (int(x0), int(y0), int(x1), int(y1))
        fill = color.crop(box) if isinstance(color, Image.Image) else tuple(color)[:3] + (255,)
        self.img.paste(fill, box, mask.resize((box[2] - box[0], box[3] - box[1]), Image.BOX))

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


def _fleet_liveries(sc, skins):
    """Paint liveries of one rental fleet, {file: skin}: they differ only in the number, so everything else is painted
    once, and each kart's number goes onto a copy of it (_number)."""
    if not skins:
        return
    skin = dict(next(iter(skins.values())), numbers=[])
    v1 = skin["style"] == "v1"
    img = Image.new("RGBA", (SIZE, SIZE), BLACK + (255,))
    _nose_fleet(img, sc, v1)
    _panel_fleet(img, sc, skin, v1)
    if v1:
        _pods_fleet_v1(img, sc)
        _rear(img, sc, skin)                      # the v1's own cover (onboard frames)
    else:
        _pods_fleet(img, sc)
        _rear_fleet_v2(img, sc)
    _tape(img, skin)
    blank = img.copy()
    for path, kart in skins.items():
        img.paste(blank)                          # (the numbers' panels draw on this very image)
        for write in skin["numbers"]:
            write(kart["number"])
        img.filter(ImageFilter.GaussianBlur(0.6)).convert("RGB").save(path)


NUMBER_MARGIN = 0.07      # the yellow left round the widest number, a share of the card's shorter side


def _number(P, skin, u, v, width, height, font, shear):
    """The kart's number on a fleet's livery, centred at (u, v) on a card width x height metres, written by
    _fleet_liveries. Every kart's is the same size: the largest at which every number of the fleet fits the card with
    NUMBER_MARGIN round it. Nothing may be painted over it."""
    f = _truetype(font, 400)
    boxes = [f.getbbox(_written(n, skin["style"])) for n in range(1, FLEET_SIZE + 1)]
    margin = 2 * NUMBER_MARGIN * min(width, height)
    size = 400 * min((width - margin) / max(r - l + shear * (b - t) for l, t, r, b in boxes),
                     (height - margin) / max(b - t for _, t, _, b in boxes))
    skin["numbers"].append(lambda number: P.text(number, u, v, size, skin["num"], font=font, shear=shear))


def livery(sc, skin, out_path):
    if skin.get("style"):                         # the rental fleets
        _fleet_liveries(sc, {out_path: skin})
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
# changes. v2 (steel protector): the livery every Techspeed kart has now, at any track (the user's onboard video,
# 2026-12-19; the nose and the front panel's stripes, the same as before, from the studio shots front.jpg and
# front-panel-nose.jpg): gloss black (the bluish sheen in the photos is the sky reflected) with red bands, gold hooks,
# TECHSPEED in white and one lemon card, on the front. v1 (rubber band, protector-v1-top.jpg,
# protector-v1-side-3q.jpg): gloss black with red and gold, a condensed number.
FLEET_SIZE = 36
WORN_EVERY = 3            # every third kart (3, 6, 9...) runs worn tyres, in both games
BLACK = (16, 16, 18)
RED = (222, 34, 26)
ORANGE = (246, 122, 30)
GOLD = (214, 164, 70)
YELLOW = (244, 194, 64)    # the hooks on the v2's nose and front panel
LEMON = (255, 236, 0)
WHITE = (245, 245, 245)


def _font(name, fallback):
    path = os.path.join(FONT_DIR, name)
    return path if os.path.exists(path) else fallback


NARROW_NUM = _font("ARIALNB.TTF", NUM_FONT)        # the v1's: tall and condensed


PEN = _font("segoeprb.ttf", TEXT_FONT)              # handwriting, on the timing sensor's tape


def _written(n, style):
    """A kart's number as its livery has it: always two figures on the v2 (01), as in the video."""
    return "%02d" % n if style == "v2" else str(n)


def _fleet(style):
    return {"%02d_techspeed" % n: dict(number=_written(n, style), style=style, worn=n % WORN_EVERY == 0, plate=LEMON,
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
    t = np.clip((np.arange(P.img.size[0]) - x0) / ((x1 - x0) or 1), 0, 1)
    row = np.array([_mix(c0, c1, k) + (255,) for k in t], np.uint8)
    P.paint(pts, Image.fromarray(np.repeat(row[None], P.img.size[1], 0), "RGBA"))


def _curve(n, f):
    return [f(i / n) for i in range(n + 1)]


def _badge(P, u, v, r):
    """The round red badge on the rear cover: a white ring, and a white Y with its dot."""
    def ring(k):
        return [(u + k * r * math.cos(a), v + k * r * math.sin(a)) for a in np.linspace(0, 2 * math.pi, 72, endpoint=False)]

    P.poly(ring(1.0), WHITE)
    P.poly(ring(0.86), (196, 30, 34))

    def stroke(a, b, w):                          # a bar from a to b (shares of r), w thick
        a, b = np.array(a, float), np.array(b, float)
        n = np.array([a[1] - b[1], b[0] - a[0]]) / np.linalg.norm(b - a) * w / 2
        P.poly([(u + x * r, v + y * r) for x, y in (a + n, b + n, b - n, a - n)], WHITE)

    stroke((0.44, 0.60), (-0.10, -0.62), 0.27)    # the long arm down into the leg
    stroke((-0.50, 0.44), (-0.12, -0.10), 0.25)   # the short one
    P.poly([(u + (-0.02 + 0.15 * math.cos(a)) * r, v + (0.42 + 0.15 * math.sin(a)) * r)
            for a in np.linspace(0, 2 * math.pi, 32, endpoint=False)], WHITE)


def _tape(img, skin):
    """The strip of white tape round the timing sensor (kart_model._timing_sensor), the kart's number on it in pen."""
    w, h = TAPE_SIZE
    P = Panel(img, ATLAS["tape"], (-w / 2, w / 2), (0.0, h))
    P.fill((214, 212, 200))
    skin["numbers"].append(lambda number: P.text(number, 0.0, h * 0.50, 0.033, (28, 30, 44), font=PEN, shear=0))


def _plate(P, u0, v0, u1, v1, r, skin, font, shear=0.10):
    P.rounded(u0, v0, u1, v1, r, skin["plate"])
    _number(P, skin, (u0 + u1) / 2, (v0 + v1) / 2, abs(u1 - u0), abs(v1 - v0), font, shear)


CARD = (-0.138, 0.522, 0.138, 0.712)      # the v2's front card on the panel: u0, v0, u1, v1
CARD_NUMBER = (-0.052, 0.134)              # the number's part of it (u): to one side, the timing sensor on the other
CARD_STRIP = 0.021                         # the black strip with TECHSPEED along its top edge


def _card(P, skin):
    """The v2's number card (the user's onboard video, 2026-12-19): a wide yellow plate over the front panel's head, edged
    in black, its lower corners cut, the number upright to the driver's left of it, a black strip with TECHSPEED along the
    top between two red points. The timing sensor sits over its other lower corner (kart_model._timing_sensor)."""
    u0, v0, u1, v1 = CARD

    def plate(g, colour):                          # grown by g
        corners = [(u0 - g, v1 + g, 0.014), (u1 + g, v1 + g, 0.014), (u1 - 0.004 + g, v0 - g, 0.024), (u0 + 0.004 - g, v0 - g, 0.024)]
        pts = []
        for i, (x, y, cut) in enumerate(corners):
            c = np.array((x, y))
            for q in (corners[i - 1], corners[(i + 1) % 4]):
                d = np.array(q[:2]) - c
                pts.append(c + d / np.linalg.norm(d) * cut)
            p0, p1 = pts.pop(-2), pts.pop(-1)
            pts += [(1 - k) ** 2 * p0 + 2 * k * (1 - k) * c + k * k * p1 for k in np.linspace(0, 1, 10)]
        P.poly([tuple(q) for q in pts], colour)

    plate(0.003, BLACK)
    plate(0.0, skin["plate"])
    a, b, foot = u0 + 0.030, u1 - 0.030, v1 - CARD_STRIP
    P.poly([(a - 0.016, v1 + 0.003), (a, foot), (b, foot), (b + 0.016, v1 + 0.003)], BLACK)
    for s, x in ((-1, a), (1, b)):                 # the red points at its ends
        P.poly([(x + s * 0.011, v1 - 0.001), (x + s * 0.002, foot + 0.003), (x - s * 0.034, foot + 0.003)], RED)
    P.text("TECHSPEED", 0.0, v1 - CARD_STRIP / 2, 0.012, WHITE, font=TS_FONT, shear=0, width_m=0.135)
    n0, n1 = CARD_NUMBER
    _number(P, skin, (n0 + n1) / 2, (v0 + foot) / 2, n1 - n0, foot - v0, TEXT_FONT, 0.0)


def _photo_points(u0, v1, side=-1):
    """Points of a part's paint traced off the photos (tools/dev/photo_paint.py, source/paint/: 1200 texels a metre from
    the panel's upper left corner) -> its panel's (u, v); side 1: mirrored to the other half."""
    return lambda pts: [(-side * (u0 + x / 1200), v1 - y / 1200) for x, y in pts]


def _spline(pts, n=14):
    """A smooth curve through the points (centripetal Catmull-Rom), n steps between each two."""
    q = np.array(pts, float)
    q = np.vstack([2 * q[0] - q[1], q, 2 * q[-1] - q[-2]])
    out = []
    for a, b, c, d in zip(q, q[1:], q[2:], q[3:]):
        t1 = np.linalg.norm(b - a) ** 0.5
        t2 = t1 + np.linalg.norm(c - b) ** 0.5
        t3 = t2 + np.linalg.norm(d - c) ** 0.5
        for t in np.linspace(t1, t2, n, endpoint=False):
            ab, bc, cd = a + (b - a) * t / t1, b + (c - b) * (t - t1) / (t2 - t1), c + (d - c) * (t - t2) / (t3 - t2)
            abc, bcd = ab + (bc - ab) * t / t2, bc + (cd - bc) * (t - t1) / (t3 - t1)
            out.append(tuple(abc + (bcd - abc) * (t - t1) / (t2 - t1)))
    return out + [tuple(pts[-1])]


def _nose_fleet(img, sc, v1):
    pn = sc.panels["nose"]
    P = Panel(img, ATLAS["nose"], pn["u"], pn["v"])
    rows = pn["rows"]
    r = lambda k: float(np.interp(k, range(len(rows)), rows))       # noqa: E731  (fractional profile row)
    P.fill(BLACK)                    # black (the blue in the photos is the light on the gloss, the user)
    for s in (-1, 1):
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
        # v2: on each wing a red band from its outer end along the top, sweeping down over the crease to a point near the
        # end of TECHSPEED; along the band's lower edge, a black gap between, a gold pinstripe that swells into a hook
        T = _photo_points(-0.59, pn["v"][1], s)
        band = (_spline(T([(178, 119), (280, 117), (380, 119)])) + _spline(T([(380, 119), (408, 180), (438, 240), (478, 302)])) +
                _spline(T([(478, 302), (437, 299), (399, 292)])) +
                _spline(T([(399, 292), (392, 255), (370, 222), (330, 199), (262, 176), (205, 153), (178, 119)])))
        _grad_poly(P, band, RED, (236, 72, 22), s * 0.44, s * 0.20)
        hook = (_spline(T([(196, 160), (262, 187), (328, 210), (366, 234), (385, 262), (388, 289)])) +
                T([(352, 289)]) + _spline(T([(352, 289), (334, 282), (318, 270)])) +
                _spline(T([(318, 270), (344, 265), (355, 253), (349, 236), (322, 216), (262, 191), (196, 163)])))
        P.poly(hook, YELLOW)
        # TECHSPEED on the wing's outer end, between the brake duct's notch and the end's round cut
        P.text("TECHSPEED", s * 0.469, r(7.9), 0.012, WHITE, font=TS_FONT, shear=0, width_m=0.072)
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
    if not v1:
        _panel_v2(P, total, skin)
        return
    lo, hi = total * 0.61, total * 0.93
    # red down the right edge beside the plate, then flames from under the plate down across the waist
    # (it stops short of the top: the panel's sides and back take their colour from its top right corner)
    P.poly([(w(hi) * 0.80, total * 0.955), (w(hi) * 1.1, total * 0.955), (w(lo) * 1.1, lo - 0.02), (w(lo) * 0.80, lo)], RED)
    end = total * 0.16

    def flame(c0, c1, half0, half1, t_bend=0.5):
        a = _curve(18, lambda t: (w(lo - (lo - end) * t) * (c0 + (c1 - c0) * t - half0 * (1 - t) - half1 * t),
                                  lo - (lo - end) * t))
        b = _curve(18, lambda t: (w(lo - (lo - end) * t) * (c0 + (c1 - c0) * t + half0 * (1 - t) + half1 * t),
                                  lo - (lo - end) * t ** 1.15))
        return a + b[::-1]

    P.poly(flame(0.25, -0.30, 0.80, 0.10), RED)
    P.poly(flame(0.45, 0.05, 0.28, 0.04), GOLD)
    P.poly(flame(-0.08, -0.50, 0.06, 0.02), BLACK)
    P.poly(flame(-0.62, -0.85, 0.10, 0.02), RED)
    # (to one side: the timing sensor sits by its other edge, kart_model._timing_sensor)
    _plate(P, 0.03 - w(hi) * 0.62, lo + 0.01, 0.03 + w(hi) * 0.62, hi, 0.02, skin, NARROW_NUM, 0.0)
    P.text("TECHSPEED", 0.0, (hi + total) / 2 + 0.003, 0.018, WHITE, font=TS_FONT, shear=0, width_m=0.16)


def _panel_v2(P, total, skin):
    """The v2's front panel (the studio front shot 514401612; its points were read off it through its fitted camera,
    source/paint/rental_panel.png): from under the card, a black seam curving across and the stripes running on through
    it: two thin red ones down the left, and a red flame narrowing to a point below the stud, with a yellow hook inside
    it. The rest plain black (the blue and purple in the photos are the light on the gloss, the user)."""
    T = _photo_points(-0.16, total)

    def under(*xs):                                # a stripe on up behind the card, from its edges x at 356 down
        return T([(xs[1], 357), (xs[1] + 58, 250), (xs[0] + 58, 250), (xs[0], 357)])

    # the thin stripes on the left, one running on into the other's line
    P.poly(_spline(T([(168, 356), (138, 412), (118, 455), (108, 510)])) + _spline(T([(112, 512), (127, 460), (150, 412), (182, 356)])), RED)
    P.poly(under(168, 182), RED)
    P.poly(_spline(T([(206, 356), (166, 432), (133, 492), (127, 530), (131, 580)])) +
           _spline(T([(134, 580), (136, 535), (147, 496), (184, 446), (226, 400)])) + T([(240, 356)]), RED)
    P.poly(under(206, 240), RED)
    # the flame
    P.poly(_spline(T([(232, 356), (204, 412), (170, 470), (153, 550), (152, 640), (163, 725), (174, 764)])) +
           _spline(T([(174, 764), (182, 771), (196, 768)])) + _spline(T([(196, 768), (236, 730), (269, 684)])) +
           _spline(T([(269, 684), (262, 600), (264, 530), (278, 450), (302, 392), (326, 350)])), RED)
    P.poly(under(232, 324), RED)
    # the hook in it
    P.poly(_spline(T([(252, 352), (222, 402), (186, 466), (166, 540), (165, 620), (175, 690), (188, 740)])) +
           T([(218, 737), (266, 658), (264, 642)]) + _spline(T([(264, 642), (246, 668), (222, 681)])) +
           _spline(T([(222, 681), (206, 625), (195, 560), (194, 510), (206, 450), (232, 402), (266, 352)])), YELLOW)
    P.poly(under(250, 264), YELLOW)
    # the seam
    P.poly(_spline(T([(60, 372), (150, 384), (225, 385), (285, 370), (340, 338), (384, 326)])) +
           _spline(T([(384, 338), (344, 350), (290, 382), (226, 397), (150, 396), (60, 382)])), BLACK)
    _card(P, skin)


def _pod_v2(P, pd):
    """A v2 pod (kart_model's pods as one moulding: v round the section from the outer top corner, the outer face
    negative; the user's onboard video, 2026-12-19), the same on both sides: the top is one wide red band with TECHSPEED in
    white, read from beside the kart; the corner black; on the side below it a red sweep that turns down round the front
    end into a point, and in its bend a thin gold hook. (The band and the sweep were both on the top, each half as wide:
    the user.) The rest is black: no number on the pods."""
    f = pd["front"]                                # +1: the front at +u (the right pod)
    left = f < 0
    end = 0.335 if left else 0.330                 # the pod's front end and where the paint stops behind (real y): ahead of
    back = -0.105 if left else -0.050              # the fuel well on the left, of where the hood rises on the right
    k = (end - back) / 0.440                       # (drawn on the left one's length)
    Y = lambda y: f * (end + (y - 0.335) * k)                                       # noqa: E731
    W = 1.0 if left else 0.86                      # (the right pod's top is narrower)
    C = lambda pts: [(Y(y), v * W if v > 0 else v) for y, v in pts]                 # noqa: E731
    # the top's band, nearly as wide as the top: from a point at the front, its outer edge bending in, to a square end
    band = (_spline(C([(0.306, 0.108), (0.272, 0.066), (0.21, 0.038), (0.11, 0.025), (0.0, 0.021), (-0.105, 0.020)])) +
            _spline(C([(-0.100, 0.144), (0.0, 0.145), (0.12, 0.145), (0.22, 0.142), (0.275, 0.132), (0.306, 0.108)])))
    P.poly(band, RED)
    # the side's sweep, just under the corner: round the front end and down the side to a point
    sweep = (_spline(C([(-0.075, -0.030), (0.02, -0.026), (0.13, -0.022), (0.22, -0.021), (0.275, -0.026), (0.308, -0.044),
                        (0.313, -0.066), (0.300, -0.088), (0.280, -0.105), (0.262, -0.118)])) +
             _spline(C([(0.262, -0.118), (0.272, -0.098), (0.281, -0.082), (0.277, -0.070), (0.255, -0.063), (0.20, -0.061),
                        (0.10, -0.059), (0.0, -0.057), (-0.080, -0.056)])))
    P.poly(sweep, RED)
    # the hook: a long thin arm back along under the sweep, a short thick one down the side
    hook = (C([(0.262, -0.074)]) + _spline(C([(0.262, -0.074), (0.20, -0.0690), (0.12, -0.0665), (0.03, -0.0650)])) +
            _spline(C([(0.03, -0.0665), (0.12, -0.0705), (0.19, -0.0765), (0.236, -0.084)])) +
            C([(0.206, -0.120), (0.225, -0.120)]))
    P.poly(hook, GOLD)
    P.text("TECHSPEED", (Y(0.238) + Y(-0.072)) / 2, 0.088 * W, 0.050 * W, WHITE, font=TS_FONT, shear=0.22,
           width_m=0.310 * k)


def _smooth01(t):
    t = min(max(t, 0.0), 1.0)
    return t * t * (3 - 2 * t)


def _pods_fleet(img, sc):
    for key in ("pod_L", "pod_R"):
        pd = sc.panels[key]
        P = Panel(img, ATLAS[key], pd["u"], pd["v"])
        P.fill(BLACK)
        _pod_v2(P, pd)


def _rear_fleet_v2(img, sc):
    """The v2's rear cover (the user's onboard video, 2026-12-19): black plastic, a strip behind the seat with the
    account's name, a round badge on each side of the face. No number on it."""
    pr = sc.panels["rear"]
    P = Panel(img, ATLAS["rear"], pr["u"], pr["v"])
    P.fill(BLACK)
    mk = pr["marks"]                                       # kart_model.REAR_ROWS
    # the recess in the middle of the face in its own shadow, darkest at the back (rear.jpg): a wedge from the
    # crease down to the exhaust, matching kart_model's pocket widths row by row, softened
    shade = Image.new("L", img.size, 0)
    sd = ImageDraw.Draw(shade)
    cen = min(pr["cols"], key=lambda c: abs(c[0]))[1]
    # the recess's trapezoid: wide at its top edge, the sides sloping in to the tunnel round the tips
    sd.polygon([P.px(-0.25, cen[10]), P.px(0.25, cen[10]), P.px(0.17, cen[12]), P.px(0.145, cen[13]),
                P.px(-0.145, cen[13]), P.px(-0.17, cen[12])], fill=210)
    # a vent slot either side of the middle, ~5.5 x 1.8 cm (rear.jpg zoomed: one slot each side 14-20 cm out; there were
    # two narrow ones 21-25 cm out)
    for sx in (-1, 1):
        c0 = min(pr["cols"], key=lambda c: abs(c[0] - sx * 0.178))[1]
        sd.rounded_rectangle([P.px(sx * 0.178 - 0.0275, c0[10] + 0.006), P.px(sx * 0.178 + 0.0275, c0[10] - 0.012)], 5,
                             fill=255)
    shade = shade.filter(ImageFilter.GaussianBlur(6))
    img.paste(Image.new("RGBA", img.size, (2, 2, 3, 255)), (0, 0), shade)
    # the strip across the deck behind the seat: a red flare at its left end, thinning to nothing along the lower edge
    # under a gold line, and the name in white
    v = lambda t: mk["deck_front"] - 0.012 - t                                      # noqa: E731  (t: metres back)
    red = _spline([(-0.235, v(0.0)), (-0.175, v(0.022)), (-0.09, v(0.045)), (0.02, v(0.056)), (0.12, v(0.059))])
    P.poly([(-0.235, v(0.0)), (0.235, v(0.0)), (0.235, v(0.062)), (-0.235, v(0.062))], (6, 6, 7))
    P.poly(red + [(0.12, v(0.062)), (-0.235, v(0.062))], RED)
    P.band(red, _spline([(-0.215, v(0.0)), (-0.165, v(0.017)), (-0.085, v(0.041)), (0.02, v(0.054)), (0.12, v(0.059))]), ORANGE)
    P.text("@techspeedcircuitos", 0.085, v(0.028), 0.022, WHITE, font=TS_FONT, shear=0, width_m=0.27)
    for x in (-0.36, 0.36):                                # at their height on the face, 21 cm over the frame
        cv = min(pr["cols"], key=lambda c: abs(c[0] - x))[1]
        cz = min(pr["colz"], key=lambda c: abs(c[0] - x))[1]
        k = list(range(8, 15))
        _badge(P, x, float(np.interp(0.21, [cz[i] for i in k][::-1], [cv[i] for i in k][::-1])), 0.044)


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
    skins = {name: os.path.join(out_dir, name, "body_livery.png") for name in names}
    fleet, worn = {}, None
    for name, path in skins.items():
        skin = every[name]
        os.makedirs(os.path.dirname(path), exist_ok=True)
        if skin.get("style"):
            fleet[path] = skin
        else:
            livery(sc, skin, path)
        if skin.get("worn"):                        # these liveries come on worn tyres, the same on every one
            out = os.path.join(out_dir, name, "tyre.png")
            if worn is None:
                worn = out
                tyre(out, used=True)
            else:
                shutil.copy(worn, out)
                shutil.copy(worn[:-4] + "_rough.png", out[:-4] + "_rough.png")
    _fleet_liveries(sc, fleet)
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
    recoil_cover(os.path.join(out_dir, "recoil_cover.png"))
    tread_plate(os.path.join(out_dir, "tread_plate.png"))
    first = sorted(skins_for(sc.variant))[0]
    livery(sc, skins_for(sc.variant)[first], os.path.join(out_dir, "body_livery.png"))
