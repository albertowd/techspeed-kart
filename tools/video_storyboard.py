"""A comparison video's storyboard (video/<name>.toml: one for each track), checked and laid on the track.

    python tools/video_storyboard.py <name>          velopark, taruma, farroupilha, guapore: video/<name>.toml

Reads the layout's lap from its AI line (Assetto Corsa's ai/fast_lane.ai: the installed track's, AC_ROOT, else the
track's own build next to this repository), finds the lap's corners on it, and puts each scene where it says. Writes:

    build/video/<name>/storyboard.json   each scene as the games' camera players run it: when it starts against the kart's
                                         lap, its time of day, and its camera, with the camera's path worked out
                                         where it is fixed to the track (in both games' axes) or its moves round the
                                         kart (in the kart's)
    build/video/<name>/storyboard.png    the map of the layout with its corners numbered and every scene on it, and
                                         the video's timeline under it: to look at after every change

Axes: Assetto Corsa's track is in the track's own (x west, y up, z north); BeamNG's level is the same turned to east,
north, up and lifted LIFT metres (top-race-editor's beamng/level.ts): (x, y, z) -> (-x, z, y + LIFT). The kart's: x
right, y forward, z up, at the origin of tools/kart_model.py.
"""
import json
import math
import os
import struct
import sys
import tomllib

import numpy as np
from PIL import Image, ImageDraw, ImageFont

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
from kart_model import ONBOARD_CAMERAS  # noqa: E402

VIDEO = os.path.join(ROOT, "build", "video")    # each storyboard's own folder in it, by its name
AC_ROOT = os.environ.get("AC_ROOT", r"D:\SteamLibrary\steamapps\common\assettocorsa")
TRACK_BUILDS = os.path.join(os.path.dirname(ROOT), "{repo}", "build", "ac")   # a track's repository beside this one
LIFT = 50.0                     # metres BeamNG's level stands up (top-race-editor: beamng/level.ts LIFT)

# corners on the AI line: where it turns tighter than CORNER_RADIUS (its heading's rate smoothed over CORNER_SMOOTH m),
# bends closer than CORNER_JOIN m apart that turn the same way taken as one, and a corner turning at least CORNER_TURN
CORNER_RADIUS = 100.0
CORNER_SMOOTH = 9.0
CORNER_JOIN = 12.0
CORNER_TURN = 25.0
PATH_SAMPLES = 24               # points on a camera path fixed to the track (the players ease between them)
KART_LOOK = (0.0, 0.0, 0.35)    # where cameras round the kart look: over its middle, at the driver's seat

CAMERA_TYPES = ("onboard", "chase", "orbit", "flythrough")
SHOWS = ("split", "slider", "ac", "beamng")
SOUNDS = ("ac", "beamng")
TAKES = ("race", "driven")


def fail(msg):
    sys.exit("storyboard: " + msg)


def ai_line(track, layout):
    """The layout's AI line: points (n x 3, AC's axes) and how far along each is (m), from the installed track, else
    from the track's repository's build."""
    rel = os.path.join("content", "tracks", track, layout, "ai", "fast_lane.ai")
    tries = [os.path.join(AC_ROOT, rel), os.path.join(TRACK_BUILDS.format(repo=track.replace("_", "-")), rel)]
    path = next((p for p in tries if os.path.exists(p)), None)
    if path is None:
        fail("no AI line for %s %s; looked in:\n  %s" % (track, layout, "\n  ".join(tries)))
    b = open(path, "rb").read()
    n = struct.unpack_from("<i", b, 4)[0]
    rows = np.array([struct.unpack_from("<4f", b, 16 + i * 20) for i in range(n)], float)
    return rows[:, :3], rows[:, 3], path


class Lap:
    """The lap as a curve by distance: where it is, which way it heads, and its corners."""

    def __init__(self, points, along):
        self.length = float(along[-1] + np.linalg.norm(points[0] - points[-1]))   # closed: back to the start
        self.s = np.append(along, self.length)
        self.p = np.vstack([points, points[:1]])
        grid = np.arange(0.0, self.length, 1.0)
        xz = np.stack([np.interp(grid, self.s, self.p[:, k]) for k in (0, 2)], 1)
        d = np.roll(xz, -1, 0) - np.roll(xz, 1, 0)
        heading = np.unwrap(np.arctan2(-d[:, 0], d[:, 1]))          # from north toward east (AC's -x), clockwise
        rate = np.gradient(heading)                                    # radians a metre: + to the right
        k = int(CORNER_SMOOTH)
        rate = np.convolve(np.concatenate([rate[-k:], rate, rate[:k]]), np.ones(k) / k, "same")[k:-k]
        self.corners = self._corners(grid, rate)

    def _corners(self, grid, rate):
        tight = np.abs(rate) > 1.0 / CORNER_RADIUS
        runs, start = [], None
        for i, t in enumerate(np.append(tight, False)):
            if t and start is None:
                start = i
            elif not t and start is not None:
                runs.append([start, i - 1])
                start = None
        joined = []
        for r in runs:
            if joined and r[0] - joined[-1][1] <= CORNER_JOIN and \
                    np.sign(rate[r[0]]) == np.sign(rate[joined[-1][1]]):
                joined[-1][1] = r[1]
            else:
                joined.append(r)
        corners = []
        for a, b in joined:
            turn = math.degrees(float(np.sum(rate[a:b + 1])))
            if abs(turn) < CORNER_TURN:
                continue
            apex = a + int(np.argmax(np.abs(rate[a:b + 1])))
            corners.append(dict(number=len(corners) + 1, s=float(grid[apex]), entry=float(grid[a]),
                                exit=float(grid[b]), turn=round(turn), way="right" if turn > 0 else "left"))
        return corners

    def at(self, s):
        """The point (AC's axes) and the way ahead (a unit vector, level) s metres along the lap."""
        s = s % self.length
        p = np.array([np.interp(s, self.s, self.p[:, k]) for k in range(3)])
        q = np.array([np.interp((s + 1.0) % self.length, self.s, self.p[:, k]) for k in range(3)])
        f = q - p
        f[1] = 0.0
        return p, f / np.linalg.norm(f)


def to_beamng(p):
    return [-p[0], p[2], p[1] + LIFT]


def clock(text):
    """'13:30' -> hours (13.5)."""
    h, m = text.split(":")
    return int(h) + int(m) / 60.0


def place(lap, at):
    """A scene's at: metres along the lap, or None for the layout's centre."""
    at = at.strip().lower()
    if at == "start":
        return 0.0
    if at == "finish":
        return lap.length
    if at == "centre":
        return None
    if at.startswith("corner "):
        n = int(at.split()[1])
        if not 1 <= n <= len(lap.corners):
            fail("%r: the lap has corners 1 to %d (the preview numbers them)" % (at, len(lap.corners)))
        return lap.corners[n - 1]["s"]
    if at.endswith(" m"):
        return float(at[:-2])
    fail("%r is no place on the lap (start, finish, corner N, <metres> m, centre)" % at)


def camera(name, cam, scene, s_at, lap, centre):
    """The camera's part of a resolved scene."""
    kind = cam.get("type")
    if kind not in CAMERA_TYPES:
        fail("camera %s: type %r (one of %s)" % (name, kind, ", ".join(CAMERA_TYPES)))
    out = dict(name=name, type=kind)
    if kind == "onboard":
        names = [c[0] for c in ONBOARD_CAMERAS]
        if cam["name"] != "driver" and cam["name"] not in names:
            fail("camera %s: no onboard camera %r (driver, %s)" % (name, cam["name"], ", ".join(names)))
        out.update(view=cam["name"], index=names.index(cam["name"]) if cam["name"] in names else None)
        return out
    if kind == "chase":
        return out
    n = PATH_SAMPLES
    if kind == "orbit":
        a = np.radians(np.linspace(cam["from_deg"], cam["to_deg"], n))
        around = cam.get("around", "kart")
        if around == "kart":                              # in the kart's axes, carried with it
            look = np.array(KART_LOOK)
            eye = np.stack([cam["radius"] * np.sin(a), cam["radius"] * np.cos(a), np.full(n, cam["height"])], 1)
            out.update(frame="kart", eye=eye.round(3).tolist(), look=look.tolist(), fov=cam["fov"])
            return out
        if around != "centre":
            fail("camera %s: around %r (kart or centre)" % (name, around))
        c = centre
        eye = np.stack([c[0] - cam["radius"] * np.sin(a), np.full(n, c[1] + cam["height"]),
                        c[2] + cam["radius"] * np.cos(a)], 1)     # east is -x
        out.update(frame="track", fov=cam["fov"], eye_ac=eye.round(2).tolist(),
                   look_ac=[np.round(c, 2).tolist()] * n)
    elif kind == "flythrough":
        if s_at is None:
            fail("camera %s: a flythrough runs along the lap, not round the centre" % name)
        eye = []
        at = scene["at"].strip().lower()
        outside = 1.0                       # side +: right of the line, or a corner's outside
        if at.startswith("corner ") and lap.corners[int(at.split()[1]) - 1]["way"] == "right":
            outside = -1.0
        for s in np.linspace(s_at + cam["from_m"], s_at + cam["to_m"], n):
            p, f = lap.at(s)
            right = np.cross(f, [0.0, 1.0, 0.0])
            eye.append(p + right * cam["side"] * outside + [0.0, cam["height"], 0.0])
        out.update(frame="track", fov=cam["fov"], eye_ac=np.round(eye, 2).tolist(), look="kart")
    out["eye_beamng"] = [np.round(to_beamng(e), 2).tolist() for e in out["eye_ac"]]
    if isinstance(out.get("look_ac"), list):
        out["look_beamng"] = [np.round(to_beamng(e), 2).tolist() for e in out["look_ac"]]
    return out


def kart_frame(kart):
    """The kart's points the camera players place the cameras round, in the kart's axes, from the built BeamNG
    vehicle (build/beamng: python tools/build_all.py): the middle of its four wheel centres (AC's players find the kart
    by its wheels), BeamNG's reference node (where BeamNG says the vehicle is), and each onboard camera (eye, the way it
    looks, its up) from the nodes the BeamNG export puts there."""
    from cars import CARS
    variant = CARS[kart]["source"]
    path = os.path.join(ROOT, "build", "beamng", "vehicles", "techspeed_kart", "techspeed_kart.jbeam")
    if not os.path.exists(path):
        fail("no %s: build the kart first (python tools/build_all.py)" % path)
    with open(path, encoding="utf-8") as f:
        part = json.load(f)["techspeed_chassis_" + variant]
    node = {r[0]: np.array([-r[1], -r[2], r[3]], float) for r in part["nodes"]      # BeamNG's axes -> the kart's
            if isinstance(r, list) and r and isinstance(r[0], str) and not r[0].startswith("id")}
    wheels = [(node[w + "_o"] + node[w + "_i"]) / 2 for w in ("wfl", "wfr", "wrl", "wrr")]
    onboard = {}
    for name, *_ in ONBOARD_CAMERAS:
        tag = "ob_" + name.lower().replace(" ", "")
        eye = node[tag]
        fwd = (eye - node[tag + "b"]) / np.linalg.norm(eye - node[tag + "b"])
        up = (node[tag + "u"] - eye) / np.linalg.norm(node[tag + "u"] - eye)
        fov = next(c[4] for c in ONBOARD_CAMERAS if c[0] == name)
        onboard[name] = dict(eye=eye.round(4).tolist(), fwd=fwd.round(4).tolist(), up=up.round(4).tolist(), fov=fov)
    # BeamNG's reference nodes (ref, back, left), which give BeamNG's camera player the kart's axes: they aren't
    # level (back stands higher), so the player turns their frame into the kart's by where they are on it
    names = dict(zip(("ref", "back", "left"), part["refNodes"][1][:3]))
    ref_nodes = {k: node[n].round(4).tolist() for k, n in names.items()}
    return dict(variant=variant, wheel_mid=np.mean(wheels, 0).round(4).tolist(), ref=node["ref"].round(4).tolist(),
                ref_nodes=ref_nodes, look=list(KART_LOOK), onboard=onboard)


def run_of(hours):
    """The recording run a scene is made in: "day", or "night" for a night scene or one sweeping the clock (the
    sweep ends the night run)."""
    h0, h1 = hours
    return "night" if h0 != h1 or not 7 <= h0 <= 18.5 else "day"


def resolve(board, lap):
    cams = board.get("camera", {})
    times = board.get("time", {})
    pts = lap.p[:-1]
    centre = np.array([(pts[:, 0].min() + pts[:, 0].max()) / 2, float(np.median(pts[:, 1])),
                       (pts[:, 2].min() + pts[:, 2].max()) / 2])
    scenes, t0 = [], 0.0
    for i, sc in enumerate(board.get("scene", [])):
        where = "scene %d (%s)" % (i + 1, sc.get("name", "?"))
        for key in ("seconds", "at", "time", "camera", "show", "sound", "take"):
            if key not in sc:
                fail("%s has no %s" % (where, key))
        if sc["camera"] not in cams:
            fail("%s: no camera %r (cameras: %s)" % (where, sc["camera"], ", ".join(cams)))
        for key, allowed in (("show", SHOWS), ("sound", SOUNDS), ("take", TAKES)):
            if sc[key] not in allowed:
                fail("%s: %s %r (one of %s)" % (where, key, sc[key], ", ".join(allowed)))
        t = sc["time"]
        if isinstance(t, str):
            hours = [clock(times[t]) if t in times else clock(t)] * 2
        else:
            hours = [clock(t[0]), clock(t[1])]
        s_at = place(lap, sc["at"])
        cam = cams[sc["camera"]]
        scenes.append(dict(
            name=sc["name"], start=round(t0, 3), seconds=sc["seconds"], at=sc["at"],
            s=None if s_at is None else round(s_at, 1), lead=sc.get("lead", sc["seconds"] / 2.0),
            hours=hours, run=run_of(hours), show=sc["show"], sound=sc["sound"], take=sc["take"],
            camera=camera(sc["camera"], cam, sc, s_at, lap, centre)))
        t0 += sc["seconds"]
    if not scenes:
        fail("no scenes")
    return dict(video=board.get("video", {}), length=round(t0, 3), lap=round(lap.length, 1),
                centre_ac=centre.round(2).tolist(), corners=lap.corners, scenes=scenes,
                kart=kart_frame(board["video"]["kart"]))


# --- the preview ------------------------------------------------------------------------------------------------------
FONT = os.path.join(os.environ.get("WINDIR", "C:/Windows"), "Fonts", "segoeui.ttf")
FONT_BOLD = os.path.join(os.environ.get("WINDIR", "C:/Windows"), "Fonts", "segoeuib.ttf")
BG, INK, DIM = (24, 26, 32), (235, 236, 240), (130, 134, 145)
DAY, NIGHT = (240, 180, 60), (90, 130, 230)
SHOW_TEXT = {"split": "side by side", "slider": "slider", "ac": "AC only", "beamng": "BeamNG only"}


def font(size, bold=False):
    try:
        return ImageFont.truetype(FONT_BOLD if bold else FONT, size)
    except OSError:
        return ImageFont.load_default()


def tint(hours):
    """The scene's colour by its time of day: day amber, night blue, a sweep the colour of its middle."""
    h = (hours[0] + hours[1]) / 2
    return DAY if 7 <= h <= 18.5 else NIGHT


def preview(res, lap, path):
    W, MAP_H, TL_H = 1800, 1250, 330
    img = Image.new("RGB", (W, MAP_H + TL_H), BG)
    d = ImageDraw.Draw(img)
    pts = lap.p
    east, north = -pts[:, 0], pts[:, 2]
    c = res["centre_ac"]
    reach = [max(east.max() - east.min(), north.max() - north.min()) / 2 + 30]
    for sc in res["scenes"]:
        if sc["camera"].get("frame") == "track":
            e = np.array(sc["camera"]["eye_ac"])
            reach.append(np.max(np.abs(np.stack([-e[:, 0] + c[0], e[:, 2] - c[2]]))) + 20)
    k = (min(W, MAP_H) / 2 - 60) / max(reach)
    ox, oy = W / 2, MAP_H / 2 + 20

    def xy(p):           # AC's axes -> the picture, north up, east right
        return ox + (-p[0] + c[0]) * k, oy - (p[2] - c[2]) * k

    d.text((40, 28), "%s  %s  (%.0f m, %d corners)  -  %s" % (
        res["video"].get("track", "?"), res["video"].get("layout", "?"), res["lap"], len(res["corners"]),
        res["video"].get("kart", "?")), fill=INK, font=font(30, True))
    d.text((40, 70), "storyboard: %d scenes, %.0f s" % (len(res["scenes"]), res["length"]), fill=DIM, font=font(24))
    line = [xy(p) for p in pts]
    d.line(line, fill=(70, 74, 86), width=14, joint="curve")
    d.line(line, fill=(120, 124, 136), width=3, joint="curve")
    sx, sy = xy(pts[0])
    p1, f = lap.at(0.0)
    r = np.cross(f, [0, 1, 0])
    a, b = xy(p1 + r * 6), xy(p1 - r * 6)
    d.line([a, b], fill=INK, width=5)                                    # the start line
    p2, _ = lap.at(15.0)
    d.line([(sx, sy), xy(p2)], fill=INK, width=2)                        # which way the lap runs
    d.text((sx + 12, sy + 8), "start", fill=INK, font=font(20))
    for cn in lap.corners:
        p, f = lap.at(cn["s"])
        side = np.cross(f, [0, 1, 0]) * (-1 if cn["way"] == "right" else 1)    # the corner's outside
        x, y = xy(p + side * 16)
        d.ellipse([x - 15, y - 15, x + 15, y + 15], outline=DIM, width=2)
        d.text((x, y), str(cn["number"]), fill=INK, font=font(18, True), anchor="mm")
    for i, sc in enumerate(res["scenes"]):
        col = tint(sc["hours"])
        cam = sc["camera"]
        if cam.get("frame") == "track":
            d.line([xy(e) for e in cam["eye_ac"]], fill=col, width=4)
            x, y = xy(cam["eye_ac"][-1])
            d.ellipse([x - 6, y - 6, x + 6, y + 6], fill=col)
        if sc["s"] is not None:
            p, f = lap.at(sc["s"])
            x, y = xy(p)
            d.ellipse([x - 16, y - 16, x + 16, y + 16], fill=col, outline=BG, width=3)
            d.text((x, y), str(i + 1), fill=BG, font=font(18, True), anchor="mm")
    for i, sc in enumerate(res["scenes"]):          # the centre's scenes, by the centre
        if sc["s"] is None:
            x, y = xy(c)
            d.ellipse([x - 16, y - 16, x + 16, y + 16], fill=tint(sc["hours"]), outline=BG, width=3)
            d.text((x, y), str(i + 1), fill=BG, font=font(18, True), anchor="mm")

    # the timeline
    top, left, right = MAP_H + 20, 40, W - 40
    d.line([(left, top), (right, top)], fill=(60, 64, 74), width=1)
    scale = (right - left) / res["length"]
    for sec in range(0, int(res["length"]) + 1, 5):
        x = left + sec * scale
        d.line([(x, top + 6), (x, top + 16)], fill=DIM, width=1)
        d.text((x, top + 18), "%d s" % sec, fill=DIM, font=font(16), anchor="mt")
    y0, y1 = top + 50, top + 150
    for i, sc in enumerate(res["scenes"]):
        x0, x1 = left + sc["start"] * scale, left + (sc["start"] + sc["seconds"]) * scale
        h0, h1 = sc["hours"]
        if h0 != h1:                                 # a sweep: the bar from day to night
            for x in range(int(x0), int(x1)):
                t = (x - x0) / max(1.0, x1 - x0)
                h = h0 + (h1 - h0) * t
                col = tuple(int(a + (b - a) * min(1, max(0, (h - 15) / 7))) for a, b in zip(DAY, NIGHT))
                d.line([(x, y0), (x, y1)], fill=col)
        else:
            d.rectangle([x0, y0, x1, y1], fill=tint(sc["hours"]))
        d.rectangle([x0, y0, x1, y1], outline=BG, width=3)
        d.text((x0 + 8, y0 + 8), str(i + 1), fill=BG, font=font(22, True))
        d.text((x0 + 8, y0 + 40), "AC" if sc["sound"] == "ac" else "BNG", fill=BG, font=font(16, True))
        d.text((x0 + 8, y0 + 62), "driven" if sc["take"] == "driven" else "", fill=BG, font=font(15))
        lines = [sc["name"], sc["camera"]["name"].replace("_", " "), SHOW_TEXT[sc["show"]]]
        for j, text in enumerate(lines):
            f = font(17, j == 0)
            while len(text) > 1 and d.textlength(text, font=f) > x1 - x0 - 10:     # within its bar
                text = text[:-2] + "…"
            d.text((x0 + 6, y1 + 8 + j * 24), text, fill=INK if j == 0 else DIM, font=f)
    d.text((left, MAP_H + TL_H - 34), "amber: day   blue: night   in each bar: its number, the game heard (AC / BNG), "
           "and driven where it needs a lap driven by hand", fill=DIM, font=font(17))
    img.save(path)


def main():
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    name = sys.argv[1]
    src = os.path.join(ROOT, "video", name + ".toml")
    if not os.path.exists(src):
        sys.exit("no storyboard %s" % src)
    out = os.path.join(VIDEO, name)
    with open(src, "rb") as f:
        board = tomllib.load(f)
    v = board.get("video", {})
    points, along, ai = ai_line(v["track"], v["layout"])
    lap = Lap(points, along)
    print("lap %.0f m from %s" % (lap.length, ai))
    print("corners: " + ", ".join("%d %s %d deg at %.0f m" % (c["number"], c["way"], abs(c["turn"]), c["s"])
                                  for c in lap.corners))
    res = resolve(board, lap)
    res["ai_line"] = ai
    res["name"] = name
    os.makedirs(out, exist_ok=True)
    with open(os.path.join(out, "storyboard.json"), "w", encoding="utf-8", newline="\n") as f:
        json.dump(res, f, indent=1)
    preview(res, lap, os.path.join(out, "storyboard.png"))
    for i, sc in enumerate(res["scenes"]):
        print("  %2d  %5.1f-%5.1f s  %-22s %-9s %-11s %-7s sound %s%s" % (
            i + 1, sc["start"], sc["start"] + sc["seconds"], sc["name"], sc["at"], sc["camera"]["name"],
            sc["show"], sc["sound"], "  (driven)" if sc["take"] == "driven" else ""))
    print("%.0f s; wrote %s" % (res["length"], out))


if __name__ == "__main__":
    main()
