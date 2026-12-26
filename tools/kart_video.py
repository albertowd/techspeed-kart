"""The kart's own video: the v2, the v1 and the Christmas kart with its hat, filmed in Assetto Corsa with OBS in 4K HDR at
60 fps. The race, the shots and the words are in video/kart.toml.

    python tools/kart_video.py            all the steps below, one after another
    python tools/kart_video.py plan       works out the shots, and draws them: the first and last picture of each that goes
                                          with a kart, rendered from its source with no driver (shots.jpg), and the ones
                                          beside the road on the lap (plan.png)
    python tools/kart_video.py record     films them all in one race (takes/N.mp4), and makes a sheet of them (N.jpg)
    python tools/kart_video.py compose    cuts the film together, by edit.toml
    python tools/kart_video.py check      the film's length, loudness and repeated frames, and a sheet of it (film.jpg)

    --only hat,away     plan, record: only these shots
    --trial             record: plays the shots without recording
    --preview           compose, check: a small, quick film

Everything goes to build/video/kart. edit.toml there says which take of each shot is used and which part of it: record
puts the newest takes in, whole; change it after looking at the sheets, and compose again.

The filming itself is the tracks' race video's (tools/race_video.py, the same in every track's repository), with a camera app
of this one's own (video/ac_app/kart_video): it needs the repository of the track in kart.toml beside this one (or
TRACK_REPO), and what that script needs: the track and the karts installed in the game, Custom Shaders Patch, and OBS open
with its WebSocket server on and a scene showing the whole 4K HDR screen. Leave the computer alone while it records (about 6
minutes).
"""
import argparse
import glob
import json
import math
import os
import re
import sys
import tomllib

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
BOARD = os.path.join(ROOT, "video", "kart.toml")
with open(BOARD, "rb") as board_file:
    CONF = tomllib.load(board_file)
TRACK_REPO = os.environ.get("TRACK_REPO", os.path.join(os.path.dirname(ROOT), CONF["race"]["track"].replace("_", "-")))
if not os.path.isfile(os.path.join(TRACK_REPO, "tools", "race_video.py")):
    sys.exit("no race video in %s: the kart's video needs that track's repository (or set TRACK_REPO)" % TRACK_REPO)
os.environ["KART_REPO"] = ROOT
sys.path.append(os.path.join(TRACK_REPO, "tools"))        # (after this one's: both have a video_record.py at Tarumã)

import race_video as rv  # noqa: E402

OUT = os.path.join(ROOT, "build", "video", "kart")
rv.OUT, rv.TAKES, rv.PARTS = OUT, os.path.join(OUT, "takes"), os.path.join(OUT, "parts")
rv.PROGRAM, rv.EDIT = os.path.join(OUT, "program.json"), os.path.join(OUT, "edit.toml")
rv.APP = os.path.join(ROOT, "video", "ac_app", "kart_video")        # the tracks' camera app, a little changed

PICTURE = (480, 270)    # plan's renders
FILM = CONF["film"]


def fail(msg):
    sys.exit("video/kart.toml: " + msg)


def settings():
    """What race_video.py's steps read: the words filled in, and the game's settings, the track's own video's."""
    with open(os.path.join(ROOT, "CHANGELOG.md"), encoding="utf-8") as f:
        version = re.search(r"^## \[(\d[^]]*)\]", f.read(), re.M).group(1)
    words = dict(title=FILM["title"], version=version)
    film = dict(title=FILM["title"], file=FILM["file"].format(**words))
    film["opening"], film["closing"] = ([line.format(**words) for line in FILM[k]] for k in ("opening", "closing"))
    with open(os.path.join(TRACK_REPO, "video", "race.toml"), "rb") as f:
        csp = list(tomllib.load(f).get("game", {}).get("csp", []))
    csp.append("graphics_adjustments:FSR/QUALITY_DLSS=%g" % CONF["race"]["dlss"])               # (the last one counts)
    return dict(film=film, game=dict(csp=csp))


def cast():
    """The race's karts: {"v2 7": (car, skin)}, the first one the front of the grid's."""
    out = {}
    for text in CONF["race"]["karts"]:
        name, number = text.split()
        if name not in CONF["karts"] or text in out:
            fail("race: no kart called %s, or two of %s" % (name, text))
        out[text] = (CONF["karts"][name], "%02d_techspeed" % int(number))
    return out


def number_of(kart):
    """A kart's number in the game: 1 starts first, and 0, the player's, last."""
    karts = list(cast())
    return (karts.index(kart) + 1) % len(karts)


def race_settings():
    karts = list(cast().values())
    karts = karts[-1:] + karts[:-1]
    return dict(CONF["race"], karts=len(karts), kart=karts[0][0], skin=karts[0][1], cast=karts)


one_kart_ini = rv.race_ini


def race_ini(race, geo):
    """race_video.py's race.ini, whose karts are all the same, with each its own kart and livery."""
    head, *cars = re.split(r"(?=^\[CAR_\d+\]$)", one_kart_ini(race, geo), flags=re.M)
    if len(cars) != len(race["cast"]):
        sys.exit("race_video.py's race.ini has changed: %d karts in it, not %d" % (len(cars), len(race["cast"])))
    for i, (car, skin) in enumerate(race["cast"]):
        cars[i] = re.sub(r"^SKIN=.*$", "SKIN=" + skin, cars[i], flags=re.M)
        if i:                                   # (the first one's is in [RACE])
            cars[i] = re.sub(r"^MODEL=.*$", "MODEL=" + car, cars[i], flags=re.M)
            cars[i] = re.sub(r"^AI_LEVEL=.*$", "AI_LEVEL=%d" % race["level"], cars[i], flags=re.M)
            cars[i] = re.sub(r"^AI_AGGRESSION=.*$", "AI_AGGRESSION=%d" % race["aggression"], cars[i], flags=re.M)
    return head + "".join(cars)


rv.race_ini = race_ini


# --- plan -----------------------------------------------------------------------------------------------------------

def points(value):
    """One point or several -> several."""
    return [value] if isinstance(value[0], (int, float)) else value


def by_the_grid(lap):
    """A function from a point by the grid ([ahead of its front row, right of its middle, up]) to the track's axes."""
    front = (lap.grid[0] + lap.grid[1]) / 2
    s = lap.along(front)
    a, b, ground = lap.at(s - 1, 0, 0), lap.at(s + 1, 0, 0), lap.at(s, 0, 0)[1]
    n = math.hypot(b[0] - a[0], b[2] - a[2])
    dx, dz = (b[0] - a[0]) / n, (b[2] - a[2]) / n
    return lambda p: [round(float(front[0]) + dx * p[0] - dz * p[1], 3), round(ground + p[2], 3),
                      round(float(front[2]) + dz * p[0] + dx * p[1], 3)]


def resolve(shot, lap):
    """A shot of kart.toml as the camera app plays it."""
    name = shot.get("name", "?")
    for key in ("name", "seconds", "time", "fov", "eye", "look"):
        if key not in shot:
            fail("shot %s has no %s" % (name, key))
    if shot["time"] not in CONF["times"]:
        fail("shot %s: no time %s" % (name, shot["time"]))
    if ("on" in shot) == ("at" in shot):
        fail("shot %s: either on a kart or at a place" % name)
    if sum((bool(shot.get("standing")), "lights" in shot, "from" in shot)) != 1:
        fail("shot %s: one of standing, lights and from" % name)
    hour, fov = CONF["times"][shot["time"]], shot["fov"]
    out = dict(name=name, seconds=round(shot["seconds"] + 2 * rv.PAD, 2), hours=[hour, hour],
               fov=fov if isinstance(fov, list) else [fov, fov])
    out.update({k: shot[k] for k in ("settle", "standing", "lights", "from") if k in shot})
    eye, look = points(shot["eye"]), points(shot["look"])
    if "on" in shot:
        if shot["on"] not in cast():
            fail("shot %s: %s isn't in the race" % (name, shot["on"]))
        return dict(out, kart=number_of(shot["on"]), kart_eye=eye, kart_look=look)
    if "from" in shot:
        fail("shot %s: from is for shots on a kart" % name)
    if shot["at"] == "grid":
        there = by_the_grid(lap)
    else:
        s0, side = float(shot["at"]), lap.inside(float(shot["at"])) if shot.get("inside") else -1     # (the lap's +: left)

        def there(p):
            return lap.at(s0 + p[0], side * p[1], p[2])
    return dict(out, eye=[there(p) for p in eye], look=[there(p) for p in look])


def recording_order(shot):
    """The karts standing, then what comes so long after the start, then by the lap and the place on it."""
    if shot.get("standing"):
        return 0, 0, 0
    if "lights" in shot:
        return 1, -shot["lights"], 0
    return 2, shot.get("lap", 1), shot["from"]


def plan(only=None, draw=False):
    """The program the camera app plays; its shots in the film's order in program.json, for the steps that cut it."""
    lap = rv.Lap(race_settings())
    shots = {s["name"]: resolve(s, lap) for s in CONF["shot"]}
    if len(shots) < len(CONF["shot"]):
        fail("two shots with the same name")
    unknown = set(only or ()) - set(shots)
    if unknown:
        fail("no shot called %s" % ", ".join(sorted(unknown)))
    race = CONF["race"]
    program = dict(track=race["track"], layout=race["layout"], karts=len(lap.grid), geo=lap.geo, lap=lap.length, pad=rv.PAD,
                   level=race["level"], aggression=race["aggression"], shots=list(shots.values()))
    os.makedirs(OUT, exist_ok=True)
    with open(rv.PROGRAM, "w", encoding="utf-8") as f:
        json.dump(program, f, indent=1)
    rv.log("%d shots, %.0f s" % (len(shots), sum(s["seconds"] for s in CONF["shot"])))
    if draw:
        rv.draw_plan(lap, program)
        draw_shots(only)
    return dict(program, shots=[shots[s["name"]] for s in sorted(CONF["shot"], key=recording_order)])


def draw_shots(only=None):
    """shots.jpg: the first and last picture of the shots that go with a kart, rendered from the kart's source."""
    import bpy
    import numpy as np
    from PIL import Image

    import blender_bridge as bb
    from cars import AC_CARS
    todo = {}
    for shot in CONF["shot"]:
        if "on" in shot and (not only or shot["name"] in only):
            todo.setdefault(cast()[shot["on"]][0], []).append(shot)
    done, picture = {}, os.path.join(OUT, "picture.png")
    for car_id, shots in todo.items():
        car = AC_CARS[car_id]
        bb.open_source(os.path.join(ROOT, "source", car["source"], car["source"] + ".blend"))
        for o in bpy.data.objects:
            if o.name.startswith("hat_"):
                o.hide_render = not car.get("christmas_hat", False)
        # the game has the kart's middle under its centre of gravity (export_ac.data_files), the source between its axles
        front, rear = (bpy.data.objects[w].matrix_world.translation.y for w in ("WHEEL_LF", "WHEEL_LR"))
        middle = np.array([0, front - (1 - car["front_weight"]) * (front - rear), 0])
        for shot in shots:
            fov = shot["fov"] if isinstance(shot["fov"], list) else [shot["fov"]] * 2
            for end in (0, -1):
                across = math.tan(math.radians(fov[end]) / 2) * PICTURE[0] / PICTURE[1]
                bb.render(picture, middle + points(shot["eye"])[end], middle + points(shot["look"])[end], lens=18 / across,
                          size=PICTURE, samples=8)
                with Image.open(picture) as im:
                    done[shot["name"], end] = np.asarray(im.convert("RGB"))
    if not done:
        return
    os.remove(picture)
    pictures = [(done[s["name"], end], "%s %s" % (s["name"], "from" if end == 0 else "to"))
                for s in CONF["shot"] for end in (0, -1) if (s["name"], end) in done]
    rv.draw_sheet([pictures[i:i + 4] for i in range(0, len(pictures), 4)], PICTURE, os.path.join(OUT, "shots.jpg"))


# --- record ---------------------------------------------------------------------------------------------------------

def record(conf, program, only=None, trial=False):
    for car, skin in cast().values():
        if not os.path.isdir(os.path.join(rv.vr.AC_ROOT, "content", "cars", car, "skins", skin)):
            sys.exit("%s (livery %s) isn't installed in the game: install the release, which has them all" % (car, skin))
    rv.record(dict(conf, race=race_settings()), program, only, trial)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("step", nargs="?", choices=("plan", "record", "sheet", "compose", "check"))
    p.add_argument("--only", type=lambda s: s.split(","), help="plan, record: only these shots (a,b)")
    p.add_argument("--dlss", type=float, help="record: DLSS's quality in place of video/kart.toml's (1 the best, 0.5)")
    p.add_argument("--trial", action="store_true", help="record: play the shots without recording")
    p.add_argument("--preview", action="store_true", help="compose, check: a small, quick film")
    p.add_argument("--take", type=int, help="sheet: the take's number")
    a = p.parse_args()
    conf = settings()
    if a.dlss:
        conf["game"]["csp"].append("graphics_adjustments:FSR/QUALITY_DLSS=%g" % a.dlss)
    if a.step in (None, "plan", "record"):
        program = plan(a.only, draw=a.step == "plan")
        if a.step != "plan":
            record(conf, program, a.only, a.trial)
    if a.step == "sheet":
        rv.sheet(a.take or max(int(os.path.basename(f)[:-5]) for f in glob.glob(os.path.join(rv.TAKES, "*.json"))))
    if a.step == "compose" or a.step is None and not a.trial:
        rv.compose(conf, a.preview)
    if a.step == "check" or a.step is None and not a.trial:
        rv.check(conf, a.preview)


if __name__ == "__main__":
    main()
