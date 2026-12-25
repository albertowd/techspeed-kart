"""Records one run of a comparison video in a game, with OBS: the scenes of a storyboard
(build/video/<name>/storyboard.json, from video/<name>.toml) made there.

    python tools/video_record.py <name> ac day|night        Assetto Corsa: the AI drives the kart from the grid
                                                            (CSP's autopilot), the camera app plays the run's scenes
    python tools/video_record.py <name> beamng day|night    BeamNG.drive: the kart follows AC's lap of the same run
                                                            (its script AI, through AC's take), the mod's camera player
                                                            plays each scene when it started in AC's take

    --no-obs   a test run: the game and the scenes as they would be, nothing recorded
    --shots    screenshots of the screen a quarter, half and three quarters into each scene, into
               build/video/<name>/takes/shots/ (to check the cameras; the desktop as Windows draws it, HDR looks pale)

Run python tools/video_storyboard.py <name> first. OBS must be open with its WebSocket server on (Tools, WebSocket Server
Settings); its password is read from OBS's own settings on this computer. The game takes over the screen: OBS records
whatever it captures (its Game Capture), at its own settings.

Writes build/video/<name>/takes/<game>_<run>.json: the recording's file, when each scene starts in it, and (AC) the kart's
path through the lap from the start, for BeamNG to follow.

Assetto Corsa: the run's race.ini (one kart, two laps, from the grid) replaces Documents/Assetto Corsa/cfg/race.ini
while it runs, and the one before is put back; video.ini (the screen, HDR) is the player's own, untouched. The app
(video/ac_app) is copied into AC's apps/lua for the run and taken out after.

BeamNG.drive: the mod video/beamng_mod (with the run's program and AC's lap in it) is put in BeamNG's mods/unpacked
for the run and taken out after; the game starts on the track's level with the kart (BEAMNG_ROOT, else the Steam
library on D:). Its own HDR is the player's, untouched, but wants a paper white of 80 nits (settings/settings.json,
checked): at its default 250 OBS recorded nearly half its daylight clipped to white, at 80 it matches AC's (Windows
Auto HDR). Record AC's run first: BeamNG's needs it.

The game is kept in front while OBS records the screen (another window over it is recorded instead): a scene it
wasn't in front for is named at the end, to record again.
Before recording, OBS's picture is checked against the screen itself: if its screen capture is stuck or black,
nothing is recorded.
"""
import atexit
import json
import mmap
import os
import shutil
import socket
import struct
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
from cars import CARS  # noqa: E402
import video_watch  # noqa: E402

VIDEO = os.path.join(ROOT, "build", "video")    # the storyboard's own folder in it (main sets them)
TAKES = os.path.join(VIDEO, "takes")
AC_ROOT = os.environ.get("AC_ROOT", r"D:\SteamLibrary\steamapps\common\assettocorsa")
AC_CFG = os.path.join(os.path.expanduser("~"), "OneDrive", "Documents", "Assetto Corsa", "cfg")
OBS_WS_CONFIG = os.path.join(os.environ.get("APPDATA", ""), "obs-studio", "plugin_config", "obs-websocket",
                             "config.json")

# the shared memory the AC app (video/ac_app/techspeed_video) reads and writes: the layouts are its STATE and CMD
STATE_NAME, STATE_FMT = "TechspeedVideoState", "<d2ifi2fif11f"     # a double, then 4-byte fields: no padding
STATE_FIELDS = ("simTime", "alive", "seen", "spline", "laps", "toStart", "speedKmh", "started", "hours",
                "px", "py", "pz", "fx", "fy", "fz", "ux", "uy", "uz", "gas", "brake")
CMD_NAME, CMD_FMT = "TechspeedVideoCmd", "<4ifi"

BNG_ROOT = os.environ.get("BEAMNG_ROOT", r"D:\SteamLibrary\steamapps\common\BeamNG.drive")
BNG_USER = os.path.join(os.environ.get("LOCALAPPDATA", ""), "BeamNG", "BeamNG.drive", "current")
BNG_EXE = "BeamNG.drive.x64.exe"        # the game's process, in Bin64: started directly, not by BeamNG.drive.exe
BNG_PORT = 47321                        # the mod's camera player listens here (techspeedVideo.lua: PORT)
BNG_SETTINGS = os.path.join(BNG_USER, "settings", "settings.json")

LOAD_TIMEOUT = 180          # s for the game to load and the app to answer
BNG_LOAD_TIMEOUT = 300      # BeamNG: the level and the kart
AC_CLOSE_TIMEOUT = 30      # s for AC to close after a run before it is killed
SETTLE = 2.0                # s BeamNG's kart stands on the grid, put there, before the first scene
PATH_STEP = 0.05            # s between the points of the lap BeamNG follows
# How BeamNG's kart drives AC's lap. "follow" (the video's): BeamNG's script AI chasing AC's points at their times,
# pushed by FOLLOW_FORCE (0 to 1): at 1 it takes every corner on AC's line and time, the push doing part of the
# driving (less throttle, less tyre slip); alone (0) it turned into Velopark's first corner too little, too late, and
# hit the wall, twice. "race": BeamNG's race AI on AC's line, within RACE_WIDTH metres of it, at the speeds it plans
# on the tyres' grip (RACE_AGGRESSION, RACE_GRIP), its steering turned up RACE_STEER; the scenes start where AC's
# kart was when they started in AC. Tried and left: it planned the corners at AC's speeds, never braked, and the kart
# ran wide into the walls
BNG_DRIVER = os.environ.get("BNG_DRIVER", "follow")
RACE_AGGRESSION = float(os.environ.get("RACE_AGGRESSION", "1"))
RACE_WIDTH = float(os.environ.get("RACE_WIDTH", "1"))
RACE_GRIP = float(os.environ.get("RACE_GRIP", "0.65"))     # the share of the tyres' friction the race AI plans its
                                                           # corners on (its own floor: 0.95); at that it went into
                                                           # Velopark's first corner at 64 km/h without braking, as
                                                           # AC's kart does, and BeamNG's kart ran wide into the wall
RACE_STEER = float(os.environ.get("RACE_STEER", "1.5"))     # the race AI's steering times this: made for cars, it
                                                           # gave the kart a fifth of its lock into Velopark's first
                                                           # corner at 63 km/h, ran wide and hit the wall
FOLLOW_FORCE = float(os.environ.get("FOLLOW_FORCE", "1"))
RUN_TIMEOUT = 360           # s for the whole run
MIN_SPEED = 3.0             # m/s the time to a place is worked out at, at the least (from the grid, slow)
TAIL = 1.0                  # s recorded after the last scene
STEAM_TOAST = 30.0          # s from AC's launch before recording, and at least TOAST_AFTER_FOCUS from bringing it to
TOAST_AFTER_FOCUS = 8.0     # the front: Steam's overlay notice (bottom right, about 5 s once it's in front) gone
PATH_TAIL = 10.0            # s more of AC's lap kept after that (not recorded): BeamNG's kart follows the lap, and at
                            # its end it stopped steering and went straight on into the wall


SHOTS = "--shots" in sys.argv


def shot(name):
    from PIL import ImageGrab
    os.makedirs(os.path.join(TAKES, "shots"), exist_ok=True)
    img = ImageGrab.grab(all_screens=False)
    img.thumbnail((1720, 1720))
    img.save(os.path.join(TAKES, "shots", name + ".jpg"), quality=85)


def _exe_of(hwnd):
    """The file name of the program a window belongs to (lower case), or None."""
    import ctypes
    from ctypes import wintypes
    user32, kernel32 = ctypes.windll.user32, ctypes.windll.kernel32
    pid = wintypes.DWORD()
    user32.GetWindowThreadProcessId(hwnd, ctypes.byref(pid))
    h = kernel32.OpenProcess(0x1000, False, pid.value)            # PROCESS_QUERY_LIMITED_INFORMATION
    if not h:
        return None
    try:
        buf, size = ctypes.create_unicode_buffer(260), wintypes.DWORD(260)
        if kernel32.QueryFullProcessImageNameW(h, 0, buf, ctypes.byref(size)):
            return os.path.basename(buf.value).lower()
        return None
    finally:
        kernel32.CloseHandle(h)


def in_front(exe):
    """Whether the window in front is the game's."""
    import ctypes
    return _exe_of(ctypes.windll.user32.GetForegroundWindow()) == exe.lower()


def focus(exe, quiet=False):
    """The game's window in front (OBS records the screen: the taskbar, or another window, got over the game at the
    start). Windows lets a background process do it only just after a key press, so an Alt press and release first."""
    import ctypes
    from ctypes import wintypes
    user32 = ctypes.windll.user32
    found = []

    def visit(hwnd, _):
        if user32.IsWindowVisible(hwnd) and user32.GetWindowTextLengthW(hwnd) > 0 and _exe_of(hwnd) == exe.lower():
            found.append(hwnd)
        return True
    user32.EnumWindows(ctypes.WINFUNCTYPE(wintypes.BOOL, wintypes.HWND, wintypes.LPARAM)(visit), 0)
    if not found:
        log("no window of %s to bring to the front" % exe)
        return False
    hwnd = found[0]
    user32.keybd_event(0x12, 0, 0, 0)                     # Alt down, up
    user32.keybd_event(0x12, 0, 2, 0)
    user32.ShowWindow(hwnd, 9)                            # SW_RESTORE
    user32.SetForegroundWindow(hwnd)
    time.sleep(0.3)
    ok = in_front(exe)
    if not quiet:
        log("%s in front" % exe if ok else "couldn't bring %s to the front" % exe)
    return ok


def close_window(exe):
    """The game closed as by its window's X."""
    import ctypes
    from ctypes import wintypes
    user32 = ctypes.windll.user32

    def visit(hwnd, _):
        if user32.IsWindowVisible(hwnd) and _exe_of(hwnd) == exe.lower():
            user32.PostMessageW(hwnd, 0x0010, 0, 0)       # WM_CLOSE
        return True
    user32.EnumWindows(ctypes.WINFUNCTYPE(wintypes.BOOL, wintypes.HWND, wintypes.LPARAM)(visit), 0)


class FrontGuard:
    """Keeps the game in front while OBS records the screen: whatever is in front is what's recorded (typing in
    another window took it over once, and the recording got that window). Before the recording it insists; during
    it, it looks a few times a second, brings the game back when something else came over it, and keeps when, so
    the scenes it happened in are known (and said, at the end: they're to be recorded again)."""

    EVERY = 0.25

    def __init__(self, exe, obs):
        self.exe, self.obs = exe, obs
        self.away = None          # the timecode the game went behind, while it is
        self.lost = []            # [from, to] timecodes it was behind
        self.next = 0.0

    def insist(self, timeout=30.0):
        """The game in front, or no recording."""
        t_end = time.time() + timeout
        while not focus(self.exe, quiet=True):
            if time.time() > t_end:
                sys.exit("%s won't stay in front (another window keeps taking it): nothing recorded" % self.exe)
            time.sleep(1.0)
        log("%s in front" % self.exe)

    def check(self):
        if time.time() < self.next:
            return
        self.next = time.time() + self.EVERY
        if in_front(self.exe):
            if self.away is not None:
                self.lost.append([round(self.away, 2), round(self.obs.timecode(), 2)])
                log("%s back in front (it was behind from %.1f s to %.1f s of the recording)"
                    % (self.exe, self.lost[-1][0], self.lost[-1][1]))
                self.away = None
            return
        if self.away is None:
            self.away = self.obs.timecode()
            log("another window came over %s at %.1f s of the recording: bringing it back" % (self.exe, self.away))
        focus(self.exe, quiet=True)

    def report(self, take, board):
        """At the end: the stretches the game was behind, in the take, and the scenes they spoil."""
        if self.away is not None:
            self.lost.append([round(self.away, 2), round(self.obs.timecode(), 2)])
        take["behind"] = self.lost
        spoilt = []
        for sc in take["scenes"]:
            a, b = sc["timecode"], sc["timecode"] + board["scenes"][sc["index"]]["seconds"]
            if any(f < b + 1.5 and t > a - 0.5 for f, t in self.lost):     # the file's picture runs ~1 s late
                spoilt.append(sc["name"])
        if spoilt:
            log("RECORD AGAIN: another window was over the game during %s" % ", ".join(spoilt))
        elif self.lost:
            log("another window was over the game only between scenes: the recording is good")


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


# --- OBS -----------------------------------------------------------------------------------------------------------
class Obs:
    def __init__(self):
        import obsws_python as obs
        try:
            with open(OBS_WS_CONFIG, encoding="utf-8") as f:
                conf = json.load(f)
        except OSError:
            sys.exit("no OBS WebSocket settings at %s: is OBS installed?" % OBS_WS_CONFIG)
        try:
            self.client = obs.ReqClient(host="localhost", port=conf.get("server_port", 4455),
                                        password=conf.get("server_password", ""), timeout=5)
        except Exception as e:      # any failure to connect means the same to the user
            sys.exit("can't reach OBS (%s): open OBS and turn on Tools, WebSocket Server Settings, Enable" % e)
        v = self.client.get_version()
        log("OBS %s connected" % v.obs_version)
        self.muted = []

    def mute_microphones(self):
        """Only the game is heard: the microphones live in OBS are muted while it records, and put back after."""
        for i in self.client.get_input_list().inputs:
            if i["inputKind"] == "wasapi_input_capture" and not self.client.get_input_mute(i["inputName"]).input_muted:
                self.client.set_input_mute(i["inputName"], True)
                self.muted.append(i["inputName"])
        if self.muted:
            log("muted while recording: %s" % ", ".join(self.muted))

    def unmute_microphones(self):
        while self.muted:
            name = self.muted.pop()
            try:
                self.client.set_input_mute(name, False)
                log("unmuted %s" % name)
            except Exception as e:      # OBS gone: nothing to put back
                log("couldn't unmute %s: %s" % (name, e))

    def start(self):
        if self.client.get_record_status().output_active:
            sys.exit("OBS is recording already: stop it first")
        self.mute_microphones()
        atexit.register(self.abandon)
        self.client.start_record()
        for _ in range(100):
            if self.client.get_record_status().output_active:
                return
            time.sleep(0.05)
        sys.exit("OBS didn't start recording")

    def abandon(self):
        """On the way out after a failed run: the recording stopped, the microphones back on."""
        try:
            if self.client.get_record_status().output_active:
                log("stopping OBS's recording: the run didn't finish")
                self.client.stop_record()
        except Exception as e:      # OBS gone: nothing to stop
            log("couldn't reach OBS: %s" % e)
        self.unmute_microphones()

    def timecode(self):
        """Seconds into the recording."""
        return self.client.get_record_status().output_duration / 1000.0

    def _scene_picture(self, size):
        import base64
        import io

        import numpy as np
        from PIL import Image
        scene = self.client.get_current_program_scene().current_program_scene_name
        data = self.client.get_source_screenshot(scene, "png", size[0], size[1], -1).image_data
        img = Image.open(io.BytesIO(base64.b64decode(data.split(",", 1)[1]))).convert("L").resize(size)
        return np.asarray(img).astype(np.float32)

    def check_capture(self):
        """What OBS records is the screen, live, or no recording: its screen capture once froze on a still of the
        desktop (and, restarted, went black), and four runs recorded that still for minutes. With the game in front,
        OBS's scene is compared with the screen itself: it must not be black, must look like the screen, and must
        move when the screen does."""
        import numpy as np
        from PIL import ImageGrab
        size = (344, 144)

        def screen():
            return np.asarray(ImageGrab.grab(all_screens=False).convert("L").resize(size)).astype(np.float32)
        obs_a, screen_a = self._scene_picture(size), screen()
        time.sleep(1.0)
        obs_b, screen_b = self._scene_picture(size), screen()
        if obs_b.std() < 1.0:
            sys.exit("OBS's picture is black: its screen capture isn't working (restart OBS): nothing recorded")
        like = float(np.corrcoef(obs_b.ravel(), screen_b.ravel())[0, 1])
        screen_moved = float(np.abs(screen_a - screen_b).mean())
        obs_moved = float(np.abs(obs_a - obs_b).mean())
        if like < 0.8:
            sys.exit("OBS's picture isn't the screen (alike %.2f): its screen capture is stuck or on another screen "
                     "(restart OBS): nothing recorded" % like)
        if screen_moved > 1.0 and obs_moved < 0.1:
            sys.exit("OBS's picture is still while the screen moves: its screen capture froze (restart OBS): "
                     "nothing recorded")
        log("OBS records the screen live (alike %.2f)" % like)

    def stop(self):
        path = self.client.stop_record().output_path
        atexit.unregister(self.abandon)
        self.unmute_microphones()
        return path


class NoObs:
    """--no-obs: a test run, nothing recorded; the timecodes are seconds since the run started."""

    def check_capture(self):
        pass

    def start(self):
        self.t0 = time.time()

    def timecode(self):
        return time.time() - self.t0

    def stop(self):
        return None


# --- the storyboard --------------------------------------------------------------------------------------------------
def storyboard():
    path = os.path.join(VIDEO, "storyboard.json")
    if not os.path.exists(path):
        sys.exit("no %s: run python tools/video_storyboard.py %s first" % (path, os.path.basename(VIDEO)))
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def run_scenes(board, run):
    return [(i, sc) for i, sc in enumerate(board["scenes"]) if sc["run"] == run]


def lap_times(board, path):
    """For a take's path ([t, x, y, z, ...] from the start, AC's axes): the lap time the kart reached each metre of the
    lap (and the finish): a function s -> t, or None past the path's end."""
    import numpy as np
    from video_storyboard import ai_line
    v = board["video"]
    points, along, _ = ai_line(v["track"], v["layout"])
    lap = board["lap"]
    P = np.array(path, float)
    s = np.empty(len(P))
    for a in range(0, len(P), 500):                    # each point's nearest point of the AI line, from above
        d = ((P[a:a + 500, None, 1] - points[None, :, 0]) ** 2 + (P[a:a + 500, None, 3] - points[None, :, 2]) ** 2)
        s[a:a + 500] = along[np.argmin(d, axis=1)]
    s[(P[:, 0] < 5.0) & (s > lap / 2)] -= lap          # still behind the line, from the grid
    for i in range(1, len(s)):                         # across the line: the next lap
        while s[i] < s[i - 1] - lap / 2:
            s[i] += lap
    s = np.maximum.accumulate(s)

    def at(target):
        i = int(np.searchsorted(s, target))
        return None if i >= len(s) else float(P[i, 0])
    return at


def last_take_times(board):
    """lap_times of the latest AC take on this layout (either run: the AI drives the lap the same by day or night),
    or None before the first."""
    best = None
    for name in ("ac_day.json", "ac_night.json"):
        path = os.path.join(TAKES, name)
        if not os.path.exists(path):
            continue
        with open(path, encoding="utf-8") as f:
            take = json.load(f)
        newer = best is None or os.path.getmtime(path) > best[0]
        if take.get("layout") == board["video"]["layout"] and len(take.get("path", [])) > 100 and newer:
            best = (os.path.getmtime(path), take["path"])
    return None if best is None else lap_times(board, best[1])


def run_hours(board, run):
    """The clock a run starts at: its first scene's."""
    return run_scenes(board, run)[0][1]["hours"][0]


# --- Assetto Corsa ---------------------------------------------------------------------------------------------------
RACE_INI = """[HEADER]
VERSION=2
[RACE]
TRACK={track}
CONFIG_TRACK={layout}
MODEL={car}
MODEL_CONFIG=
SKIN={skin}
CARS=1
AI_LEVEL=100
FIXED_SETUP=0
PENALTIES=0
RACE_LAPS=2
DRIFT_MODE=0
JUMP_START_PENALTY=0
[CAR_0]
SETUP=
SKIN={skin}
MODEL=-
MODEL_CONFIG=
BALLAST=0
RESTRICTOR=0
DRIVER_NAME=Techspeed
NATIONALITY=Brazil
NATION_CODE=BRA
[SESSION_0]
NAME=Race
TYPE=3
LAPS=2
DURATION_MINUTES=0
SPAWN_SET=START
[REPLAY]
ACTIVE=0
[REMOTE]
ACTIVE=0
[BENCHMARK]
ACTIVE=0
[RESTART]
ACTIVE=0
[GHOST_CAR]
ENABLED=0
RECORDING=0
PLAYING=0
LOAD=0
FILE=
[LIGHTING]
SUN_ANGLE=16
TIME_MULT=1
CLOUD_SPEED=0.2
__TRACK_GEOTAG_LAT={lat}
__TRACK_GEOTAG_LONG={lon}
__TRACK_TIMEZONE_BASE_OFFSET={offset}
__TRACK_TIMEZONE_OFFSET={offset}
__TRACK_TIMEZONE_DTS=0
[TEMPERATURE]
AMBIENT=24
ROAD=30
[WEATHER]
NAME=3_clear
[WIND]
SPEED_KMH_MIN=0
SPEED_KMH_MAX=0
DIRECTION_DEG=0
[DYNAMIC_TRACK]
SESSION_START=100
RANDOMNESS=0
SESSION_TRANSFER=100
LAP_GAIN=1
[GROOVE]
VIRTUAL_LAPS=10
MAX_LAPS=30
STARTING_LAPS=0
[LAP_INVALIDATOR]
ALLOWED_TYRES_OUT=-1
[OPTIONS]
USE_MPH=0
"""


class AcLink:
    """The shared memory with the AC app; made here before AC starts, so both ends see the same files."""

    def __init__(self):
        self.state = mmap.mmap(-1, 128, tagname=STATE_NAME)
        self.cmd = mmap.mmap(-1, 64, tagname=CMD_NAME)
        self.state[:] = bytes(128)
        self.cmd[:] = bytes(64)
        self.seq = 0

    def read(self):
        return dict(zip(STATE_FIELDS, struct.unpack_from(STATE_FMT, self.state, 0)))

    def send(self, scene, autopilot=1, hide_apps=1, hours=-1.0, go=None):
        self.seq += 1
        if go is not None:
            self.go = go
        struct.pack_into(CMD_FMT, self.cmd, 0, self.seq, scene, autopilot, hide_apps, hours, getattr(self, "go", 0))


def geotag_degrees(tag):
    """One of a ui_track.json's geotags as signed degrees: "-30.050694", or "30.0507 S" as Kunos' tracks have them."""
    text = str(tag).strip().upper()
    sign = -1.0 if text[-1:] in ("S", "W") else 1.0
    return sign * float(text.rstrip("NSEW ").replace(",", "."))


def track_place(board):
    """Where the track is, for the sky over it: latitude and longitude (its layout's geotags in AC, as Content
    Manager hands them to Custom Shaders Patch) and its clock's hours from UTC ([video] utc_offset, or the longitude's
    nearest hour). Without the geotags CSP puts the track at longitude 0, and its sun and moon somewhere else."""
    v = board["video"]
    ui = os.path.join(AC_ROOT, "content", "tracks", v["track"], "ui", v["layout"], "ui_track.json")
    with open(ui, encoding="utf-8-sig") as f:
        tags = json.load(f).get("geotags")
    if not tags or len(tags) < 2:
        sys.exit("%s has no geotags: build the track again with the editor" % ui)
    lat, lon = geotag_degrees(tags[0]), geotag_degrees(tags[1])
    return lat, lon, float(v.get("utc_offset", round(lon / 15)))


def ac_skin(car_id):
    skins = os.path.join(AC_ROOT, "content", "cars", car_id, "skins")
    names = sorted(os.listdir(skins)) if os.path.isdir(skins) else []
    if not names:
        sys.exit("no %s: install the karts in AC first" % skins)
    return names[0]


def record_ac(board, run, obs):
    v = board["video"]
    car = v["kart"]
    if car not in CARS:
        sys.exit("no kart %s in tools/cars.py" % car)
    scenes = run_scenes(board, run)
    lap = board["lap"]
    times = last_take_times(board)            # when the kart reached each place on the last run: the scenes' cues
    cue = {}
    for i, sc in scenes:
        reached = times(sc["s"]) if times and sc["s"] not in (None, 0) else None
        if reached is not None:
            cue[i] = reached - sc["lead"]
    log("scene cues from the last run: %s" % (", ".join("%d at %.1f s" % (i + 1, c) for i, c in sorted(cue.items()))
                                               or "none yet (by the kart's speed)"))

    app = os.path.join(AC_ROOT, "apps", "lua", "techspeed_video")
    shutil.copytree(os.path.join(ROOT, "video", "ac_app", "techspeed_video"), app, dirs_exist_ok=True)
    with open(os.path.join(app, "program.json"), "w", encoding="utf-8") as f:
        json.dump(board, f)
    race = os.path.join(AC_CFG, "race.ini")
    backup = race + ".techspeed_video_bak"
    # (the run before's AC still closing: a new one started meanwhile hangs loading)
    t_end = time.time() + 60
    while running("acs.exe"):
        if time.time() > t_end:
            sys.exit("Assetto Corsa is running already: close it first")
        time.sleep(1.0)
    shutil.copyfile(race, backup)
    link = AcLink()
    proc = None
    lat, lon, utc = track_place(board)
    # (CSP's sky is today's: BeamNG's run is set to the same day from the take)
    take = dict(game="ac", run=run, track=v["track"], layout=v["layout"], kart=car, scenes=[], path=[],
                date=time.strftime("%Y-%m-%d"), place=[lat, lon, utc])
    log("the track at %.6f, %.6f, UTC%+g, on %s" % (lat, lon, utc, take["date"]))
    try:
        with open(race, "w", encoding="utf-8") as f:
            f.write(RACE_INI.format(track=v["track"], layout=v["layout"], car=car, skin=ac_skin(car), lat=lat, lon=lon,
                                    offset=round(utc * 3600)))
        log("starting Assetto Corsa: %s %s, %s, the %s run" % (v["track"], v["layout"], car, run))
        proc = subprocess.Popen([os.path.join(AC_ROOT, "acs.exe")], cwd=AC_ROOT)
        launched = time.time()
        t_end = time.time() + LOAD_TIMEOUT
        while link.read()["alive"] < 30:                   # the app running (once the session has loaded)
            if time.time() > t_end or proc.poll() is not None:
                sys.exit("Assetto Corsa didn't load, or the app isn't running (CSP's Lua apps on?)")
            time.sleep(0.2)
        hours = run_hours(board, run)
        link.send(-1, hours=hours)
        log("loaded; autopilot on, clock %05.2f h" % hours)
        time.sleep(2.0)
        st = link.read()
        log("state: to start %.1f s, clock %.2f h, started %d" % (st["toStart"] / 1000, st["hours"], st["started"]))

        guard = FrontGuard("acs.exe", obs)
        guard.insist()
        wait = max(TOAST_AFTER_FOCUS, launched + STEAM_TOAST - time.time())
        log("waiting %.0f s for Steam's overlay notice to go" % wait)
        time.sleep(wait)
        guard.insist()                                    # again, in case something came over it meanwhile
        obs.check_capture()
        obs.start()
        take["recording_started"] = time.time()
        log("recording")
        time.sleep(1.0)
        link.send(-1, hours=hours, go=1)                  # Start, in the pits menu: the countdown begins
        log("start pressed")
        pending = list(scenes)
        t_start = None            # sim ms at the start
        tc_start = None
        last_end = None
        next_report = 0.0
        swings, last_band = 0, 0
        shots = []
        t_stop = time.time() + RUN_TIMEOUT
        recording = True
        while pending or (last_end is not None and time.time() < last_end + TAIL + PATH_TAIL):
            if recording:
                guard.check()
            if recording and not pending and time.time() >= last_end + TAIL:
                guard.report(take, board)
                take["recording"] = obs.stop()
                recording = False
                log("recorded", take["recording"])
            if time.time() > t_stop or proc.poll() is not None:
                log("run cut short: %s" % ("AC closed" if proc.poll() is not None else "too long"))
                break
            st = link.read()
            band = 1 if st["gas"] > 0.9 else (-1 if st["gas"] < 0.1 else 0)     # throttle swings, off <-> full
            if band and band != last_band:
                swings += last_band != 0
                last_band = band
            if time.time() >= next_report:
                next_report = time.time() + 2.0
                log("  lap %d + %.3f, %.0f km/h, to start %.1f s, started %d, clock %.2f h, throttle %.2f, "
                    "%d swings" % (st["laps"], st["spline"], st["speedKmh"], st["toStart"] / 1000, st["started"],
                                   st["hours"], st["gas"], swings))
                swings = 0
            if t_start is None and st["started"] and st["toStart"] <= 0:
                t_start, tc_start = st["simTime"], obs.timecode()
                take["start_timecode"] = tc_start
                log("lights out at %.2f s into the recording" % tc_start)
            if t_start is not None:
                take["path"].append([round((st["simTime"] - t_start) / 1000.0, 3), round(st["px"], 3),
                                     round(st["py"], 3), round(st["pz"], 3), round(st["fx"], 4), round(st["fy"], 4),
                                     round(st["fz"], 4), round(st["ux"], 4), round(st["uy"], 4), round(st["uz"], 4),
                                     round(st["gas"], 3), round(st["brake"], 3)])
            while shots and shots[0][0] <= time.time():
                _, name = shots.pop(0)
                shot(name)
            if pending:
                i, sc = pending[0]
                go = False
                if sc["s"] == 0:                          # the start: lead seconds before the lights go out
                    go = t_start is not None or 0 < st["toStart"] <= sc["lead"] * 1000
                elif sc["s"] is None:                     # a place off the lap: straight after the scene before
                    go = last_end is not None and time.time() >= last_end
                elif t_start is not None and i in cue:
                    go = (st["simTime"] - t_start) / 1000.0 >= cue[i]
                elif t_start is not None:
                    done = (st["laps"] + st["spline"]) * lap
                    # still behind the line on the grid, in the first seconds (later in the first lap, the
                    # spline's last tenth is the run to the finish: taken as the grid, the finish came late)
                    if st["laps"] == 0 and st["spline"] > 0.9 and st["simTime"] - t_start < 5000:
                        done = (st["spline"] - 1.0) * lap
                    speed = max(MIN_SPEED, st["speedKmh"] / 3.6)
                    go = (sc["s"] - done) / speed <= sc["lead"]
                if go:
                    link.send(i)
                    tc = obs.timecode()
                    take["scenes"].append(dict(index=i, name=sc["name"], timecode=tc,
                                               lap_time=None if t_start is None else
                                               round((st["simTime"] - t_start) / 1000.0, 3)))
                    log("scene %d %r at %.2f s" % (i + 1, sc["name"], tc))
                    last_end = time.time() + sc["seconds"]
                    pending.pop(0)
                    if SHOTS:
                        shots += [(time.time() + sc["seconds"] * q, "ac_%s_%d_%d" % (run, i + 1, k))
                                  for k, q in enumerate((0.25, 0.5, 0.75))]
                        shots.sort()
            time.sleep(0.01)
        if recording:
            guard.report(take, board)
            take["recording"] = obs.stop()
            log("recorded", take["recording"])
    finally:
        if proc is not None and proc.poll() is None:
            # closed by its window, and killed only if it doesn't: killed at the end of a take, the next take's AC twice
            # hung loading, stuck in the graphics driver, and Windows froze. (By the app, ac.shutdownAssettoCorsa, it
            # crashed on the way out, and CSP asks about that at a later start, which waits for the answer.)
            close_window("acs.exe")
            try:
                proc.wait(timeout=AC_CLOSE_TIMEOUT)
                log("Assetto Corsa closed")
            except subprocess.TimeoutExpired:
                log("Assetto Corsa didn't close in %d s: killing it" % AC_CLOSE_TIMEOUT)
                subprocess.run(["taskkill", "/IM", "acs.exe", "/F"], capture_output=True, check=False)
                try:
                    proc.wait(timeout=30)
                except subprocess.TimeoutExpired:
                    log("WARNING: Assetto Corsa is slow to close")
        shutil.copyfile(backup, race)
        os.remove(backup)
        shutil.rmtree(app, ignore_errors=True)
    os.makedirs(TAKES, exist_ok=True)
    out = os.path.join(TAKES, "ac_%s.json" % run)
    with open(out, "w", encoding="utf-8") as f:
        json.dump(take, f, indent=1)
    log("wrote", out, "(%d scenes, %d path points)" % (len(take["scenes"]), len(take["path"])))


# --- BeamNG.drive ----------------------------------------------------------------------------------------------------
class BngLink:
    """UDP with the mod's camera player (video/beamng_mod: lua/ge/extensions/techspeedVideo.lua), on this computer."""

    def __init__(self):
        self.sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self.sock.bind(("127.0.0.1", 0))
        self.sock.settimeout(0.01)

    def send(self, **msg):
        self.sock.sendto(json.dumps(msg).encode(), ("127.0.0.1", BNG_PORT))

    def events(self):
        """The messages come in since the last look."""
        out = []
        while True:
            try:
                data, _ = self.sock.recvfrom(65536)
            except (socket.timeout, ConnectionResetError):     # nothing, or nobody listening yet (Windows says so)
                return out
            out.append(json.loads(data))

    def ask(self, ev, timeout=5.0, **msg):
        """Sends a command and waits for its answer (event ev)."""
        self.send(**msg)
        t_end = time.time() + timeout
        while time.time() < t_end:
            for e in self.events():
                if e.get("ev") == ev:
                    return e
        return None


def bng_hdr_check():
    """BeamNG's HDR settings, read and logged, not changed: with its own HDR on, a paper white above 80 nits comes
    out far brighter in OBS than on the screen (by day, at its default 250, nearly half the picture clipped to
    white); at 80 it matches AC's."""
    try:
        with open(BNG_SETTINGS, encoding="utf-8") as f:
            settings = json.load(f)
    except (OSError, ValueError):
        log("BeamNG's settings unread: its HDR unchecked")
        return
    # (a BeamNG that dies saving its settings can lose its display mode: back to its default, a 1280 x 720 window)
    mode = settings.get("GraphicDisplayModes", "Window")
    if mode == "Window":
        sys.exit("BeamNG would open in a window (its display mode %r, %s): set it Borderless in its options"
                 % (mode, settings.get("GraphicDisplayResolutions")))
    if not settings.get("GraphicHDREnabled"):
        log("BeamNG's own HDR is off (Windows Auto HDR, if on, makes its picture)")
        return
    paper = settings.get("GraphicHDRPaperWhiteNits", 250)
    log("BeamNG's own HDR: paper white %s, peak %s nits" % (paper, settings.get("GraphicHDRPeakWhiteNits")))
    if paper != 80:
        log("WARNING: BeamNG's HDR paper white is %s, not 80: its daylight will record too bright" % paper)


def running(exe):
    out = subprocess.run(["tasklist", "/FI", "IMAGENAME eq " + exe], capture_output=True, text=True,
                         check=False).stdout
    return exe.lower() in out.lower()


def bng_running():
    return running(BNG_EXE)


def ac_take(board, run):
    path = os.path.join(TAKES, "ac_%s.json" % run)
    if not os.path.exists(path):
        sys.exit("no %s: record the %s run in AC first (BeamNG follows its lap)" % (path, run))
    with open(path, encoding="utf-8") as f:
        take = json.load(f)
    if take.get("layout") != board["video"]["layout"] or take.get("start_timecode") is None:
        sys.exit("%s isn't a lap of %s from the start: record it again" % (path, board["video"]["layout"]))
    return take


def bng_lap(board, take):
    """AC's path in BeamNG's axes ((x, y, z) -> (-x, z, y + LIFT); its directions without the lift), one point every
    PATH_STEP seconds, with AC's throttle and brake there (takes from before they were kept have none), and the kart's
    points the follower places its front from."""
    from video_storyboard import LIFT
    points, last = [], None
    for t, x, y, z, fx, fy, fz, ux, uy, uz, *pedals in take["path"]:
        if last is None or t >= last + PATH_STEP or t == take["path"][-1][0]:
            points.append([t, -x, z, round(y + LIFT, 3), -fx, fz, fy, -ux, uz, uy, *pedals])
            last = t
    return dict(ref=board["kart"]["ref"], mid=board["kart"]["wheel_mid"], points=points)


def lap_along(points):
    """For the lap's points ([t, x, y, z, ...]): a function from a time to the metres along them by then, or (inverse)
    from metres to the time, as the camera player measures them (straight between the points)."""
    import numpy as np
    P = np.array([p[:4] for p in points], float)
    m = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(P[:, 1:4], axis=0), axis=1))])

    def at(x, inverse=False):
        return float(np.interp(x, m, P[:, 0]) if inverse else np.interp(x, P[:, 0], m))
    return at


def record_beamng(board, run, obs):
    v = board["video"]
    car = v["kart"]
    if car not in CARS:
        sys.exit("no kart %s in tools/cars.py" % car)
    take_ac = ac_take(board, run)
    scenes = run_scenes(board, run)
    # each scene at the moment it started in AC's take, from the lights going out
    cue = {sc["index"]: round(sc["timecode"] - take_ac["start_timecode"], 3) for sc in take_ac["scenes"]}
    missing = [sc["name"] for i, sc in scenes if i not in cue]
    if missing:
        sys.exit("AC's %s take hasn't the scenes %s: record it again" % (run, ", ".join(missing)))
    lap = bng_lap(board, take_ac)
    along = lap_along(lap["points"])
    # each scene: when it started in AC (from the lights going out), and where AC's kart was then (metres along the
    # lap's points: BeamNG's goes by the place after the lights)
    cues = [[i, cue[i], None if cue[i] <= 0 else round(along(cue[i]), 1)] for i, _ in scenes]

    def ac_time(m):
        """When AC's kart reached m metres along the lap."""
        return along(m, inverse=True)
    delay = max(0.0, -min(c for _, c, _ in cues)) + SETTLE
    log("scene cues from AC's take: %s" % ", ".join("%d at %+.2f s%s" % (i + 1, c, "" if m is None else " (%.0f m)" % m)
                                                    for i, c, m in cues))

    mod = os.path.join(BNG_USER, "mods", "unpacked", "techspeed_video")
    shutil.copytree(os.path.join(ROOT, "video", "beamng_mod"), mod, dirs_exist_ok=True)
    data = os.path.join(mod, "techspeed_video")
    os.makedirs(data, exist_ok=True)
    with open(os.path.join(data, "program.json"), "w", encoding="utf-8") as f:
        json.dump(board, f)
    with open(os.path.join(data, "lap.json"), "w", encoding="utf-8") as f:
        json.dump(lap, f)
    link = BngLink()
    take = dict(game="beamng", run=run, track=v["track"], layout=v["layout"], kart=car, scenes=[],
                follows=os.path.basename(take_ac.get("recording") or "ac_%s.json" % run))
    launched = False
    try:
        if bng_running():
            sys.exit("BeamNG.drive is running already: close it first")
        bng_hdr_check()
        config = "techspeed_kart/%s.pc" % car[len("techspeed_"):]
        log("starting BeamNG.drive: %s, %s, the %s run" % (v["track"], config, run))
        # the game itself, not BeamNG.drive.exe: from 0.41 that launcher passes on none of the arguments
        subprocess.Popen([os.path.join(BNG_ROOT, "Bin64", BNG_EXE), "-level", v["track"], "-vehicleConfig", config],
                         cwd=BNG_ROOT)
        launched = True
        t_end = time.time() + BNG_LOAD_TIMEOUT
        while True:
            hello = link.ask("hello", timeout=1.0, cmd="hello")
            if hello and hello.get("ready") and hello.get("level") == v["track"]:
                break
            if time.time() > t_end:
                sys.exit("BeamNG.drive didn't load the level with the kart, or the mod isn't running (%s)" % hello)
            if time.time() > t_end - BNG_LOAD_TIMEOUT + 20 and not bng_running():
                sys.exit("BeamNG.drive closed")
        log("loaded: %s with %s" % (hello["level"], hello["vehicle"]))
        time.sleep(3.0)                                   # the level settles (shaders, the kart dropping)
        hours = run_hours(board, run)
        # (AC's day and hours from UTC, for the same sun and moon: BeamNG's own day is a summer's; where the track is, its
        # level says)
        day = [int(x) for x in take_ac.get("date", time.strftime("%Y-%m-%d")).split("-")]
        utc = (take_ac.get("place") or [None] * 3)[2]
        setup = link.ask("setup", cmd="setup", hours=hours, ui=False, date=day, utc=utc)
        if not setup or not setup.get("program"):
            sys.exit("the mod didn't read its program: %s" % setup)
        sky = setup.get("sky") or {}
        log("clock %05.2f h on %04d-%02d-%02d, the track at %s, %s, UTC%s; interface hidden"
            % (hours, *day, sky.get("lat"), sky.get("lon"), sky.get("utc")))
        guard = FrontGuard(BNG_EXE, obs)
        guard.insist()
        log("waiting %.0f s for Steam's overlay notice to go" % TOAST_AFTER_FOCUS)
        time.sleep(TOAST_AFTER_FOCUS)
        guard.insist()
        obs.check_capture()
        obs.start()
        log("recording")
        time.sleep(1.0)
        if not link.ask("run", cmd="run", delay=delay, cues=cues, mode=BNG_DRIVER, aggression=RACE_AGGRESSION,
                        width=RACE_WIDTH, steerGain=RACE_STEER, grip=RACE_GRIP, force=FOLLOW_FORCE):
            sys.exit("the mod didn't start the run")
        log("driving AC's lap from %.1f s before the lights: %s" % (
            delay, "the race AI, aggression %.2f, within %.1f m of the line, steering x %.2f, grip %.2f"
            % (RACE_AGGRESSION, RACE_WIDTH, RACE_STEER, RACE_GRIP)
            if BNG_DRIVER == "race" else "the script AI, pushed %.2f" % FOLLOW_FORCE))
        names = dict(scenes)
        last = cues[-1]
        t_stop = time.time() + delay + last[1] + names[last[0]]["seconds"] + TAIL + 30.0
        shots, ended = [], None
        while ended is None or time.time() < ended:
            guard.check()
            if time.time() > t_stop or not bng_running():
                log("run cut short: %s" % ("BeamNG closed" if not bng_running() else "too long"))
                break
            for e in link.events():
                if e["ev"] == "lights":
                    take["start_timecode"] = obs.timecode() - e["clock"]
                    log("lights out at %.2f s into the recording" % take["start_timecode"])
                elif e["ev"] == "scene":
                    i = e["index"]
                    sc = names[i]
                    tc = obs.timecode()
                    take["scenes"].append(dict(index=i, name=sc["name"], timecode=tc, lap_time=round(e["clock"], 3)))
                    log("scene %d %r at %.2f s (%+.2f s from lights out, %.0f m; AC's %+.2f s)"
                        % (i + 1, sc["name"], tc, e["clock"], e.get("metres") or 0, cue[i]))
                    if i == last[0]:
                        ended = time.time() + sc["seconds"] + TAIL
                    if SHOTS:
                        shots += [(time.time() + sc["seconds"] * q, "beamng_%s_%d_%d" % (run, i + 1, k))
                                  for k, q in enumerate((0.25, 0.5, 0.75))]
                        shots.sort()
                elif e["ev"] == "state":
                    k = e.get("kart") or {}
                    behind = e["clock"] - ac_time(e.get("metres") or 0) if e["clock"] > 0 else 0.0
                    log("  %+.1f s from lights out, %4.0f m, %.0f km/h, %.1f m off the line, %+.2f s on AC; "
                        "throttle %.2f, brake %.2f, steering %+.2f, %.0f rpm"
                        % (e["clock"], e.get("metres") or 0, e["speedKmh"], e.get("off") or 0, behind,
                           k.get("throttle", 0), k.get("brake", 0), k.get("steer", 0), k.get("rpm", 0)))
            while shots and shots[0][0] <= time.time():
                _, name = shots.pop(0)
                shot(name)
            time.sleep(0.005)
        guard.report(take, board)
        take["recording"] = obs.stop()
        log("recorded", take["recording"])
        link.ask("stopped", cmd="stop")
    finally:
        if launched and bng_running():
            subprocess.run(["taskkill", "/IM", BNG_EXE, "/F"], capture_output=True, check=False)
            for _ in range(60):
                if not bng_running():
                    break
                time.sleep(0.5)
        shutil.rmtree(mod, ignore_errors=True)
    os.makedirs(TAKES, exist_ok=True)
    out = os.path.join(TAKES, "beamng_%s.json" % run)
    with open(out, "w", encoding="utf-8") as f:
        json.dump(take, f, indent=1)
    log("wrote", out, "(%d scenes)" % len(take["scenes"]))


def main():
    global VIDEO, TAKES
    args = [a for a in sys.argv[1:] if a not in ("--no-obs", "--shots")]
    if len(args) != 3 or args[1] not in ("ac", "beamng") or args[2] not in ("day", "night"):
        sys.exit(__doc__)
    name, game, run = args
    VIDEO = os.path.join(VIDEO, name)
    TAKES = os.path.join(VIDEO, "takes")
    board = storyboard()
    if not run_scenes(board, run):
        sys.exit("the storyboard has no %s scenes" % run)
    # (a game still listed after it has exited is stuck in a driver: launching another froze Windows, three times)
    for _ in range(15):
        stuck = video_watch.stuck_game()
        if not stuck:
            break
        time.sleep(1)
    if stuck:
        sys.exit("a game is stuck closing (%s): restart Windows before recording again" % stuck)
    log("watching the computer: build/video/watch (pid %d)" % video_watch.ensure_running(os.getpid()))
    obs = NoObs() if "--no-obs" in sys.argv else Obs()
    if game == "ac":
        record_ac(board, run, obs)
    else:
        record_beamng(board, run, obs)


if __name__ == "__main__":
    main()
