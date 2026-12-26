"""What the videos are recorded with: OBS (Obs), the game kept in front of the other windows while OBS records the screen
(FrontGuard), and the race.ini Assetto Corsa starts from (RACE_INI). It does nothing on its own: tools/kart_video.py and
the race videos of the tracks' repositories (tools/race_video.py there, which find this repository beside theirs) use
it. A change here reaches all of them.

OBS must be open with its WebSocket server on (Tools, WebSocket Server Settings); its password is read from OBS's own
settings on this computer. Before recording, OBS's picture is checked against the screen itself: if its screen capture
is stuck or black, nothing is recorded.
"""
import atexit
import json
import os
import subprocess
import sys
import time

AC_ROOT = os.environ.get("AC_ROOT", r"D:\SteamLibrary\steamapps\common\assettocorsa")
AC_CFG = os.path.join(os.path.expanduser("~"), "OneDrive", "Documents", "Assetto Corsa", "cfg")
OBS_WS_CONFIG = os.path.join(os.environ.get("APPDATA", ""), "obs-studio", "plugin_config", "obs-websocket",
                             "config.json")

BNG_EXE = "BeamNG.drive.x64.exe"        # the game's process, in Bin64: started directly, not by BeamNG.drive.exe

STEAM_TOAST = 30.0          # s from AC's launch before recording, and at least TOAST_AFTER_FOCUS from bringing it to
TOAST_AFTER_FOCUS = 8.0     # the front: Steam's overlay notice (bottom right, about 5 s once it's in front) gone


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
    the shots it happened in are known (they're to be recorded again)."""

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
    """A test run, nothing recorded; the timecodes are seconds since the run started."""

    def check_capture(self):
        pass

    def start(self):
        self.t0 = time.time()

    def timecode(self):
        return time.time() - self.t0

    def stop(self):
        return None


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


def running(exe):
    out = subprocess.run(["tasklist", "/FI", "IMAGENAME eq " + exe], capture_output=True, text=True,
                         check=False).stdout
    return exe.lower() in out.lower()
