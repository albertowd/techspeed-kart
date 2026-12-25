"""How the kart drives at each AI strength in Assetto Corsa: a race with one kart for each, the strongest in front, and
a table of their laps, stops and pedals, and of the room they leave each other.

    python tools/dev/ac_ai_levels.py [track] [layout] [--levels 100,95,90,85,80,75,70] [--seconds 115]
                                     [--car techspeed_rental_13hp] [--laps 12] [--aggression 0] [--read <csv>]
                                     [--tweak <file.lua>]

AC runs in a window (its race.ini and video.ini are put back after) with an app of its own, taken out after, that
presses Start, hands the player's kart (always 100: AC takes the race's strength for it, and multiplies the others' by
it) to the AI, and every 0.1 s writes each kart's place, speed
and pedals, with what the AI asked of them (the physics script's controllerInputs 3 to 5), to build/ai_levels/. The tool
closes AC's window at the end: killed, it has frozen Windows at the next launch (see CONTRIBUTING.md).
--read makes the table again from such a file, without the game.
"""
import argparse
import csv
import json
import math
import os
import shutil
import statistics
import subprocess
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
AC = os.environ.get("AC_ROOT", r"D:\SteamLibrary\steamapps\common\assettocorsa")
CFG = os.path.join(os.path.expanduser("~"), "OneDrive", "Documents", "Assetto Corsa", "cfg")
APP = os.path.join(AC, "apps", "lua", "techspeed_ai_levels")
OUT = os.path.join(ROOT, "build", "ai_levels")
LOAD_TIMEOUT = 180          # s for the game to load
CLOSE_TIMEOUT = 60          # s for it to close after the run

MANIFEST = """[ABOUT]
NAME = Techspeed AI levels
AUTHOR = techspeed-kart
VERSION = 0.1
DESCRIPTION = Records the AI karts for tools/dev/ac_ai_levels.py, which takes it out after.

[CORE]
LAZY = NONE
"""

LUA = """local conf = JSON.parse(io.load(__dirname .. '/run.json'))
local tweak = conf.tweak and require('tweak')
local started, auto, clock, rows, done, t0 = false, false, 0, {}, false, nil
-- the run done: a file says so, and the tool closes AC's window
local function quit() io.save(conf.out .. '.done', 'done') end
local file = io.open(conf.out, 'w')
ac.log('techspeed_ai_levels: track ' .. ac.getTrackFullID('/'))
if ac.getTrackFullID('/') ~= conf.track then file:close(); done = true; quit() end
file:write('t,car,level,lap,spline,kmh,gas,brake,steer,ask_gas,ask_brake,ask_steer,x,z,out,pit,to_pits\\n')
function script.update(dt)
  local sim = ac.getSim()
  if not auto then auto = true; physics.setCarAutopilot(true) end
  if not started then started = ac.tryToStart(true) end
  if not sim.isSessionStarted then return end
  if t0 == nil then t0 = sim.time end
  local t = (sim.time - t0) / 1000
  local busy = tweak and tweak(t, sim, dt)     -- the run goes on while it returns true
  clock = clock - dt
  if clock <= 0 and not done then
    clock = 0.1
    for i = 0, sim.carsCount - 1 do
      local c, p = ac.getCar(i), ac.getCarPhysics(i)
      local s = p and p.scriptControllerInputs
      file:write(string.format('%.2f,%d,%.3f,%d,%.4f,%.1f,%.2f,%.2f,%.3f,%.2f,%.2f,%.3f,%.1f,%.1f,%d,%d,%d\\n', t, i, c.aiLevel,
        c.lapCount, c.splinePosition, c.speedKmh, c.gas, c.brake, c.steer, s and s[3] or -1, s and s[4] or -1,
        s and s[5] or 0, c.position.x, c.position.z, c.wheelsOutside, c.isInPitlane and 1 or 0, c.isAIGoingToPits and 1 or 0))
    end
  end
  if t > conf.seconds and not done and not busy then
    done = true
    file:close()
    quit()
  end
end
"""

CAR_INI = """[CAR_{i}]
SETUP=
SKIN={skin}
MODEL={model}
MODEL_CONFIG=
BALLAST=0
RESTRICTOR=0
DRIVER_NAME=AI {level}
NATIONALITY=Brazil
NATION_CODE=BRA
AI_LEVEL={level}
AI_AGGRESSION={aggression}
"""

RACE_INI = """[HEADER]
VERSION=2
[RACE]
TRACK={track}
CONFIG_TRACK={layout}
MODEL={car}
MODEL_CONFIG=
SKIN={skin}
CARS={cars}
AI_LEVEL=100
FIXED_SETUP=0
PENALTIES=0
RACE_LAPS={laps}
DRIFT_MODE=0
JUMP_START_PENALTY=0
[SESSION_0]
NAME=Race
TYPE=3
LAPS={laps}
DURATION_MINUTES=0
SPAWN_SET=START
STARTING_POSITION=1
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
    out = subprocess.run(["tasklist", "/FI", "IMAGENAME eq " + exe], capture_output=True, text=True, check=False).stdout
    return exe in out.lower()


def close_window(pid):
    """AC closed as by its window's X. (By CSP's ac.shutdownAssettoCorsa it crashed on the way out, every time, and CSP
    asks about a game that ended abruptly at a later start, which waits for the answer.)"""
    import ctypes
    from ctypes import wintypes
    user32 = ctypes.windll.user32

    def visit(hwnd, _):
        owner = wintypes.DWORD()
        user32.GetWindowThreadProcessId(hwnd, ctypes.byref(owner))
        if owner.value == pid and user32.IsWindowVisible(hwnd):
            user32.PostMessageW(hwnd, 0x0010, 0, 0)              # WM_CLOSE
        return True
    user32.EnumWindows(ctypes.WINFUNCTYPE(wintypes.BOOL, wintypes.HWND, wintypes.LPARAM)(visit), 0)


def windowed(path):
    """video.ini, windowed and small: the desktop stays usable."""
    want = {"FULLSCREEN": "0", "WIDTH": "1280", "HEIGHT": "720"}
    with open(path, encoding="utf-8") as f:
        lines = f.read().splitlines()
    with open(path, "w", encoding="utf-8") as f:
        for line in lines:
            key = line.split("=")[0].strip().upper()
            f.write(("%s=%s" % (key, want[key]) if key in want else line) + "\n")


def run(a, out):
    if running("acs.exe"):
        sys.exit("Assetto Corsa is running already (or stuck closing): close it first")
    if not running("steam.exe"):       # AC would start Steam and its own launcher, which puts its last track in race.ini
        sys.exit("Steam isn't running: open it first")
    skins = os.path.join(AC, "content", "cars", a.car, "skins")
    fleet = sorted(os.listdir(skins))      # each kart its own livery, as far as the build carries them
    skin = fleet[0]
    race, video = os.path.join(CFG, "race.ini"), os.path.join(CFG, "video.ini")
    backups = [(p, p + ".kart_ai_levels_bak") for p in (race, video)]
    os.makedirs(APP, exist_ok=True)
    tweak = ()
    if a.tweak:
        with open(a.tweak, encoding="utf-8") as f:
            tweak = (("tweak.lua", f.read()),)
    conf = {"seconds": a.seconds, "track": a.track + "/" + a.layout, "out": out.replace("\\", "/"), "tweak": bool(a.tweak)}
    for name, text in (("manifest.ini", MANIFEST), ("techspeed_ai_levels.lua", LUA), ("run.json", json.dumps(conf))) + tweak:
        with open(os.path.join(APP, name), "w", encoding="utf-8") as f:
            f.write(text)
    for p, b in backups:
        shutil.copyfile(p, b)
    proc, crashed = None, None
    try:
        with open(race, "w", encoding="utf-8") as f:
            f.write(RACE_INI.format(track=a.track, layout=a.layout, car=a.car, skin=skin, cars=len(a.levels),
                                    laps=a.laps))
            for i, level in enumerate(a.levels):
                f.write(CAR_INI.format(i=i, skin=fleet[i % len(fleet)], model="-" if i == 0 else a.car, level=level,
                                       aggression=a.aggression))
        windowed(video)
        proc = subprocess.Popen([os.path.join(AC, "acs.exe")], cwd=AC)
        t_end = time.time() + LOAD_TIMEOUT
        while proc.poll() is None and not os.path.isfile(out):
            if time.time() > t_end:
                sys.exit("AC hasn't loaded the race in %d s, and is left open: look at its window, CSP may be asking about "
                         "a game that ended abruptly" % LOAD_TIMEOUT)
            time.sleep(1)
        t_end = time.time() + a.seconds + LOAD_TIMEOUT
        while proc.poll() is None and not os.path.isfile(out + ".done") and time.time() < t_end:
            time.sleep(0.5)
        close_window(proc.pid)
        code = proc.wait(timeout=CLOSE_TIMEOUT)
        if code:
            crashed = "AC crashed as it closed (exit code %#x): CSP may ask about it at the next start" % code
    except subprocess.TimeoutExpired:
        print("AC didn't close by itself: killing it. Wait a couple of minutes before launching a game again.")
        subprocess.run(["taskkill", "/PID", str(proc.pid), "/F"], capture_output=True, check=False)
    finally:
        time.sleep(2)
        for p, b in backups:
            shutil.copyfile(b, p)
            os.remove(b)
        shutil.rmtree(APP, ignore_errors=True)
        if os.path.isfile(out + ".done"):
            os.remove(out + ".done")
    return crashed


def table(path, levels):
    """One line for each kart: its laps' times (from the 2nd, the 1st being from the grid), and over the time after the
    first 20 s, its speed, the share of the time stopped, off the track, and how often the AI's
    steering jumps by over 0.3 in 0.1 s (it fights the kart: steady is 0)."""
    cars = {}
    with open(path, encoding="utf-8") as f:
        for r in csv.DictReader(f):
            cars.setdefault(int(r["car"]), []).append({k: float(v) for k, v in r.items()})
    print("AI   laps  lap times (s, from the 2nd)       km/h  slowest  stopped  2+ wheels off  steering flicks/min  mean gas")
    for i, rows in sorted(cars.items()):
        starts = [b["t"] for x, b in zip(rows, rows[1:]) if x["spline"] > 0.9 and b["spline"] < 0.1]
        laps = ["%.1f" % (b - x) for x, b in zip(starts, starts[1:])]
        body = [r for r in rows if r["t"] > 20 and not r["pit"]] or rows
        n = len(body)
        flicks = sum(1 for x, y in zip(body, body[1:]) if abs(y["ask_steer"] - x["ask_steer"]) > 0.3)

        def share(test, body=body, n=n):
            return 100.0 * sum(1 for r in body if test(r)) / n
        print("%-4s %4d  %-32s %5.1f %8.1f %7.1f%% %13.1f%% %20.1f %9.2f" % (
            levels[i] if levels else "%.2f" % rows[0]["level"], len(starts), " ".join(laps[:6]),
            sum(r["kmh"] for r in body) / n, min(r["kmh"] for r in body), share(lambda r: r["kmh"] < 3),
            share(lambda r: r["out"] >= 2), 600.0 * flicks / n,
            sum(r["gas"] for r in body) / n))


def room(path):
    """How much room the karts leave each other: the gap from side to side (centre to centre) while two of them are side
    by side, and how far behind they pull out to pass. From 9 s on, the karts rolling."""
    at = {}
    with open(path, encoding="utf-8") as f:
        for r in csv.DictReader(f):
            at.setdefault(float(r["t"]), {})[int(r["car"])] = (float(r["x"]), float(r["z"]), float(r["kmh"]))
    times = sorted(at)
    gaps, pulls, before = [], [], {}
    for t0, t1 in zip(times, times[1:]):
        karts = {}
        for c, (x, z, kmh) in at[t1].items():
            dx, dz = x - at[t0].get(c, (x, z))[0], z - at[t0].get(c, (x, z))[1]
            d = math.hypot(dx, dz)
            if t1 > 9 and 0.4 < d < 5:                      # moving (and not just put in its pit box)
                karts[c] = (x, z, dx / d, dz / d, kmh)
        for c, (x, z, ux, uz, kmh) in karts.items():
            for o, (ox, oz, vx, vz, okmh) in karts.items():
                if o == c or ux * vx + uz * vz < 0.8:       # itself, or on another stretch of the track
                    continue
                ahead, side = (ox - x) * ux + (oz - z) * uz, abs((ox - x) * uz - (oz - z) * ux)
                if c < o and abs(ahead) < 2 and side < 6:
                    gaps.append(side)
                if kmh > 30 and kmh > okmh + 1 and side < 7:
                    if 0 < ahead < 30 and side > 1.2 >= before.get((c, o), 99):
                        pulls.append(ahead)
                    before[(c, o)] = side
    print("side by side: %.0f s in all%s; pulling out to pass: %d times%s" % (
        len(gaps) / 10, ", %.1f m apart, %.1f at the closest (the kart is 1.4 m wide)" % (statistics.median(gaps), min(gaps))
        if gaps else "", len(pulls), ", from %.0f m behind" % statistics.median(pulls) if pulls else ""))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("track", nargs="?", default="techspeed_taruma")
    p.add_argument("layout", nargs="?", default="rental_2s")
    p.add_argument("--car", default="techspeed_rental_13hp")
    p.add_argument("--levels", type=lambda s: [int(v) for v in s.split(",")], default=[100, 95, 90, 85, 80, 75, 70])
    p.add_argument("--seconds", type=int, default=115)
    p.add_argument("--laps", type=int, default=12)     # under ~10 AC loads ~1 l and the AI heads for the pits
    p.add_argument("--tweak", help="a Lua file to try something on the AI: returns function(t, sim, dt), run every frame")
    p.add_argument("--aggression", type=int, default=0)     # Content Manager's AI aggression, 0 to 100
    p.add_argument("--read")
    a = p.parse_args()
    if a.read:
        table(a.read, None)
        room(a.read)
        return
    os.makedirs(OUT, exist_ok=True)
    out = os.path.join(OUT, "%s_%s_%s.csv" % (time.strftime("%m%d_%H%M%S"), a.track, a.layout))
    crashed = run(a, out)
    if not os.path.isfile(out):
        sys.exit("nothing recorded: did AC load, with CSP's Lua apps on?")
    print(out)
    table(out, a.levels)
    room(out)
    if crashed:
        sys.exit(crashed)


if __name__ == "__main__":
    main()
