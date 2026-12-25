"""A GIF of the karts racing in Assetto Corsa, at its highest graphics settings, for the releases and the mod's page.

    python tools/dev/ac_gif.py film <shots.lua> <folder> [track] [layout] [--car techspeed_rental_13hp_christmas]
                               [--levels 100,99,98,97,96] [--seconds 60] [--laps 12]
    python tools/dev/ac_gif.py make <folder> <out.gif> --cuts 12.0-15.0,31.5-34.0 [--width 640] [--fps 17]
                               [--colors 160] [--crop 16:9]

film: a race as tools/dev/ac_ai_levels.py runs it (AI karts), with the camera in the Lua file: it returns
function(t, sim, dt, shoot), run every frame, and calls shoot(name) for a picture of that frame. They are named
<milliseconds>_<name>.jpg by the race's clock, so the GIF runs at an even speed even if AC doesn't.
make: the GIF, from the pictures between the cuts' times (s), scaled down, a little brighter and with
the road's grain smoothed (grain is what makes a GIF big). A GIF counts its pictures' time in hundredths of a second,
so the fps is rounded to one it can keep (25, 20, 16.7, 14.3, 12.5).

The screen is the player's own (full screen, if that's how AC is set). While it films, the filter is Pure's plain one and
CSP's HDR is off, as pictures of an HDR screen are burnt out; the player's settings are put back after.
"""
import argparse
import glob
import os
import shutil
import subprocess
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import ac_ai_levels as race  # noqa: E402

# AC's highest settings
VIDEO = {"WORLD_DETAIL": "5", "SHADOW_MAP_SIZE": "4096",
         "ANISOTROPIC": "16", "AASAMPLES": "4", "FXAA": "1", "FILTER": "pure", "QUALITY": "5", "GLARE": "5", "DOF": "5",
         "RAYS_OF_GOD": "1", "HEAT_SHIMMER": "1", "SMOKE": "5", "FACES_PER_FRAME": "6", "SIZE": "2048", "VSYNC": "0"}

# AC's own screenshots take most of a second each, so the pictures are kept in the graphics card's memory (3.7 MB each)
# and written after the race
SHOOT = """local shots = (function()
%s
end)()
local WIDE, SECONDS = 1280, %d
local kept, saved = {}, 0
-- the screen scaled down, each pixel the mean of 16 points of it
local SMALLER = [[float4 main(PS_IN pin) {
  float4 sum = 0;
  for (int x = 0; x < 4; x++) for (int y = 0; y < 4; y++)
    sum += txScreen.SampleLevel(samLinear, pin.Tex + (float2(x, y) / 4 - 0.375) * gPixel, 0);
  return float4(sum.rgb / 16, 1);
}]]
return function(t, sim, dt)
  if t > SECONDS then
    for _ = 1, 4 do
      local k = kept[saved + 1]
      if not k then return false end
      k.canvas:save('%s/' .. k.name, ac.ImageFormat.JPG)
      k.canvas:dispose()
      saved = saved + 1
    end
    return true
  end
  shots(t, sim, dt, function(name)
    local size = vec2(WIDE, math.floor(WIDE * sim.windowHeight / sim.windowWidth + 0.5))
    local canvas = ui.ExtraCanvas(size)
    canvas:updateWithShader({textures = {txScreen = 'dynamic::screen'}, values = {gPixel = vec2(1 / size.x, 1 / size.y)},
                             shader = SMALLER})
    kept[#kept + 1] = {canvas = canvas, name = string.format('%%07d_%%s.jpg', t * 1000, name)}
  end)
  return true
end
"""


def best_settings(path):
    with open(path, encoding="utf-8") as f:
        lines = f.read().splitlines()
    with open(path, "w", encoding="utf-8") as f:
        for line in lines:
            key = line.split("=")[0].strip().upper()
            f.write(("%s=%s" % (key, VIDEO[key]) if key in VIDEO else line) + "\n")


def film(a):
    folder = os.path.abspath(a.folder)
    os.makedirs(folder, exist_ok=True)
    if glob.glob(os.path.join(folder, "*.jpg")):
        sys.exit("%s has pictures already: give a new folder" % folder)
    with open(a.shots, encoding="utf-8") as f:
        text = SHOOT % (f.read(), a.seconds, folder.replace("\\", "/"))
    a.tweak = os.path.join(folder, "shots.lua")
    with open(a.tweak, "w", encoding="utf-8") as f:
        f.write(text)
    race.windowed = best_settings
    screen = os.path.join(race.CFG, "extension", "dxgi_tweaks.ini")
    backup = screen + ".kart_gif_bak"
    had = os.path.isfile(screen)
    if had:
        shutil.copyfile(screen, backup)
    try:
        with open(screen, "w", encoding="utf-8") as f:
            f.write("[HDR]\nENABLED=0\n")
        crashed = race.run(a, os.path.join(folder, "race.csv"))
    finally:
        if had:
            shutil.copyfile(backup, screen)
            os.remove(backup)
        else:
            os.remove(screen)
    print("%d pictures in %s" % (len(glob.glob(os.path.join(folder, "*.jpg"))), folder))
    if crashed:
        sys.exit(crashed)


def make(a):
    from imageio_ffmpeg import get_ffmpeg_exe
    pictures = sorted((int(os.path.basename(p).split("_")[0]) / 1000, p) for p in glob.glob(os.path.join(a.folder, "*.jpg")))
    a.fps = 100 / round(100 / a.fps)
    chosen, worst = [], 0.0
    for cut in a.cuts.split(","):
        start, end = (float(v) for v in cut.split("-"))
        for i in range(round((end - start) * a.fps)):
            t = start + i / a.fps
            at, path = min(pictures, key=lambda p, t=t: abs(p[0] - t))
            worst = max(worst, abs(at - t))
            chosen.append(path)
    listing = os.path.join(a.folder, "frames.txt")
    with open(listing, "w", encoding="utf-8") as f:
        for p in chosen:
            f.write("file '%s'\nduration %.5f\n" % (os.path.abspath(p).replace("\\", "/"), 1 / a.fps))
    w, h = (int(v) for v in a.crop.split(":"))
    graph = ("crop='min(iw,ih*{w}/{h})':'min(ih,iw*{h}/{w})',eq=gamma=1.18:saturation=1.12,"
             "scale={width}:-2:flags=lanczos,hqdn3d=3:3:5:5,fps={fps},split[a][b];"
             "[a]palettegen=max_colors={colors}:stats_mode=full[p];[b][p]paletteuse=dither=bayer:bayer_scale=5:"
             "diff_mode=rectangle").format(w=w, h=h, width=a.width, fps=a.fps, colors=a.colors)
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    subprocess.run([get_ffmpeg_exe(), "-y", "-loglevel", "error", "-f", "concat", "-safe", "0", "-i", listing,
                    "-filter_complex", graph, a.out], check=True)
    print("%s: %d frames, %.1f s, %.1f MB; the pictures at most %.0f ms off their time" % (
        a.out, len(chosen), len(chosen) / a.fps, os.path.getsize(a.out) / 1e6, worst * 1000))


def main():
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="what", required=True)
    f = sub.add_parser("film")
    f.add_argument("shots")
    f.add_argument("folder")
    f.add_argument("track", nargs="?", default="techspeed_taruma")
    f.add_argument("layout", nargs="?", default="rental_2s")
    f.add_argument("--car", default="techspeed_rental_13hp_christmas")
    f.add_argument("--levels", type=lambda s: [int(v) for v in s.split(",")], default=[100, 99, 98, 97, 96])
    f.add_argument("--seconds", type=int, default=60)
    f.add_argument("--laps", type=int, default=12)
    f.add_argument("--aggression", type=int, default=95)
    m = sub.add_parser("make")
    m.add_argument("folder")
    m.add_argument("out")
    m.add_argument("--cuts", required=True)
    m.add_argument("--width", type=int, default=640)
    m.add_argument("--fps", type=float, default=17)
    m.add_argument("--colors", type=int, default=160)
    m.add_argument("--crop", default="16:9")
    a = p.parse_args()
    film(a) if a.what == "film" else make(a)


if __name__ == "__main__":
    main()
