"""The comparison video, put together from the games' recordings -> build/video/<name>/<title>.mp4.

    python tools/video_compose.py <name> [--preview] [--only N]

It reads build/video/<name>/storyboard.json (tools/video_storyboard.py) and the four takes tools/video_record.py
made (build/video/<name>/takes/{ac,beamng}_{day,night}.json, each naming its OBS recording). For each scene:

- It finds where the scene starts in each recording. OBS's recording timecode, which the takes log, runs ahead of the
  file's frames (by about a second in AC's, by -0.5 to +1 s in BeamNG's). So the scene is found by its camera cut:
  the frame most unlike the one before it, near the logged time. If no cut is clear, it uses the offset of the take's
  other scenes.
- It lays the two games out at the storyboard's size (the 3440 x 1440 recordings at 1.5x):
    split       AC's middle half beside BeamNG's, a line between
    slider      AC's whole picture under BeamNG's, the line between them sweeping across (right to left, then left
                to right in the next, and so on), so the kart is seen in both
    ac, beamng  one game, the whole frame
  Each game's logo goes in its top corner. The sound icon is on the side heard (the scene's sound), crossed out on the
  other.
- It takes that game's sound, faded in and out over a few hundredths of a second so the cuts don't click.

The recordings are HDR (HEVC 10 bit, Rec. 2100 HLG, full range, as OBS records them) and stay so: the video is the
same, at 60 fps, with AAC sound; each side's pixels are its recording's own, scaled. The pictures laid over it
(build/video/assets/, tools/video_assets.py) are made HLG here, at HDR reference white (75 % HLG, 203 nits: ITU-R
BT.2408), not the peak.

The video is named by the storyboard's title, the kart's and the track's versions in it ("Techspeed Kart 0.3.1 @
Techspeed Farroupilha 0.1.0.mp4"), so the videos of different versions stand side by side.

--preview  a quick look: a third of the size (1720 x 720), into build/video/<name>/<title>_preview.mp4
--only N   only scene N (from 1), into build/video/<name>/scenes/; nothing joined

Also written: build/video/<name>/<name>_frames.jpg, the middle of every scene, to look at, and cuts.json, the cuts
found (found again only for a recording that changed).

ffmpeg comes from FFMPEG, else the PATH, else the imageio-ffmpeg package. It encodes with NVIDIA's encoder
(hevc_nvenc) if it can, else libx265.
"""
import json
import os
import shutil
import subprocess
import sys

import cv2
import numpy as np
from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
VIDEO = os.path.join(ROOT, "build", "video")
ASSETS = os.path.join(VIDEO, "assets")

SOURCE = (3440, 1440)         # the recordings
FPS = 60
CUT_BEFORE, CUT_AFTER = 1.5, 2.5   # where to look for a scene's cut round its logged timecode (s)
CUT_MIN = 12.0                # the least change (mean over a small grey picture, 0 to 255) taken for a cut
FADE = 0.04                   # the sound's fade in and out at each scene (s)
SLIDER_FROM, SLIDER_TO = 0.8, 0.2   # the slider's line, as a share of the width: where it starts and ends
HLG_WHITE = 0.26496           # scene light HLG makes 75 % of (HDR reference white, BT.2408)

TAGS = "setparams=range=pc:color_primaries=bt2020:color_trc=arib-std-b67:colorspace=bt2020nc"   # OBS's
LINE_Y = 767                  # the line between the games: grey at 75 % HLG, full range

# where things go on the full-size frame (5160 x 2160), scaled with the frame
MARGIN = 60
AC_LOGO_H = 190
BEAMNG_LOGO_H = 64
ICON_H = 110
GAP = 30
LINE_W = 8

# BT.709 to BT.2020 primaries, on linear light (ITU-R BT.2087)
M709_2020 = np.array([[0.6274, 0.3293, 0.0433],
                      [0.0691, 0.9195, 0.0114],
                      [0.0164, 0.0880, 0.8956]])


def log(msg):
    print(msg, flush=True)


def ffmpeg_exe():
    exe = os.environ.get("FFMPEG") or shutil.which("ffmpeg")
    if exe:
        return exe
    try:
        import imageio_ffmpeg
        return imageio_ffmpeg.get_ffmpeg_exe()
    except ImportError:
        sys.exit("no ffmpeg: put it on the PATH, set FFMPEG, or pip install imageio-ffmpeg")


def run(cmd):
    r = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace", check=False)
    return r.returncode, r.stderr


# --- where each scene starts in a recording -------------------------------------------------------------------------

def small_grey(frame):
    return cv2.resize(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY), (172, 72)).astype(np.float32)


def find_cut(video, timecode):
    """The file time of the sharpest cut near timecode, and how sharp it is."""
    video.set(cv2.CAP_PROP_POS_MSEC, max(0.0, timecode - CUT_BEFORE) * 1000)
    prev, best = None, (0.0, None)
    while True:
        if not video.grab():
            break
        ts = video.get(cv2.CAP_PROP_POS_MSEC) / 1000
        if ts > timecode + CUT_AFTER:
            break
        ok, frame = video.retrieve()
        if not ok:
            break
        g = small_grey(frame)
        if prev is not None:
            d = float(np.abs(g - prev).mean())
            if d > best[0]:
                best = (d, ts)
        prev = g
    return best


def scene_starts_cached(take, cache):
    """scene_starts, kept in cache (a dict, saved by the caller) while the recording and its timecodes are the same:
    finding the cuts decodes minutes of 3440 x 1440 video."""
    key = take["recording"]
    timecodes = [sc["timecode"] for sc in take["scenes"]]
    hit = cache.get(key)
    if hit and hit["timecodes"] == timecodes:
        log("  the cuts found before (%s)" % ", ".join("%.2f s" % s for s in hit["starts"].values()))
        return {int(i): s for i, s in hit["starts"].items()}
    starts = scene_starts(take)
    cache[key] = {"timecodes": timecodes, "starts": {str(i): s for i, s in starts.items()}}
    return starts


def scene_starts(take):
    """{scene index: file time it starts at}, by its camera cut, else by the take's other scenes' offset."""
    video = cv2.VideoCapture(take["recording"])
    if not video.isOpened():
        sys.exit("can't open %s" % take["recording"])
    found, offsets = {}, []
    for sc in take["scenes"]:
        sharp, at = find_cut(video, sc["timecode"])
        found[sc["index"]] = (sc, sharp, at)
        if at is not None and sharp >= CUT_MIN:
            offsets.append(at - sc["timecode"])
    video.release()
    if not offsets:
        sys.exit("no camera cut found in %s" % take["recording"])
    usual = float(np.median(offsets))
    starts = {}
    for index, (sc, sharp, at) in found.items():
        if at is None or sharp < CUT_MIN:
            starts[index] = sc["timecode"] + usual
            log("  %-22s logged %6.2f s  no clear cut (%.0f): %6.2f s, the take's usual offset %+.2f"
                % (sc["name"], sc["timecode"], sharp, starts[index], usual))
        else:
            starts[index] = at
            log("  %-22s logged %6.2f s  cut at %6.2f s  offset %+.2f  (change %.0f)"
                % (sc["name"], sc["timecode"], at, at - sc["timecode"], sharp))
    return starts


# --- the pictures laid over the footage, made HLG -------------------------------------------------------------------

def hlg_oetf(e):
    a, b, c = 0.17883277, 0.28466892, 0.55991073
    e = np.clip(e, 0, 1)
    return np.where(e <= 1 / 12, np.sqrt(3 * e), a * np.log(np.maximum(12 * e - b, 1e-12)) + c)


def hlg_picture(src, dst, height):
    """An sRGB picture with alpha -> a 16 bit PNG of BT.2020 HLG, its white at HDR reference white."""
    im = Image.open(src).convert("RGBA")
    width = max(2, round(im.width * height / im.height))
    im = im.resize((width, height), Image.LANCZOS)
    px = np.asarray(im).astype(np.float64) / 255
    rgb = px[..., :3]
    lin = np.where(rgb <= 0.04045, rgb / 12.92, ((rgb + 0.055) / 1.055) ** 2.4)
    hlg = hlg_oetf(lin @ M709_2020.T * HLG_WHITE)
    out = np.dstack([hlg[..., ::-1], px[..., 3:4]])        # OpenCV's BGRA
    cv2.imwrite(dst, np.round(out * 65535).astype(np.uint16))
    return width, height


def overlays(out_dir, scale):
    """The overlays at this size: {name: (path, width, height)}."""
    os.makedirs(out_dir, exist_ok=True)
    made = {}
    for name, src, h in (("ac_logo", "ac_logo.png", AC_LOGO_H), ("beamng_logo", "beamng_logo.png", BEAMNG_LOGO_H),
                         ("sound_on", "sound_on.png", ICON_H), ("sound_off", "sound_off.png", ICON_H)):
        path = os.path.join(ASSETS, src)
        if not os.path.exists(path):
            sys.exit("no %s: run python tools/video_assets.py" % path)
        dst = os.path.join(out_dir, name + ".png")
        w, h = hlg_picture(path, dst, even(h * scale))
        made[name] = (dst, w, h)
    return made


def even(x):
    return max(2, int(round(x / 2)) * 2)


# --- one scene ------------------------------------------------------------------------------------------------------

def scene_graph(scene, size, pics, slider_n):
    """The filter graph: inputs 0 AC, 1 BeamNG, then the overlays in the order of the list returned.

    The pictures are only scaled, cropped and laid over one another: each side's pixels are the recording's own. Every
    stream is tagged as OBS's recordings are (full range, BT.2020, HLG), the ones made here too, so ffmpeg converts
    none of them on the way."""
    W, H = size
    s = W / 5160
    secs = scene["seconds"]
    show, sound = scene["show"], scene["sound"]
    line_w = even(LINE_W * s)
    prep = "trim=duration=%.4f,setpts=PTS-STARTPTS,fps=%d,%s" % (secs, FPS, TAGS)
    line = ("color=c=black:s=%dx%d:r=%d:d=%.4f,format=yuv420p10le,lutyuv=y=%d:u=512:v=512,%s[line]"
            % (line_w, H, FPS, secs, LINE_Y, TAGS))
    parts = []
    if show == "split":
        half = even(W / 2)
        cw = SOURCE[0] // 2
        for i, tag in ((0, "a"), (1, "b")):
            parts.append("[%d:v]%s,crop=%d:%d:%d:0,scale=%d:%d:flags=lanczos,format=yuv420p10le,%s[%s]"
                         % (i, prep, cw, SOURCE[1], (SOURCE[0] - cw) // 2, half, H, TAGS, tag))
        parts.append("[a][b]hstack=inputs=2[pic]")
        parts.append(line)
        parts.append("[pic][line]overlay=x=%d:y=0:format=yuv420p10[v0]" % (half - line_w // 2))
    elif show == "slider":
        for i, tag in ((0, "a"), (1, "b")):
            parts.append("[%d:v]%s,scale=%d:%d:flags=lanczos,format=yuv420p10le,%s[%s]" % (i, prep, W, H, TAGS, tag))
        p0, p1 = (SLIDER_FROM, SLIDER_TO) if slider_n % 2 == 0 else (SLIDER_TO, SLIDER_FROM)
        # the line's x at time t: eased from p0 to p1 of the width over the scene, on an even pixel (the colour is
        # kept at half the width)
        u = "clip(t/%.4f,0,1)" % secs
        x = "2*floor((%.1f%+.1f*%s*%s*(3-2*%s))/2)" % (p0 * W, (p1 - p0) * W, u, u, u)
        # BeamNG right of the line: its picture from x on (padded, so the crop always fits) laid over AC's at x
        parts.append("[b]pad=%d:%d:0:0,crop=%d:%d:x='%s':y=0[bc]" % (2 * W, H, W, H, x))
        parts.append("[a][bc]overlay=x='%s':y=0:format=yuv420p10[pic]" % x)
        parts.append(line)
        parts.append("[pic][line]overlay=x='%s-%d':y=0:format=yuv420p10[v0]" % (x, line_w // 2))
    elif show in ("ac", "beamng"):
        i = 0 if show == "ac" else 1
        parts.append("[%d:v]%s,scale=%d:%d:flags=lanczos,format=yuv420p10le,%s[v0]" % (i, prep, W, H, TAGS))
    else:
        sys.exit("scene %s: show %r?" % (scene["name"], show))

    # the logos and sound icons: (overlay, x, y)
    margin, gap = round(MARGIN * s), round(GAP * s)
    ac_w, ac_h = pics["ac_logo"][1:]
    bng_w, bng_h = pics["beamng_logo"][1:]
    icon_w, icon_h = pics["sound_on"][1:]
    top = margin
    mid = top + ac_h / 2                          # the logos and icons centred on one line
    places = []
    if show != "beamng":
        places.append(("ac_logo", margin, top))
        places.append(("sound_on" if sound == "ac" else "sound_off", margin + ac_w + gap, mid - icon_h / 2))
    if show != "ac":
        bx = W - margin - bng_w
        places.append(("beamng_logo", bx, mid - bng_h / 2))
        places.append(("sound_on" if sound == "beamng" else "sound_off", bx - gap - icon_w, mid - icon_h / 2))
    inputs = []
    last = "v0"
    for n, (name, px, py) in enumerate(places):
        idx = 2 + n
        inputs.append(pics[name][0])
        parts.append("[%d:v]scale=out_color_matrix=bt2020:out_range=pc,format=yuva444p10le,%s[o%d]" % (idx, TAGS, n))
        parts.append("[%s][o%d]overlay=x=%d:y=%d:format=yuv420p10:shortest=1[v%d]"
                     % (last, n, round(px), round(py), n + 1))
        last = "v%d" % (n + 1)
    parts.append("[%s]format=yuv420p10le,%s[vout]" % (last, TAGS))

    a = 0 if sound == "ac" else 1
    parts.append("[%d:a:0]atrim=duration=%.4f,asetpts=PTS-STARTPTS,aresample=48000,afade=t=in:d=%.3f,"
                 "afade=t=out:st=%.4f:d=%.3f[aout]" % (a, secs, FADE, secs - FADE, FADE))
    return ";".join(parts), inputs


HDR_TAGS = ["-color_primaries", "bt2020", "-color_trc", "arib-std-b67", "-colorspace", "bt2020nc",
            "-color_range", "pc"]
# and in the HEVC stream itself, which players read (the encoder left its primaries and transfer unset once, and the
# video played as SDR: washed out)
HEVC_TAGS = "hevc_metadata=colour_primaries=9:transfer_characteristics=18:matrix_coefficients=9:video_full_range_flag=1"


def encoder_args(name, preview):
    if name == "hevc_nvenc":
        return ["-c:v", "hevc_nvenc", "-preset", "p7", "-tune", "hq", "-rc", "vbr", "-cq", "22" if preview else "16",
                "-b:v", "0", "-profile:v", "main10", "-pix_fmt", "p010le", "-g", str(FPS)]
    return ["-c:v", "libx265", "-preset", "fast" if preview else "slow", "-crf", "22" if preview else "14",
            "-pix_fmt", "yuv420p10le", "-g", str(FPS),
            "-x265-params", "colorprim=bt2020:transfer=arib-std-b67:colormatrix=bt2020nc:range=full:log-level=error"]


def render_scene(ff, encoder, scene, starts, takes, size, pics, slider_n, out, preview):
    run_ = scene["run"]
    ac, bng = takes["ac", run_], takes["beamng", run_]
    t_ac, t_bng = starts["ac", run_][scene["index"]], starts["beamng", run_][scene["index"]]
    graph, overlay_inputs = scene_graph(scene, size, pics, slider_n)
    cmd = [ff, "-hide_banner", "-y",
           "-ss", "%.4f" % t_ac, "-t", "%.4f" % (scene["seconds"] + 0.5), "-i", ac["recording"],
           "-ss", "%.4f" % t_bng, "-t", "%.4f" % (scene["seconds"] + 0.5), "-i", bng["recording"]]
    for p in overlay_inputs:
        cmd += ["-loop", "1", "-framerate", str(FPS), "-i", p]
    cmd += ["-filter_complex", graph, "-map", "[vout]", "-map", "[aout]", "-t", "%.4f" % scene["seconds"]]
    cmd += encoder_args(encoder, preview) + HDR_TAGS + ["-c:a", "pcm_s16le", out]
    return run(cmd)


# --- the whole video ------------------------------------------------------------------------------------------------

def pick_encoder(ff):
    have = subprocess.run([ff, "-hide_banner", "-encoders"], capture_output=True, text=True, encoding="utf-8",
                          errors="replace", check=False).stdout
    if "hevc_nvenc" in have:
        return "hevc_nvenc"
    if "libx265" in have:
        return "libx265"
    sys.exit("this ffmpeg has neither hevc_nvenc nor libx265")


def contact_sheet(path, board, out):
    video = cv2.VideoCapture(path)
    tiles = []
    for sc in board["scenes"]:
        video.set(cv2.CAP_PROP_POS_MSEC, (sc["start"] + sc["seconds"] / 2) * 1000)
        ok, frame = video.read()
        if ok:
            tile = cv2.resize(frame, (860, 360))
            cv2.putText(tile, sc["name"], (12, 340), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
            tiles.append(tile)
    video.release()
    if not tiles:
        return
    while len(tiles) % 2:
        tiles.append(np.zeros_like(tiles[0]))
    rows = [np.hstack(tiles[i:i + 2]) for i in range(0, len(tiles), 2)]
    cv2.imwrite(out, np.vstack(rows))


def main():
    args = sys.argv[1:]
    preview = "--preview" in args
    only = None
    if "--only" in args:
        only = int(args[args.index("--only") + 1])
        args = [a for i, a in enumerate(args) if a != "--only" and (i == 0 or args[i - 1] != "--only")]
    args = [a for a in args if a != "--preview"]
    if len(args) != 1:
        sys.exit(__doc__)
    name = args[0]
    here = os.path.join(VIDEO, name)
    with open(os.path.join(here, "storyboard.json"), encoding="utf-8") as f:
        board = json.load(f)
    size = tuple(board["video"]["size"])
    if preview:
        size = (even(size[0] / 3), even(size[1] / 3))
    scenes = board["scenes"]
    for i, sc in enumerate(scenes):
        sc["index"] = i

    takes, starts = {}, {}
    cache_path = os.path.join(here, "cuts.json")
    cache = {}
    if os.path.exists(cache_path):
        with open(cache_path, encoding="utf-8") as f:
            cache = json.load(f)
    for game in ("ac", "beamng"):
        for run_ in sorted({sc["run"] for sc in scenes}):
            path = os.path.join(here, "takes", "%s_%s.json" % (game, run_))
            if not os.path.exists(path):
                sys.exit("no take %s: python tools/video_record.py %s %s %s" % (path, name, game, run_))
            with open(path, encoding="utf-8") as f:
                takes[game, run_] = json.load(f)
            log("%s %s: %s" % (game, run_, os.path.basename(takes[game, run_]["recording"])))
            starts[game, run_] = scene_starts_cached(takes[game, run_], cache)
    with open(cache_path, "w", encoding="utf-8") as f:
        json.dump(cache, f, indent=1)

    ff = ffmpeg_exe()
    encoder = pick_encoder(ff)
    work = os.path.join(here, "scenes_preview" if preview else "scenes")
    os.makedirs(work, exist_ok=True)
    pics = overlays(os.path.join(work, "overlays"), size[0] / 5160)
    log("%d x %d, %s" % (size[0], size[1], encoder))

    parts, slider_n = [], 0
    for sc in scenes:
        n = sc["index"] + 1
        out = os.path.join(work, "scene_%02d.mkv" % n)
        if only is None or only == n:
            log("scene %d, %s: %s, %s heard, %.0f s" % (n, sc["name"], sc["show"], sc["sound"], sc["seconds"]))
            code, err = render_scene(ff, encoder, sc, starts, takes, size, pics, slider_n, out, preview)
            if code and encoder == "hevc_nvenc":
                log("  hevc_nvenc failed (%s): libx265 instead" % err.strip().splitlines()[-1])
                encoder = "libx265"
                code, err = render_scene(ff, encoder, sc, starts, takes, size, pics, slider_n, out, preview)
            if code:
                sys.exit("ffmpeg failed on scene %d:\n%s" % (n, err[-3000:]))
        if sc["show"] == "slider":
            slider_n += 1
        parts.append(out)
    if only is not None:
        log("written %s" % os.path.join(work, "scene_%02d.mkv" % only))
        return

    listing = os.path.join(work, "scenes.txt")
    with open(listing, "w", encoding="utf-8") as f:
        for p in parts:
            f.write("file '%s'\n" % p.replace("\\", "/"))
    final = os.path.join(here, "%s%s.mp4" % (board["video"].get("title", name), "_preview" if preview else ""))
    code, err = run([ff, "-hide_banner", "-y", "-f", "concat", "-safe", "0", "-i", listing, "-c:v", "copy",
                     "-bsf:v", HEVC_TAGS, "-tag:v", "hvc1", *HDR_TAGS, "-c:a", "aac", "-b:a", "320k", "-movflags", "+faststart", final])
    if code:
        sys.exit("ffmpeg failed joining the scenes:\n%s" % err[-3000:])
    sheet = os.path.join(here, "%s%s_frames.jpg" % (name, "_preview" if preview else ""))
    contact_sheet(final, board, sheet)
    log("written %s (%.0f s), and %s" % (final, sum(sc["seconds"] for sc in scenes), sheet))


if __name__ == "__main__":
    main()
