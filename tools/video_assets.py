"""The pictures the comparison video lays over the footage -> build/video/assets/.

    python tools/video_assets.py

- The games' logos, taken from the games installed on this computer (they are Kunos' and BeamNG's trademarks: they
  stay out of the repository, and the video only names the game it shows with them):
    ac_mark.png            Assetto Corsa's flat white and red mark (content/gui/endRace/logo.png, 296 x 400)
    ac_logo.png            the mark with ASSETTO CORSA under it (content/gui/pauseMenuLogo.png, 256 x 256)
    beamng_logo.svg/.png   BeamNG.drive's wordmark for dark backgrounds, as its photo mode stamps it (vector; the
                           PNG 2824 x 296)
    beamng_mark.svg/.png   its nodes-and-beams mark alone (vector; the PNG 632 x 592)
- The sound icons, drawn here: which side's sound is playing, so the two games' sounds are never heard at once.
    sound_on.svg/.png      a speaker with its sound waves (512 x 512)
    sound_off.svg/.png     the speaker crossed out (512 x 512)
  White with a soft shadow, to read over any footage; the video draws them at SDR white, not the HDR peak.

The SVGs are made into PNGs by Microsoft Edge without a window (any Chromium does: EDGE). The games' folders:
AC_ROOT and BEAMNG_ROOT, else the Steam library on D:.
"""
import os
import shutil
import subprocess
import sys
import tempfile

from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
OUT = os.path.join(ROOT, "build", "video", "assets")
AC_ROOT = os.environ.get("AC_ROOT", r"D:\SteamLibrary\steamapps\common\assettocorsa")
BEAMNG_ROOT = os.environ.get("BEAMNG_ROOT", r"D:\SteamLibrary\steamapps\common\BeamNG.drive")
EDGE = os.environ.get("EDGE", r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe")

AC_FILES = {
    "ac_mark.png": os.path.join("content", "gui", "endRace", "logo.png"),
    "ac_logo.png": os.path.join("content", "gui", "pauseMenuLogo.png"),
}
BEAMNG_LOGO = os.path.join("ui", "ui-vue", "src", "modules", "pause", "views", "photomode", "overlays", "beamngdrive",
                           "logo.svg")
BEAMNG_SCALE = 4                       # the PNGs at 4x the SVG's own units (74 high: 296 px)
BEAMNG_MARK_BOX = "0 0 79 74"          # the nodes and beams, left of the wordmark (the circles' outer edges)

# the sound icons, on a 24-unit grid; one speaker for both, so the two never shift against each other
SPEAKER = '<path d="M3 9.2h3.6L11.4 5v14l-4.8-4.2H3z" fill="white" stroke="white" stroke-width="1.2" ' \
          'stroke-linejoin="round"/>'
WAVES = '<path d="M14.6 9a4.2 4.2 0 0 1 0 6M17.2 6.4a8 8 0 0 1 0 11.2" fill="none" stroke="white" ' \
        'stroke-width="2" stroke-linecap="round"/>'
CROSS = '<path d="M15 9.2l5.6 5.6M20.6 9.2L15 14.8" fill="none" stroke="white" stroke-width="2" ' \
        'stroke-linecap="round"/>'
ICON = """<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 24 24" width="512" height="512">
  <defs><filter id="shadow" x="-30%%" y="-30%%" width="160%%" height="160%%">
    <feDropShadow dx="0" dy="0.3" stdDeviation="0.6" flood-color="black" flood-opacity="0.65"/>
  </filter></defs>
  <g filter="url(#shadow)">%s%s</g>
</svg>
"""
ICON_PX = 512


def render(svg, png, width, height):
    """The SVG file svg as a width x height PNG, transparent round it (Edge, headless)."""
    if not os.path.exists(EDGE):
        sys.exit("no Edge at %s: set EDGE to a Chromium browser" % EDGE)
    with tempfile.TemporaryDirectory() as tmp:
        page = os.path.join(tmp, "page.html")
        with open(page, "w", encoding="utf-8") as f:
            f.write('<!DOCTYPE html><html><body style="margin:0;background:transparent">'
                    '<img src="%s" style="display:block;width:%dpx;height:%dpx"></body></html>'
                    % ("file:///" + os.path.abspath(svg).replace("\\", "/"), width, height))
        shot = os.path.join(tmp, "shot.png")
        subprocess.run([EDGE, "--headless=new", "--disable-gpu", "--hide-scrollbars", "--allow-file-access-from-files",
                        "--default-background-color=00000000", "--window-size=%d,%d" % (width, height),
                        "--user-data-dir=" + os.path.join(tmp, "profile"), "--screenshot=" + shot,
                        "file:///" + page.replace("\\", "/")], check=True, capture_output=True)
        img = Image.open(shot).convert("RGBA")
    assert img.size == (width, height), (png, img.size)
    assert img.getextrema()[3][1] > 0, "%s came out empty" % png
    img.save(png)


def main():
    os.makedirs(OUT, exist_ok=True)
    for name, rel in AC_FILES.items():
        src = os.path.join(AC_ROOT, rel)
        if not os.path.exists(src):
            sys.exit("no %s: set AC_ROOT to Assetto Corsa's folder" % src)
        shutil.copyfile(src, os.path.join(OUT, name))

    src = os.path.join(BEAMNG_ROOT, BEAMNG_LOGO)
    if not os.path.exists(src):
        sys.exit("no %s: set BEAMNG_ROOT to BeamNG.drive's folder" % src)
    with open(src, encoding="utf-8") as f:
        logo = f.read()
    box = 'viewBox="0 0 706 74"'
    assert box in logo, "BeamNG's logo changed: %s" % src
    mark = logo.replace(box, 'viewBox="%s"' % BEAMNG_MARK_BOX)
    for part in ("svg-bng-beamng", "svg-bng-drive"):        # the words: only the nodes and beams are left
        line = next(ln for ln in mark.splitlines() if '<use href="#%s"' % part in ln)
        mark = mark.replace(line + "\n", "")
    for name, text in (("beamng_logo", logo), ("beamng_mark", mark)):
        with open(os.path.join(OUT, name + ".svg"), "w", encoding="utf-8", newline="\n") as f:
            f.write(text)
    render(os.path.join(OUT, "beamng_logo.svg"), os.path.join(OUT, "beamng_logo.png"), 706 * BEAMNG_SCALE,
           74 * BEAMNG_SCALE)
    w, h = (int(v) for v in BEAMNG_MARK_BOX.split()[2:])
    render(os.path.join(OUT, "beamng_mark.svg"), os.path.join(OUT, "beamng_mark.png"), w * 8, h * 8)

    for name, extra in (("sound_on", WAVES), ("sound_off", CROSS)):
        svg = os.path.join(OUT, name + ".svg")
        with open(svg, "w", encoding="utf-8", newline="\n") as f:
            f.write(ICON % (SPEAKER, extra))
        render(svg, os.path.join(OUT, name + ".png"), ICON_PX, ICON_PX)

    for name in sorted(os.listdir(OUT)):
        print("  %-18s %s" % (name, "x".join(map(str, Image.open(os.path.join(OUT, name)).size))
                              if name.endswith(".png") else "vector"))
    print("video assets:", OUT)


if __name__ == "__main__":
    main()
