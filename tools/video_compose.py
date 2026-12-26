"""What the videos are cut together with: ffmpeg and its encoder, and words and pictures made HLG to lie over HDR
footage. It does nothing on its own: tools/kart_video.py and the race videos of the tracks' repositories
(tools/race_video.py there, which find this repository beside theirs) use it. A change here reaches all of them.

The recordings are HDR (HEVC 10 bit, Rec. 2100 HLG, full range, as OBS records them) and stay so. The pictures laid over
them are made HLG here, at HDR reference white (75 % HLG, 203 nits: ITU-R BT.2408), not the peak.

ffmpeg comes from FFMPEG, else the PATH, else the imageio-ffmpeg package. It encodes with NVIDIA's encoder
(hevc_nvenc) if it can, else libx265.
"""
import os
import shutil
import subprocess
import sys

import cv2
import numpy as np
from PIL import Image

FPS = 60
HLG_WHITE = 0.26496           # scene light HLG makes 75 % of (HDR reference white, BT.2408)

TAGS = "setparams=range=pc:color_primaries=bt2020:color_trc=arib-std-b67:colorspace=bt2020nc"   # OBS's

# BT.709 to BT.2020 primaries, on linear light (ITU-R BT.2087)
M709_2020 = np.array([[0.6274, 0.3293, 0.0433],
                      [0.0691, 0.9195, 0.0114],
                      [0.0164, 0.0880, 0.8956]])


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


def pick_encoder(ff):
    have = subprocess.run([ff, "-hide_banner", "-encoders"], capture_output=True, text=True, encoding="utf-8",
                          errors="replace", check=False).stdout
    if "hevc_nvenc" in have:
        return "hevc_nvenc"
    if "libx265" in have:
        return "libx265"
    sys.exit("this ffmpeg has neither hevc_nvenc nor libx265")
