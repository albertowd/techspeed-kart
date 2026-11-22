"""A reference photo with its paint filtered out, leaving the reflections: the light's white part, min(R, G, B), which
coloured paint keeps dark, contrast-stretched locally so dim highlights on the dark paint show too. The highlights and
creases show where the bodywork's surfaces bend (the livery's shapes don't).

    python tools/dev/photo_reflections.py <photo> <out.jpg> [x0 y0 x1 y1]
"""
import sys, os
import numpy as np
from PIL import Image, ImageFilter
src, out = sys.argv[1], sys.argv[2]
im = Image.open(src).convert("RGB")
if len(sys.argv) > 6:
    im = im.crop(tuple(int(v) for v in sys.argv[3:7]))
a = np.asarray(im).astype(float) / 255
spec = a.min(2)                                      # white part of each pixel: paint colour has no white
sat = a.max(2) - a.min(2)
spec = spec * (1 - 0.6 * np.clip(sat * 3, 0, 1))     # strongly coloured pixels: no highlight
g = Image.fromarray((spec * 255).astype(np.uint8))
# local contrast: divide by a blurred local maximum, so dim reflections on the dark paint show too
blur = np.asarray(g.filter(ImageFilter.GaussianBlur(25))).astype(float) + 6
loc = np.asarray(g).astype(float) / blur
loc = np.clip(loc / np.percentile(loc, 99.5), 0, 1) ** 0.7
o = Image.fromarray((loc * 255).astype(np.uint8))
w = 1100
o = o.resize((w, int(o.size[1] * w / o.size[0])), Image.LANCZOS)
o.save(out, quality=92)
