"""Trace a livery off a reference photo: every point of a part's printed face is projected through the photo's fitted
camera (tools/dev/photo_match.py) and the paint's colour read there, sorted into the livery's colours. The result is the
part's paint in its own panel coordinates, ragged as a trace is: the guide textures.py's curves are drawn after
(textures._photo_points).

    python tools/dev/photo_paint.py [variant]   -> source/paint/<variant>_<panel>.png  (+ build/renders/match/paint/*)

Both halves of the nose are seen from the front shot; each point takes the half that faces the camera better and its
livery is made symmetric that way (the front panel's isn't symmetric). Glare (white, unsaturated) and the parts in
front (black tubes) read as black.
"""
import glob
import json
import os
import sys

import numpy as np
from PIL import Image, ImageFilter

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.dirname(HERE))
import kart_model as km  # noqa: E402
import photo_match as pm  # noqa: E402
import photo_triangulate as pt  # noqa: E402

ROOT = pm.ROOT
PX_PER_M = 1200                     # trace resolution
# the livery's colours (index: rgb); 0 is the base black, which the logos and text go over
PALETTE = {0: (16, 16, 18), 1: (222, 34, 26), 2: (240, 92, 26), 3: (250, 184, 96), 4: (244, 194, 64)}
NAMES = {0: "black", 1: "red", 2: "orange", 3: "pale", 4: "yellow"}


def classify(rgb):
    """Photo pixels (n, 3) 0..1 -> palette index: by hue where the paint is saturated and lit, black otherwise."""
    mx, mn = rgb.max(1), rgb.min(1)
    sat = (mx - mn) / np.maximum(mx, 1e-6)
    r, g, b = rgb[:, 0], rgb[:, 1], rgb[:, 2]
    hue = np.degrees(np.arctan2(np.sqrt(3) * (g - b), 2 * r - g - b)) % 360
    out = np.zeros(len(rgb), int)
    paint = (sat > 0.45) & (mx > 0.35)
    out[paint & ((hue < 13) | (hue > 340))] = 1
    out[paint & (hue >= 13) & (hue < 26)] = 2
    out[paint & (hue >= 26) & (hue < 40)] = 3
    out[paint & (hue >= 40) & (hue < 70)] = 4
    return out


def _fill_specks(out, max_area=1500):
    """Small islands (under max_area texels, not touching the border) take the colour round them: the stud, the logo's
    bits and glare left in the paint."""
    H, W = out.shape
    seen = np.zeros_like(out, bool)
    for y0 in range(H):
        for x0 in range(W):
            if seen[y0, x0]:
                continue
            c = out[y0, x0]
            stack, comp, edge, border = [(y0, x0)], [], {}, False
            seen[y0, x0] = True
            while stack:
                y, x = stack.pop()
                comp.append((y, x))
                for yy, xx in ((y + 1, x), (y - 1, x), (y, x + 1), (y, x - 1)):
                    if not (0 <= yy < H and 0 <= xx < W):
                        border = True
                        continue
                    if out[yy, xx] == c:
                        if not seen[yy, xx]:
                            seen[yy, xx] = True
                            stack.append((yy, xx))
                    else:
                        edge[out[yy, xx]] = edge.get(out[yy, xx], 0) + 1
            ys, xs = zip(*comp)
            long_ = max(max(ys) - min(ys), max(xs) - min(xs)) + 1
            # (blobs only: a thin stroke, long for its area, is paint)
            if len(comp) < max_area and not border and edge and long_ * long_ < 4 * len(comp):
                fill = max(edge, key=edge.get)
                out[list(ys), list(xs)] = fill


def faces_uv(variant, part):
    """The part's front-face quads as (corners 3D world (n, 4, 3), corners (u, v) (n, 4, 2)), and its panel ranges."""
    sc = km.build(variant)
    M = sc.world(next(p.node for p in sc.parts if p.name == part))
    p = next(p for p in sc.parts if p.name == part)
    v = np.c_[p.mesh.verts, np.ones(len(p.mesh.verts))] @ M.T
    if part == "nose":
        pn = sc.panels["nose"]
        rows = np.array(pn["rows"])
        # the loft: sections across x, each the dense profile (every third point is a livery row)
        k = (len(rows) - 1) * 3 + 1
        nsec = len(p.mesh.verts) // k
        sec = v[: nsec * k, :3].reshape(nsec, k, 3)
        vrow = np.interp(np.arange(k) / 3.0, np.arange(len(rows)), rows)
        quads, uvs = [], []
        for i in range(nsec - 1):
            for j in range(9, k - 1):                 # from the wing's top inner edge down (not the lip's inner face)
                q = [sec[i, j], sec[i + 1, j], sec[i + 1, j + 1], sec[i, j + 1]]
                quads.append(q)
                uvs.append([(-q[0][0], vrow[j]), (-q[1][0], vrow[j]), (-q[2][0], vrow[j + 1]), (-q[3][0], vrow[j + 1])])
        return np.array(quads), np.array(uvs), pn["u"], pn["v"]
    pp = sc.panels["panel"]
    s_ = np.array([a for a, _ in pp["width"]])
    k = 36
    sec = v[:, :3].reshape(-1, k, 3)
    nf = (k - 2) // 2
    quads, uvs = [], []
    for i in range(len(sec) - 1):
        for j in range(nf - 1):
            q = [sec[i, j], sec[i + 1, j], sec[i + 1, j + 1], sec[i, j + 1]]
            quads.append(q)
            uvs.append([(-q[0][0], s_[i]), (-q[1][0], s_[i + 1]), (-q[2][0], s_[i + 1]), (-q[3][0], s_[i])])
    return np.array(quads), np.array(uvs), pp["u"], pp["v"]


# the close studio 3/4 shot from ahead and right (a long lens), for the tops of the nose's wings, which the front shot
# sees edge on; fitted to the protector's front bolts, the front panel's stud and strap bolt, TECHSPEED's ends, the near wing's logo
# and the far wing's tip (its lens fixed: free, the fit ran off to an orthographic view)
pm.VIEWS["nose34"] = dict(photo="514364006", guess=((0.9, 1.9, 0.55), (0.0, 0.9, 0.25)), pts=[
    ((703.6, 695), (0.072, 1.072, 0.09)), ((753.6, 695), (0.023, 1.072, 0.09)), ((800, 691), (-0.023, 1.072, 0.09)),
    ((846, 688), (-0.072, 1.072, 0.09)), ((680, 399), (0.0, 0.855, 0.33)), ((550, 631), (0.2, 1.004, 0.142)),
    ((943, 620), (-0.2, 1.004, 0.142)), ((366, 172), (0.14, 0.517, 0.49)),
    ((130, 545), (0.477, 0.795, 0.217)), ((1078, 410), (-0.575, 0.72, 0.288))], f=4000)


def _samples(quads, uvs, view, n_sub, keep=None):
    """The part's surface sampled n_sub x n_sub a quad and read in one photo: (uv, facing, colour); keep(points) masks
    the samples that photo may be used for (its near side, not hidden)."""
    v = pm.VIEWS[view]
    path = glob.glob(os.path.join(ROOT, "references", "rental", v["photo"] + "*.jpg"))[0]
    photo = Image.open(path).convert("RGB")
    W0, H0 = photo.size
    size = (int(pm.GRID_W), int(round(H0 * pm.GRID_W / W0)))
    cam = pt.cameras([view])[view][0]
    img = np.asarray(photo).astype(float) / 255
    a = np.linspace(0, 1, n_sub)
    A, B = np.meshgrid(a, a)
    A, B = A.ravel(), B.ravel()
    wts = np.stack([(1 - A) * (1 - B), A * (1 - B), A * B, (1 - A) * B], 1)        # bilinear over the quad's corners
    P = np.einsum("sc,qcd->qsd", wts, quads).reshape(-1, 3)
    UV = np.einsum("sc,qcd->qsd", wts, uvs).reshape(-1, 2)
    # facing: the quad's normal against the view
    n = np.cross(quads[:, 2] - quads[:, 0], quads[:, 3] - quads[:, 1])
    n /= np.linalg.norm(n, axis=1)[:, None]
    to_cam = cam["C"] - quads.mean(1)
    to_cam /= np.linalg.norm(to_cam, axis=1)[:, None]
    facing = np.repeat(np.abs((n * to_cam).sum(1)), n_sub * n_sub)
    pc = (P - cam["C"]) @ cam["R"]
    px = size[0] / 2 + cam["f"] * pc[:, 0] / -pc[:, 2]
    py = size[1] / 2 - cam["f"] * pc[:, 1] / -pc[:, 2]
    ix = np.clip((px * W0 / size[0]).astype(int), 0, W0 - 1)
    iy = np.clip((py * H0 / size[1]).astype(int), 0, H0 - 1)
    ok = (px >= 0) & (px < size[0]) & (py >= 0) & (py < size[1])
    if keep is not None:
        ok &= keep(P)
    return UV[ok], facing[ok], classify(img[iy[ok], ix[ok]])


def trace(variant, part, views=(("front", None),), n_sub=24, symmetric=True):
    quads, uvs, ur, vr = faces_uv(variant, part)
    Wt, Ht = int((ur[1] - ur[0]) * PX_PER_M), int((vr[1] - vr[0]) * PX_PER_M)
    # each texel keeps the sample that faced its camera best, from every photo and either half (u and its mirror -u)
    best = np.full((Ht, Wt), -1.0)
    out = np.zeros((Ht, Wt), int)
    for view, keep in views:
        UV, facing, col = _samples(quads, uvs, view, n_sub, keep)
        tu = np.clip(((UV[:, 0] - ur[0]) / (ur[1] - ur[0]) * (Wt - 1)).round().astype(int), 0, Wt - 1)
        tv = np.clip(((1 - (UV[:, 1] - vr[0]) / (vr[1] - vr[0])) * (Ht - 1)).round().astype(int), 0, Ht - 1)
        order = np.argsort(facing)
        for mirror in ((False, True) if symmetric else (False,)):
            uu = (Wt - 1 - tu) if mirror else tu
            best_m = np.full_like(best, -1.0)
            best_m[tv[order], uu[order]] = facing[order]
            out_m = np.zeros_like(out)
            out_m[tv[order], uu[order]] = col[order]
            better = best_m > best
            out = np.where(better, out_m, out)
            best = np.maximum(best, best_m)
    # holes (texels no sample landed on) from their neighbours, then each colour's edge smoothed
    known = best >= 0
    for _ in range(6):
        if known.all():
            break
        for c in PALETTE:
            m = Image.fromarray(((out == c) & known).astype(np.uint8) * 255).filter(ImageFilter.MaxFilter(3))
            fill = (np.asarray(m) > 0) & ~known
            out[fill] = c
            known = known | fill
    stack = []
    for c in PALETTE:
        m = Image.fromarray((out == c).astype(np.uint8) * 255).filter(ImageFilter.MedianFilter(5))
        stack.append(np.asarray(m.filter(ImageFilter.GaussianBlur(2.5))).astype(float))
    out = np.argmax(np.stack(stack), 0)
    _fill_specks(out)
    rgb = np.zeros((Ht, Wt, 3), np.uint8)
    for c, v_ in PALETTE.items():
        rgb[out == c] = v_
    return Image.fromarray(rgb), dict(u=list(ur), v=list(vr))


def _drop_islands(im, min_area):
    """Paint islands (any colours touching each other) under min_area texels turned black: glare and the Velopark logo's
    star read as paint on the nose's wings (above the logo, at the wing's end)."""
    a = np.asarray(im).copy()
    paint = np.abs(a.astype(int) - np.array(PALETTE[0])).sum(2) > 30
    H, W = paint.shape
    seen = np.zeros_like(paint)
    for y0, x0 in zip(*np.nonzero(paint)):
        if seen[y0, x0]:
            continue
        stack, comp = [(y0, x0)], []
        seen[y0, x0] = True
        while stack:
            y, x = stack.pop()
            comp.append((y, x))
            for yy, xx in ((y + 1, x), (y - 1, x), (y, x + 1), (y, x - 1)):
                if 0 <= yy < H and 0 <= xx < W and paint[yy, xx] and not seen[yy, xx]:
                    seen[yy, xx] = True
                    stack.append((yy, xx))
        if len(comp) < min_area:
            ys, xs = zip(*comp)
            a[list(ys), list(xs)] = PALETTE[0]
    return Image.fromarray(a)


def main():
    variant = sys.argv[1] if len(sys.argv) > 1 else "rental"
    out_dir = os.path.join(ROOT, "source", "paint")
    os.makedirs(out_dir, exist_ok=True)
    meta = {}
    # (the nose's livery is the same both sides; the front panel's is not)
    # (the front shot only: the 3/4 one's camera fits to ~13 px and put the wing's band ~2 cm off the front shot's;
    # "nose34" is kept for a better fit later, its near wing only: the panel hides the rest)
    nose_views = (("front", None),)
    for part, key, sym, views in (("nose", "nose", True, nose_views), ("front_panel", "panel", False, (("front", None),))):
        im, rng = trace(variant, part, views, symmetric=sym)
        if key == "nose":
            im = _drop_islands(im, 6000)
        fn = "%s_%s.png" % (variant, key)
        im.save(os.path.join(out_dir, fn))
        meta[key] = dict(rng, file=fn)
        print("wrote", fn, im.size)
    with open(os.path.join(out_dir, "%s.json" % variant), "w", encoding="utf-8") as fh:
        json.dump(meta, fh, indent=1)


if __name__ == "__main__":
    main()
