"""Fit the VGGT point cloud (tools/dev/photo_recon.py) to the source model with a scaled rigid transform (trimmed ICP
on the model's surface points), then cut both at fore-aft stations to compare their sections.

    .venv/Scripts/python tools/dev/recon_align.py [cloud.ply] [--sections y1,y2,...]
        -> build/recon/aligned.npy           the cloud in model coordinates (x right, y forward, z up, metres)
           build/recon/sections.jpg          cloud (black) and model (red) sections at each station, real y
"""
import math
import os
import sys

import numpy as np
from PIL import Image, ImageDraw

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
import kart_model as km  # noqa: E402
import bpy  # noqa: E402,F401  (loads mathutils)
from mathutils.kdtree import KDTree  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(HERE))
RECON = os.path.join(ROOT, "build", "recon")


def load_cloud(path):
    with open(path, encoding="ascii") as fh:
        while fh.readline().strip() != "end_header":
            pass
        a = np.loadtxt(fh)
    P = a[:, :3]
    # VGGT's frame is the first photo's camera (the studio side shot from the kart's right): x forward, y down, z into
    K = np.c_[-P[:, 2], P[:, 0], -P[:, 1]]
    lo, hi = np.percentile(K, [0.5, 99.5], axis=0)
    m = np.all((K > lo) & (K < hi), 1)
    return K[m], a[m, 3:6].astype(np.uint8)


def model_points(sc, step=0.01):
    """Points on every exported part's surface (faces' corners and centres), in BODY-world coordinates."""
    out, names = [], []
    for p in sc.parts:
        if p.hidden:
            continue
        M = sc.world(p.node)
        V = (np.c_[p.mesh.verts, np.ones(len(p.mesh.verts))] @ M.T)[:, :3]
        C = np.array([V[list(f)].mean(0) for f in p.mesh.faces])
        pts = np.r_[V, C]
        out.append(pts)
        names += [p.name] * len(pts)
    return np.vstack(out), np.array(names)


def tree(P):
    t = KDTree(len(P))
    for i, p in enumerate(P):
        t.insert(p, i)
    t.balance()
    return t


def similarity(A, B):
    """Scale s, rotation R, translation t minimising |s R A + t - B| (Umeyama)."""
    ma, mb = A.mean(0), B.mean(0)
    A0, B0 = A - ma, B - mb
    U, S, Vt = np.linalg.svd(B0.T @ A0 / len(A))
    D = np.eye(3)
    if np.linalg.det(U @ Vt) < 0:
        D[2, 2] = -1
    R = U @ D @ Vt
    s = np.trace(np.diag(S) @ D) / (A0 ** 2).sum(1).mean()
    return s, R, mb - s * R @ ma


def main():
    args = sys.argv[1:]
    path = next((a for a in args if a.endswith(".ply")), os.path.join(RECON, "kart1_wide.ply"))
    K, C = load_cloud(path)
    sc = km.build("rental")
    M, names = model_points(sc)
    # start: the cloud's extent fore and aft on the model's (protector to protector), centres together
    s = (M[:, 1].max() - M[:, 1].min()) / (np.percentile(K[:, 1], 99.5) - np.percentile(K[:, 1], 0.5))
    R, t = np.eye(3), np.median(M, 0) - s * np.median(K, 0)
    tm = tree(M)
    for it in range(40):
        X = (s * K @ R.T) + t
        sub = X[:: max(1, len(X) // 40000)]
        d, q = [], []
        for p in sub:
            co, idx, dist = tm.find(p)
            d.append(dist)
            q.append(co)
        d, q = np.array(d), np.array(q)
        keep = d < np.percentile(d, 70)                # trimmed: the floor, backdrop and noise drop out
        ds, dR, dt = similarity(sub[keep], q[keep])
        s, R, t = ds * s, dR @ R, ds * dR @ t + dt
        if it % 10 == 0 or it == 39:
            print("iter %2d  median %.1f mm  scale %.4f" % (it, np.median(d[keep]) * 1000, s))
    X = (s * K @ R.T) + t
    np.save(os.path.join(RECON, "aligned.npy"), np.c_[X, C])
    # sections
    st = next((a.split(",") for a in args[args.index("--sections") + 1:args.index("--sections") + 2]), None) \
        if "--sections" in args else None
    stations = [float(v) for v in st] if st else [0.30, 0.15, 0.0, -0.10, -0.20, -0.30, -0.45, -0.60]
    tiles = []
    for yr in stations:
        y = float(yr)
        cs = X[np.abs(X[:, 1] - y) < 0.008]
        ms = M[np.abs(M[:, 1] - y) < 0.004]
        W, H, S_ = 560, 260, 380.0
        im = Image.new("RGB", (W, H), "white")
        d_ = ImageDraw.Draw(im)
        to = lambda x, z: (W / 2 + x * S_, H - 10 - z * S_)      # noqa: E731
        for gx in np.arange(-0.7, 0.71, 0.1):
            d_.line([to(gx, 0), to(gx, 0.6)], fill=(225, 225, 225))
        for gz in np.arange(0, 0.61, 0.1):
            d_.line([to(-0.7, gz), to(0.7, gz)], fill=(225, 225, 225))
        for p in cs:
            d_.point(to(p[0], p[2]), fill=(0, 0, 0))
        for p in ms:
            d_.point(to(p[0], p[2]), fill=(230, 30, 30))
        d_.text((6, 4), "real y %+.2f" % y, fill=(0, 0, 200))
        tiles.append(im)
    cols = 2
    sheet = Image.new("RGB", (cols * 560, ((len(tiles) + 1) // 2) * 260), "white")
    for k, im in enumerate(tiles):
        sheet.paste(im, ((k % cols) * 560, (k // cols) * 260))
    sheet.save(os.path.join(RECON, "sections.jpg"), quality=90)
    print("wrote", os.path.join(RECON, "sections.jpg"))


if __name__ == "__main__":
    main()
