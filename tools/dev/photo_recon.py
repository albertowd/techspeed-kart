"""Reconstruct the kart as a point cloud from the studio photos with VGGT (Meta's feed-forward 3D reconstruction from a
few uncalibrated images), to measure the bodywork against.

Runs in its own environment (PyTorch + the VGGT repo in build/recon, kept out of the project's .venv):

    build/recon/venv/Scripts/python tools/dev/photo_recon.py [--wide] [--conf 50]
        -> build/recon/kart1.ply          the points, coloured, background and low-confidence points dropped
           build/recon/kart1_cameras.json each photo's camera (world-to-camera 3x4, intrinsics), VGGT's frame and scale

VGGT's frame is the first photo's camera and its scale arbitrary: align it to the model before measuring.
"""
import glob
import json
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
RECON = os.path.join(ROOT, "build", "recon")
sys.path.insert(0, os.path.join(RECON, "vggt"))

import torch  # noqa: E402
from PIL import Image  # noqa: E402
from vggt.models.vggt import VGGT  # noqa: E402
from vggt.utils.load_fn import load_and_preprocess_images  # noqa: E402
from vggt.utils.pose_enc import pose_encoding_to_extri_intri  # noqa: E402

# the studio shots of kart 1 (v2, the green cone filter, white backdrop): one kart, one light
STUDIO = ["514414380", "514404460", "514401612", "514279908", "514364006", "514395578", "514248494", "514415967",
          "514252952", "515336126", "515631146", "515250929", "515768936", "514400663", "515330967", "515935974",
          "515417588"]


WIDE = ["514414380", "514404460", "514401612", "514279908", "514364006", "514395578", "514248494", "514415967"]


def main():
    args = sys.argv[1:]
    global STUDIO
    if "--wide" in args:                         # only the shots with the whole kart in them
        STUDIO = WIDE
    conf_pct = float(args[args.index("--conf") + 1]) if "--conf" in args else 50.0
    files = [glob.glob(os.path.join(ROOT, "references", "rental", p + "*.jpg"))[0] for p in STUDIO]
    dev = "cuda"
    model = VGGT.from_pretrained("facebook/VGGT-1B").to(dev).eval()
    images = load_and_preprocess_images(files).to(dev)            # (S, 3, H, W), 518 wide
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        pred = model(images)
    extr, intr = pose_encoding_to_extri_intri(pred["pose_enc"], images.shape[-2:])
    pts = pred["world_points"][0].float().cpu().numpy()          # (S, H, W, 3)
    conf = pred["world_points_conf"][0].float().cpu().numpy()    # (S, H, W)
    col = images.permute(0, 2, 3, 1).float().cpu().numpy()       # (S, H, W, 3) 0..1
    # the backdrop: bright and grey (the kart is dark or saturated)
    mx, mn = col.max(-1), col.min(-1)
    backdrop = (mn > 0.55) & ((mx - mn) < 0.12)
    keep = (conf > np.percentile(conf, conf_pct)) & ~backdrop
    P, C, F = pts[keep], col[keep], np.nonzero(keep)[0]
    tag = "kart1_wide" if "--wide" in args else "kart1"
    out = os.path.join(RECON, tag + ".ply")
    with open(out, "w", encoding="ascii") as fh:
        fh.write("ply\nformat ascii 1.0\nelement vertex %d\nproperty float x\nproperty float y\nproperty float z\n"
                 "property uchar red\nproperty uchar green\nproperty uchar blue\nproperty uchar frame\nend_header\n" % len(P))
        for p, c, f in zip(P, (C * 255).astype(int), F):
            fh.write("%.5f %.5f %.5f %d %d %d %d\n" % (*p, *c, f))
    cams = [dict(photo=STUDIO[i], extrinsic=extr[0, i].float().cpu().numpy().tolist(),
                 intrinsic=intr[0, i].float().cpu().numpy().tolist()) for i in range(len(files))]
    with open(os.path.join(RECON, tag + "_cameras.json"), "w", encoding="utf-8") as fh:
        json.dump(dict(size=list(images.shape[-2:]), cameras=cams), fh, indent=1)
    print("points", len(P), "of", keep.size, "->", out)


if __name__ == "__main__":
    main()
