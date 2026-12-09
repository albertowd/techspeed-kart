"""Explicit-step stability of the whole kart, damping included: the chassis part's nodes, beams and hydros
with every pressureWheel's generated nodes and beams (as bng_full_modes), stepped like the game's
integrator (semi-implicit Euler at 2 kHz). Prints the largest growth factor per step of any vibration;
above 1 it grows every step and the kart explodes at spawn.

The undamped check (bng_full_modes, omega*dt) is not enough: for one node the step is stable only while
(omega*dt)^2 + 2*c*dt/m < 4, so stiff beams that are fine alone blow up once the same node carries a lot of
damping. That is how the kart failed to spawn on 2026-11-08 with every omega*dt check passing.

Beams with a dampCutoffHz (knuckle, steering dampers, the tyre's tread/periphery/L-beams) are low-passed
in game and left out of the damping here; --unfiltered counts them at full rate, a worst case that even
the last kart that spawned fine fails (in its tyres). Calibrated on that kart: it sits at 1.0000.
--lowpass steps the low-pass itself (the game's one-pole filter on each beam's rate of stretch), so those
beams' damping counts as the game applies it.

--occupant [kg] seats the game's occupant (common/passengers/occupant_generic.jbeam, BeamNG 0.40: its nodes,
its frame of beams and the beams that tie it to the seat nodes the slot names), at the default 89 kg or the
weight given; --limit puts its bounded beams at their limits, the occupant pressed hard into the seat (a hop,
a kerb), adding their limit spring and damping. Its beams are all low-passed at 500 Hz, so use it with
--lowpass. The game's own camera reference nodes (0.075 kg on low-passed damping of 400 Ns/m) must pass.

    python tools/dev/bng_step_check.py [part] [--unfiltered | --lowpass] [--occupant [kg]] [--limit] [--jbeam path]
"""
import math
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import bng_modes as bm  # noqa: E402
import bng_wheel_modes as wm  # noqa: E402


TOL = 1e-4


def occupant(slot, V, limit):
    """The game's seat occupant at V kg (occupant_generic, BeamNG 0.40): nodes as (name, local pos, mass) and beams
    as (name, name, k, c, cutoff Hz), the seat ends named by the slot's $occupant_attachnode variables."""
    var = slot.get("variables", {})
    pitch = var.get("$occupant_camPitch", 0)
    a = math.radians(17.53 + max(-30, min(30, pitch)))
    p = math.radians(pitch)
    v1, v2 = V - 4.7, V - 40
    nodes = [("2l", (0.13, 0.12, 0), 0.1183 * V), ("2r", (-0.13, 0.12, 0), 0.1183 * V),
             ("4l", (0.15, 0.12, 0.46), 0.1183 * V), ("4r", (-0.15, 0.12, 0.46), 0.1183 * V),
             ("1", (0, -0.14, 0), 0.2367 * V), ("3", (0, -0.12, 0.46), 0.2367 * V),
             ("5", (0, 0.03, 0.52), 0.0125 * V), ("6", (0, 0.03 - 0.2024 * math.sin(a), 0.52 + 0.2024 * math.cos(a)), 0.0375 * V),
             ("ref", (0, -0.053, 0.23), 0.075), ("refL", (0.13, -0.053, 0.23), 0.075),
             ("refB", (0, -0.053 + 0.173 * math.cos(p), 0.23 + 0.173 * math.sin(p)), 0.075)]
    seat = {k: var.get("$occupant_attachnode" + k) for k in ("FL", "FR", "RL", "RR", "TL", "TR", "Rigifier")}
    groups = [  # (k, c, limit k, limit c, pairs); a seat end is "@FL" etc.
        (25000 + v1 * 375000 / 143.3, 25 + v1 * 175 / 143.3, 0, 0,
         "2l-2r 4l-4r 1-2l 1-2r 3-4l 3-4r 1-3 2l-4l 2r-4r"),
        (12500 + v1 * 237500 / 143.3, 25 + v1 * 75 / 143.3, 0, 0, "2l-4r 2r-4l 1-4l 1-4r 3-2l 3-2r"),
        (20000 + v2 * 380000 / 108, 50 + v2 * 150 / 108, 0, 0, "6-5"),
        (18000 + v2 * 282000 / 108, 20 + v2 * 55 / 108, 0, 0, "5-3 5-4r 5-4l 5-2l 5-2r 5-1"),
        (4 * (80 + v2 * 420 / 108), 4 * (12.5 + v2 * 282.653 / 108), 1.6 * (70000 + v2 * 630000 / 108),
         1.6 * (49 + v2 * 251 / 108), "6-3 6-1"),
        (6 * (80 + v2 * 420 / 108), 4 * (12.5 + v2 * 282.653 / 108), 1.6 * (70000 + v2 * 630000 / 108),
         1.6 * (49 + v2 * 251 / 108), "6-4l 6-4r 6-2l 6-2r"),
        (10000 + v1 * 60000 / 143.3, 6 + v1 * 200 / 143.3, 17000 + v1 * 1100100 / 143.3, 7 + v1 * 550 / 143.3,
         "1-@FL 1-@FR 1-@RL 1-@RR 2l-@FL 2l-@RL 2l-@RR 2r-@FR 2r-@RL 2r-@RR 4l-@FL 4l-@RL 4r-@FR 4r-@RR 4l-@TL 4r-@TR"),
        (10000 + v1 * 120000 / 143.3, 6 + v1 * 200 / 143.3, 17000 + v1 * 1100100 / 143.3, 7 + v1 * 550 / 143.3,
         "3-@TL 3-@TR"),
        (10000 + v1 * 800100 / 143.3, 6 + v1 * 1500 / 143.3, 17000 + v1 * 2100100 / 143.3, 7 + v1 * 4000 / 143.3,
         "3-@FL 3-@FR 3-@RL 3-@RR 4l-@RR 4r-@RL 4l-@TR 4r-@TL"),
        (5000 + v1 * 48000 / 143.3, 25 + V * 9.5, 17000 + v1 * 583000 / 143.3, 50 + V * 14,
         "4l-@Rigifier 4r-@Rigifier 3-@Rigifier 3-@Rigifier 2l-@Rigifier 2r-@Rigifier"),
        (20500, 50, 0, 0, "ref-refL ref-refB refL-refB"),
        (10500, 50, 0, 0, "ref-1 ref-2l ref-2r ref-3 ref-4l ref-4r"),
        (15500, 50, 0, 0, "refB-2l refB-2r refL-2l refL-2r"),
    ]
    beams = []
    for k, c, kl, cl, pairs in groups:
        for pair in pairs.split():
            ends = [seat.get(e[1:]) if e.startswith("@") else "ocp_" + e for e in pair.split("-")]
            if None in ends:
                continue                      # the slot leaves that seat node out: the game disables the beam
            beams.append((ends[0], ends[1], k + (kl if limit else 0), c + (cl if limit else 0), 500))
    return [("ocp_" + n, q, m) for n, q, m in nodes], beams


def seat(slot, q):
    """A node of the occupant's part placed as the slot places it (nodeMove, then nodeRotate1 about x)."""
    d = math.radians(-slot["nodeRotate1"]["x"])
    c, s = math.cos(d), math.sin(d)
    R = np.array([[1, 0, 0], [0, c, s], [0, -s, c]])
    return R @ (np.array(q, float) + np.array([slot["nodeMove"][k] for k in "xyz"]))


def assemble(path, part, filtered, occupant_kg=None, limit=False):
    jb = json.load(open(path, encoding="utf8"))[part]
    pos, mass, names, idx = [], [], [], {}
    for r, o in bm.rows(jb["nodes"]):
        idx[r[0]] = len(pos)
        pos.append(np.array(r[1:4], float))
        mass.append(o.get("nodeWeight", 25))
        names.append(r[0])
    beams = []        # (a, b, k, c, low-pass Hz or 0)
    for r, o in list(bm.rows(jb["beams"])) + list(bm.rows(jb.get("hydros", [["h"]]))):
        if r[0] not in idx or r[1] not in idx:
            continue
        support = "SUPPORT" in str(o.get("beamType", ""))
        k = 0.0 if support else float(o.get("beamSpring", 4300000))      # stops touch only past full lock
        c = float(o.get("beamDamp", 580))
        hz = float(o.get("dampCutoffHz") or 0)
        if filtered is True and hz:
            c = 0.0
        beams.append((idx[r[0]], idx[r[1]], k, 0.0 if support else c, hz if filtered == "lowpass" else 0))
    for name, w, n1, n2, _ in wm.kart_wheels(path, part):
        row = next(r for r, _ in wm.table_rows(jb["pressureWheels"]) if r[0] == name)
        a1, a2 = idx[row[3]], idx[row[4]]
        p, m, b, _ = wm.build(w, n1, n2, 1.0)
        local = {0: a1, 1: a2}
        for i in range(2, len(p)):
            local[i] = len(pos)
            pos.append(p[i])
            mass.append(m[i])
            names.append("%s_%d" % (name, i))
        for a, b_, k, fam in b:
            hz = 0
            if fam == "hub":
                c = w.get("hubTreadBeamDamp", 0)
            else:
                c = max(w.get(fam + "Damp", 0), w.get(fam + "DampExpansion", 0))
                hz = w.get(fam + "DampCutoffHz") or 0
                if filtered is True and hz:
                    c = 0.0
            beams.append((local[a], local[b_], k, c, hz if filtered == "lowpass" else 0))
    if occupant_kg:
        slot = next(s[5] for s in jb["slots2"][1:] if s[0].startswith("seat_occupant"))
        onodes, obeams = occupant(slot, occupant_kg, limit)
        for n, q, m in onodes:
            idx[n] = len(pos)
            pos.append(seat(slot, q))
            mass.append(m)
            names.append(n)
        for a, b_, k, c, hz in obeams:
            if a in idx and b_ in idx:
                beams.append((idx[a], idx[b_], k, 0.0 if filtered is True else c, hz if filtered == "lowpass" else 0))
    return np.array(pos), np.array(mass), beams, names


def matrices(pos, beams):
    """Stiffness K, unfiltered damping C, and for the low-passed beams their rate rows G and damping rates c."""
    n = len(pos)
    K, C = np.zeros((3 * n, 3 * n)), np.zeros((3 * n, 3 * n))
    G, cf, lp = [], [], []
    for a, b, k, c, hz in beams:
        u = pos[b] - pos[a]
        u /= np.linalg.norm(u)
        uu = np.outer(u, u)
        for M, v in ((K, k), (C, 0 if hz else c)):
            if v <= 0:
                continue
            for p, q, s in ((a, a, 1), (b, b, 1), (a, b, -1), (b, a, -1)):
                M[3 * p:3 * p + 3, 3 * q:3 * q + 3] += s * v * uu
        if hz and c > 0:
            g = np.zeros(3 * n)
            g[3 * b:3 * b + 3], g[3 * a:3 * a + 3] = u, -u      # the beam's rate of stretch
            G.append(g), cf.append(c), lp.append(wm.DT / (wm.DT + 1 / (2 * math.pi * hz)))
    return K, C, np.array(G).reshape(-1, 3 * n), np.array(cf), np.array(lp)


def growth(pos, mass, beams, dt=wm.DT):
    """Spectral radius of one semi-implicit Euler step and the nodes of the worst mode. A low-passed beam keeps
    its filtered rate r as state, as the game does: r' = r + lp (rate - r), its force c r' on the new step."""
    K, C, G, cf, lp = matrices(pos, beams)
    mi = np.repeat(1 / mass, 3)
    A, B = mi[:, None] * K, mi[:, None] * C
    m, f = len(mi), len(cf)
    I = np.eye(m)
    D = mi[:, None] * (G.T * cf)          # node accelerations per unit filtered rate
    T = np.zeros((2 * m + f, 2 * m + f))
    # r' = (1 - lp) r + lp G v; v' = v + dt (-A x - B v - D r'); x' = x + dt v'
    Vx, Vv, Vr = -dt * A, I - dt * B - dt * D @ (lp[:, None] * G), -dt * D * (1 - lp)
    T[m:2 * m, :m], T[m:2 * m, m:2 * m], T[m:2 * m, 2 * m:] = Vx, Vv, Vr
    T[:m, :m], T[:m, m:2 * m], T[:m, 2 * m:] = I + dt * Vx, dt * Vv, dt * Vr
    T[2 * m:, m:2 * m] = lp[:, None] * G
    T[2 * m:, 2 * m:] = np.diag(1 - lp)
    ev, V = np.linalg.eig(T)
    j = int(np.argmax(abs(ev)))
    amp = np.linalg.norm(V[:m, j].reshape(-1, 3), axis=1)
    return abs(ev[j]), np.argsort(-amp)[:5], ev


def main():
    args = sys.argv[1:]
    filtered = "lowpass" if "--lowpass" in args else "--unfiltered" not in args
    occ = None
    if "--occupant" in args:
        i = args.index("--occupant") + 1
        occ = float(args[i]) if i < len(args) and args[i].replace(".", "", 1).isdigit() else 89.0
    path = os.path.join(wm.ROOT, "build", "beamng", "vehicles", "techspeed_kart", "techspeed_kart.jbeam")
    if "--jbeam" in args:
        path = args[args.index("--jbeam") + 1]
    built = json.load(open(path, encoding="utf8"))
    parts = [a for a in args if a.startswith("techspeed_")] or [p for p in built if p.startswith("techspeed_chassis_")]
    for part in parts:
        pos, mass, beams, names = assemble(path, part, filtered, occ, "--limit" in args)
        rho, top, ev = growth(pos, mass, beams)
        bad = int((abs(ev) > 1 + TOL).sum())       # rigid-body modes sit at 1 within round-off
        print("%s: growth per step %.4f (%s), %d growing modes; worst moves %s"
              % (part, rho, "OK" if rho <= 1 + TOL else "UNSTABLE", bad, ", ".join(names[t] for t in top)))


if __name__ == "__main__":
    main()
