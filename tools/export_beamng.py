"""BeamNG.drive converter: source .blend files -> vehicles/techspeed_kart/.

    python tools/export_beamng.py

One vehicle with two chassis parts (racing / rental), engine parts per
car in cars.py, four .pc configs and shared livery slots.
Axes: kart (x right, y fwd, z up) -> BeamNG (X left, -Y fwd, Z up): (-x, -y, z).
"""
import json
import math
import os
import shutil
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import blender_bridge as bb  # noqa: E402
import collada  # noqa: E402
from cars import ACTIVE_CARS, BUILD_VARIANTS, CARS, built_skins, governed_torque  # noqa: E402
from export_ac import BRAKE_POWER, CLUTCH_THERMALS, ballast_points, hardpoints  # noqa: E402
from kart_model import (COL_BASE, COL_PLATE_Z, DRIVER_EYE_BACK, DRIVER_EYE_X, DRIVER_EYE_Z, FLOOR_Z,  # noqa: E402
                        ONBOARD_CAMERAS, PEDAL_TRAVEL, SEAT_OFFSET_X, STEER_ARM_END, TIE_ROD_IN_BACK, TIE_ROD_IN_X,
                        Y_F, Y_R, onboard_camera, warp_y)
from kart_model import (BAND_ENGINE_X, BAND_PLAN, BAND_SIDE_P, PROTECTOR_FRONT, PROTECTOR_REAR,  # noqa: E402
                        PROTECTOR_SIDE, PROTECTOR_SIDE_F, PROTECTOR_SIDE_P, PROTECTOR_Z, VARIANTS, family,
                        protector_front_y)
from materials import MATERIALS  # noqa: E402
from textures import skins_dir, skins_for as _all_skins  # noqa: E402


def skins_for(variant):
    """The liveries this build carries (cars.built_skins: the whole fleet in a release, the first one locally)."""
    every = _all_skins(variant)
    return {k: every[k] for k in built_skins(every)}

ROOT = os.path.dirname(HERE)
MODEL = "techspeed_kart"
VDIR = "/vehicles/%s/" % MODEL
PROBE = os.environ.get("KART_PROBE") == "1"
B = np.diag([-1.0, -1.0, 1.0])
RAYS = 16            # tyre rays per wheel: fewer and the small tyre rolls on its corners (10 rays left
                     # a 6 mm step between contact nodes, which kicked the kart)
# the wheels' generated nodes and beams, lighter than the stock tyre's: a real kart wheel is an aluminium rim
# ~0.5-0.9 kg and a slick ~1.3-2 kg (a Kenda 11x7.10-5: 2.04 kg), ~1.8 kg front and ~2.8 kg rear. At the stock 10"
# race tyre's node masses (0.115 kg tyre, 0.12 kg hub) each wheel weighed 7.5 kg. WHEEL_SCALE scales the node
# masses and every tyre and rim spring and damper alike, so each node's omega*dt and c*dt/m stay as they were
# (tools/dev/bng_wheel_modes.py) and the tyre rolls, spins and takes kerbs as before (tools/dev/bng_wheel_roll.py
# --shake); it is softer, as real kart tyres. Not much softer: at 0.35 a 0.5 m drop (3 m/s) on the 140 kg kart
# folded the tread onto the rim; at 0.5 it holds (1 m still folds it). (At 0.07 kg on the old, stiff beams the
# unbraked front wheels spun up on their own and walked off the rims in game.)
WHEEL_SCALE = 0.5
# the rim's nodes heavier still, their beams not: the rim ring is the wheel's stiffest (~500 kN/m on each node at
# full scale), and on its share of WHEEL_SCALE it sat at omega*dt 1.46 with nothing to spare. Hitting a tyre wall
# rear wheel first blew the rims up in game (tools/dev/bng_probe.lua, 2026-12-07); at 1.6 times it is ~1.15, as the
# tyre's nodes (halving the rim's beams instead let a 5 cm kerb fold the tyre onto the axle)
RIM_MASS = 1.6
HUB_NODE = 0.12 * WHEEL_SCALE * RIM_MASS      # kg per generated hub node
TYRE_NODE = 0.115 * WHEEL_SCALE    # kg per generated tyre node
TYRE_PSI = 16
TYRE_PSI_RANGE = (10, 24)          # psi, the tuning menu's tyre pressures
# grip curve per compound, BeamNG style: mu = frictionCoef * (fullLoad + (noLoad - fullLoad) * exp(-slope * N))
# per contact node; the kart's tread nodes carry ~150-400 N. The rental's hard compound peaks ~1.2 there
# (times tyre_grip), between the stock 10" street tyre (~1.05) and the stock 10" race tyre (~1.65). It was
# ~1.5, then 1.2: both hopped at full lock, before the knuckle ears and steering dampers; then ~1.05, which
# pushed wide. It slides at its static friction like the stock tyres do: a sliding drop makes the tyre
# stick-slip at the limit, which hops.
COMPOUND = {
    "rental": dict(mu=1.0, no_load=1.4, full_load=0.8, sliding=None, stribeck=2.0),   # None: = frictionCoef
    "racing": dict(mu=1.12, no_load=1.55, full_load=0.75, sliding=0.92, stribeck=1.6),
}
# force (N) past which a beam bends for good (beamDeform). Hard cornering over a kerb (2 g lateral, 3 g
# vertical) loads the busiest frame beam to ~2.6 kN (the axle beams at the outer rear hub), so the frame
# only bends in a crash. The stock pigeon's frame (a ~3x heavier car) runs 10-40 kN. The knuckles and the
# steering rack never bend: a bent one would leave the kart undrivable over the next kerb.
FRAME_DEFORM = 12000         # steel tubes and the raised truss that stands in for their bending stiffness
AXLE_DEFORM = 20000          # rear hubs on the axle bearings and the frame
BUMPER_DEFORM = 6000         # perimeter protector and bumpers: the first thing to take a knock
# the protector's sections (kart_model.PROTECTOR_GROUPS: front, left, right, rear) each drawn on nodes of its own,
# spread over its tubes as the plastics' are (part_nodes), braced to each other and mounted on the frame. The mounts
# bend at PROTECTOR_DEFORM and break, a section's all together (one breakGroup), past PROTECTOR_BREAK: a hard crash tears
# the section off. (On the frame's ring of protector nodes, two to four per section and nearly in one line, with light
# helper nodes for depth, the tubes swung about and shook in game: the user.) The ring stays in the frame, as before
PROTECTOR_GROUPS = ("PART_PROTECTOR_FRONT", "PART_PROTECTOR_LEFT", "PART_PROTECTOR_RIGHT", "PART_PROTECTOR_REAR")
PROTECTOR_NODES = {"PART_PROTECTOR_FRONT": 6, "PART_PROTECTOR_LEFT": 6, "PART_PROTECTOR_RIGHT": 6,
                   "PART_PROTECTOR_REAR": 5}
PROTECTOR_NODE = 0.2         # kg per section node
PROTECTOR_K = 200000         # N/m on a section's beams and mounts (~370 Hz on its nodes, within OMEGA_DT)
PROTECTOR_DAMP = 15          # Ns/m on them (light: their mounts add to the frame nodes' damping too)
PROTECTOR_MOUNTS = 3         # frame nodes each section node is mounted on
PROTECTOR_DEPTH = 0.3        # a section's nodes spread in 3D (part_nodes): flat sets were not drawn in game
SEAM_NODES = 2               # each section's nodes nearest a neighbour, braced to its own where the tubes meet
SEAM_K = 60000               # N/m on those (at the sections' 200 kN/m their light nodes went past OMEGA_DT, to 1.94)
SEAM_DAMP = 5                # Ns/m on them
SEAM_MIN = 0.03              # m: pairs closer than this are left out (the v1's sections share two node places)
PROTECTOR_BREAK = 22000      # N on a section's mounts tears it off (30 kN: nothing came off in a crash; 15 kN: the
                             # front came off and the kart went into the wall, the user)
PROTECTOR_DEFORM = 4500      # N past which a section's tubes and mounts bend for good (6 kN never; 3 kN too soft)
# the plastics sit behind the protector and BeamNG has no collision between a kart's own nodes, so a crash never
# reached them (the user: no dent after a crash). Push-only beams (stock |SUPPORT, as the pigeon's seat limiters) from
# each protector node to the plastic nodes near it: bent back, the tubes push the moulding in or off its mounts
PUSH_REACH = 0.5             # m: plastic nodes within this of a protector node
PUSH_PER_NODE = 2            # nearest plastic nodes each protector node pushes
PUSH_K = 50000               # N/m once engaged
PUSH_DAMP = 10
PUSH_PRECOMP = 0.9           # engaged once the gap has closed by a tenth
# and stops from each protector node to the frame nodes nearest it, push-only too: with its mounts bent, nothing held a
# section and the front bars went back through the nose and the frame (the user). A section comes back STOP_PRECOMP of
# its gap to the frame, pushing the plastics, then rests on the frame
STOP_PER_NODE = 3
STOP_K = 100000              # N/m once engaged (200 kN/m: omega*dt 2.0 on the light frame nodes)
STOP_DAMP = 10                # (30 on the light frame nodes: c*dt/m 1.14)
STOP_PRECOMP = 0.6
# the rental's rear brake in BeamNG: 75 Nm a wheel (cars.py's 150 Nm on the one rear disc) is more than a
# rear tyre holds once braking moves weight forwards (~70 Nm at 0.6 g), and the game's brake input goes from
# nothing to full in a blink, so the solid rear axle locked under a second into every stop. Two thirds of it
# stops at ~0.4 g with the rear tyres a third short of locking; a slide still needs a hard stab on low grip.
BRAKE_SCALE = 0.67
VARIABLE_COLUMNS = ["name", "type", "unit", "category", "default", "min", "max", "title", "description"]
# air drag: one plate across the driver's chest and the frame rails under the seat (no collision, no lift), its
# coefficient set from its frontal area. With no drag surfaces at all the 9hp ran on to ~90 km/h wherever the
# track fell away. The chain's losses sit on the differential as torqueLossCoef, less what its friction and the
# axle shafts' already take (~4% of the rental's torque at the governor).
DRIVELINE_FRICTION_SHARE = 0.04
# BeamNG's tyres roll far harder than cars.py's rolling_crr: the kart's small, stiff tyres spinning fast lose energy
# on every tread node that lands. The four tyres of the rental (N) against speed (m/s), from
# tools/dev/bng_wheel_roll.py --drag: crr ~0.03 at 30 km/h, ~0.09 at 72 (cars.py: 0.0216 on 220 kg, 47 N; ~0.05 /
# ~0.12 on the old, heavy wheels). On cars.py's
# CdA 1.0 and chains that held the 9hp to ~54 km/h and the 13hp to ~71 in game (2026-11-24), as this table says.
# So the BeamNG build keeps each kart's top speed from the cars.py model (the one AC runs) instead of its losses:
# the tyres take what they take, the air drag is one CdA for every kart (BNG_DRAG_SCALE, as large as the slowest
# kart allows) and each engine's chain loss makes up the rest at its top speed.
BNG_TYRE_DRAG = [(4.0, 42), (8.0, 63), (12.0, 122), (16.0, 155), (20.0, 188), (24.0, 220)]
AIR_DENSITY = 1.2


def _drive_force(car, v, r_tyre, eff):
    """Thrust (N) at the rear tyres at v m/s on full throttle, past the governor, at chain efficiency eff."""
    ratio = car["chain"][1] / car["chain"][0]
    pts = governed_torque(car)
    rpm = v / r_tyre * ratio * 30 / math.pi
    return float(np.interp(rpm, [a for a, _ in pts], [b for _, b in pts])) * ratio * eff / r_tyre


def model_top_speed(car, r_tyre):
    """Top speed (m/s) on the flat in the cars.py model: its drag_area, chain_eff and rolling_crr."""
    vs = np.arange(1.0, 40.0, 0.005)
    left = [_drive_force(car, v, r_tyre, car["chain_eff"]) - 0.5 * AIR_DENSITY * car["drag_area"] * v * v
            - car["rolling_crr"] * car["mass"] * 9.81 for v in vs]
    return float(vs[np.nonzero(np.array(left) > 0)[0][-1]])


def _bng_resist(v, drag_area):
    return 0.5 * AIR_DENSITY * drag_area * v * v + float(np.interp(v, *zip(*BNG_TYRE_DRAG)))


def bng_drag_scale(r_tyre):
    """The share of cars.py's drag_area the BeamNG karts carry, the same for all: as much as the kart with the least
    thrust to spare at its top speed takes with no chain loss left, down to the next 0.01."""
    def most(car):
        v = model_top_speed(car, r_tyre)
        spare = _drive_force(car, v, r_tyre, 1 - DRIVELINE_FRICTION_SHARE) - _bng_resist(v, 0.0)
        return spare / (0.5 * AIR_DENSITY * car["drag_area"] * v * v)
    return math.floor(min(most(c) for c in ACTIVE_CARS.values() if family(c["variant"]) == "rental") * 100) / 100


def bng_chain_loss(car, r_tyre):
    """torqueLossCoef that holds the kart at its cars.py top speed on BeamNG's tyres and the shared air drag."""
    if family(car["variant"]) != "rental":
        return round(max(0.0, 1 - car["chain_eff"] - DRIVELINE_FRICTION_SHARE), 3)
    v = model_top_speed(car, r_tyre)
    need = _bng_resist(v, car["drag_area"] * bng_drag_scale(r_tyre))
    return round(max(0.0, 1 - need / _drive_force(car, v, r_tyre, 1.0) - DRIVELINE_FRICTION_SHARE), 3)
STEER_STOP = 8.0     # degrees past full lock where the knuckle steering stops engage
STEER_DAMP = 850     # Ns/m, steering damper per front wheel (see chassis_part)
CAM_PITCH = 6        # degrees the driver camera looks down by default: the road ahead with the wheel's top in view
#                      (at 18 from a camera 3 cm lower it looked down at the wheel)
OMEGA_DT = 1.7       # per-node stiffness budget at the 2 kHz step; the stock Bolide chassis runs 1.75-2.1
                     # by the same measure (tools/dev/bng_stability.py)
K_MAX = 8001000      # N/m cap for frame beams
PLASTIC_MASS = 6.0   # kg of bodywork, spread over the parts' nodes (it was 15 nodes of 0.4 kg; more nodes took
                     # it from the frame and left its lightest nodes too light for the 2 kHz step)
KNUCKLE_EAR = 0.06   # m, the stub axle's kingpin ears outboard of the kingpin axis
KNUCKLE_NODE = 0.75  # kg per kingpin ear node
RACK_NODE = 0.4      # kg per steering rack end (column plate, rod end)
KNUCKLE_DAMP = 0.3   # knuckle beams' damping as a share of the frame's (~0.1 of critical)
# kg added to the frame nodes the front wheels hang on (kingpin C-brackets and kingpins, the column's lower
# bracket where the tie rods meet, the side bars the steering dampers pull on, the column and front rails
# the steering-wheel prop and camera frame hang on), taken from the rest of the
# frame: a node's beams can only be as stiff (and damped) as its mass allows at the 2 kHz step, and on
# 0.65 kg nodes the kingpins and tie rods were the soft spot
HEAVY_NODES = {"kt": 1.5, "kb": 1.5, "sc": 1.5, "n1": 1.0, "up": 0.5, "co": 0.5, "c2": 0.5}
# kg, the least a frame node weighs: its beams (and the plastics' and protector's mounts on it) can only be as stiff as
# its mass allows at the 2 kHz step. The driver's 80 kg used to be spread over the seat and truss; the game's occupant
# now hangs on soft beams of its own, so the frame lives on the kart's own mass
FRAME_NODE_MIN = 0.3
TRUSS_NODE_MIN = 0.5   # the raised truss also carries the protector's and the drag plate's stiff mounts (at 0.3 kg
                       # its nodes reached omega*dt 2.0, tools/dev/bng_stability.py)
OCCUPANT_NODES = ("c3r", "c3l", "c4r", "c4l", "sbr", "sbl")    # the seat nodes the occupant hangs on (occupant_slot)
# The occupant's tie beams to them are damped hard and stiffen past a few percent of travel (its bounded beams): an
# 89 kg occupant pressed into the seat by a hop or a kerb put ~3,400 Ns/m on each 0.5 kg seat node, and the kart
# blew up twice in game (tools/dev/bng_step_check.py --lowpass --occupant --limit: growth 6.1 per step). At 2 kg they
# hold up to a ~120 kg occupant at its limits (stock seats: UTV 1.5 kg, covet 2.1 kg). No rigifier (the optional frame
# node behind the seat the game ties the occupant's torso to, six stiff, hard-damped beams): on the frame node behind
# the seat (rac) a high reset's drop let the occupant pull it out of the frame for good, the floor tray drawn up in a
# spike to the torso (the user, 2026-12-07); at 0.3 kg it was unstable even sitting still. The seat nodes hold the
# occupant as well without it (bng_step_check --occupant, with and without --limit)
OCCUPANT_NODE_MIN = 2.0
# the game's occupant at its default weight, and its centre of gravity from the seat pan's centre (the four c3/c4
# nodes), kart axes (x right, y forwards, z up), as occupant_slot seats it (measured on the build, occupant_generic)
OCCUPANT_DEFAULT = 89
OCCUPANT_COG = (-0.027, -0.101, 0.357)
# the truss nodes over the rear axle (t2, t3) brace the rear hubs against camber, standing in for the axle shaft
# (see the rear hubs' beams): with the driver's share they were ~3.5 kg and their hub beams ~1.0-1.3 MN/m; on the
# 0.5 kg floor those beams fell to ~0.23 MN/m
AXLE_TRUSS_MIN = 2.2
# frame nodes carrying the engine mass: the right-hand rails beside the rear axle, where the engine sits (its mesh
# on ENGINE_NODES, centred ~34 cm behind the kart's middle). n1r, ahead of the seat by the pedals, carried a quarter
# of it too, 55 cm forwards of the engine, and helped put 48% of the kart on its front wheels
ENGINE_MOUNT = ("c4r", "c5r", "n2r")
# the engine's mesh rides on the heavy right-hand rails and the truss over them only ("kart_engine"): on the whole
# frame it took the protector ring's light nodes too, and bent with them in a side crash (the user)
ENGINE_NODES = ("c4r", "c5r", "n2r", "sbr", "t2r", "t3r")
PLASTIC_K = 12000    # N/m bodywork mounts: soft, so the plastics move on bumps while racing, as the real
                     # covers and pods do (at 40 kN/m they stood nearly still, ~100 Hz)
PLASTIC_DAMP = 27    # Ns/m per mount beam, the same share of critical as before (50 at 40 kN/m): rubber
                     # grommets, not bells (at 4 they rang ~1 s at 14-30 Hz and shook the whole kart after a kerb)
MOUNT_K = 100000     # N/m steering-wheel prop and camera-frame beams (were 30 kN/m at damp 3: 15-24 Hz,
MOUNT_DAMP = 40      # ringing 1-2 s, so the wheel and the driver's view kept shaking)
ONBOARD_NODE = 0.03  # kg each of the onboard cameras' eye and aim nodes (12 of them: 0.36 kg, in the mass budget)
# the driver: the game's own seat occupant (vehicles/common/passengers/occupant_generic.jbeam, BeamNG 0.40+), not part
# of the kart. Seated, the player weighs 89 kg (adjustable in game, 49-119), on a soft, damped body of its own, drawn
# (torso and head) unless the game's settings hide it; AI drivers and an empty seat weigh nothing but the body's
# 4.7 kg. So the kart is cars.py's mass less its driver (cars.py's masses are with one: DRIVER_MASS).
DRIVER_MASS = {"rental": 80.0, "racing": 75.0}
SEAT_ID = "FL"
# its camera, the player's view, lands on the kart's eyes (DRIVER_EYE_*), and its torso lies back in the kart's low
# seat: its bottom nodes OCCUPANT_SEAT_UP over the seat pan, on the seat's centre line (SEAT_OFFSET_X)
OCCUPANT_CAM = (0.0, -0.09, 0.65)         # the occupant's camera, its own frame (BeamNG axes, on its seat bottom)
OCCUPANT_BOTTOM = (0.0, -0.007, 0.0)      # the middle of its three bottom nodes (ocp1, ocp2l, ocp2r)
OCCUPANT_SEAT_UP = 0.05                   # m, its bottom over the pan's nodes (c3/c4: the frame rails under the pan)
# the drag plate across the driver's chest (drag_plate) on two light nodes of its own, mounted stiffly on the seat
# back and the truss: the driver's air drag stays with the kart, the same for AI karts and with the seat empty (the
# occupant's own drag is turned off, $occupantDragCoef 1, as the stock ATV's)
DRAG_NODE = 0.5
PEDAL_NODES = {"PEDAL_GAS": "pedal_gas", "PEDAL_BRAKE": "pedal_brake"}    # prop meshes, turned by the inputs
PLASTIC_PARTS = {"nose", "front_panel", "sidepod_L", "sidepod_R", "rear_bumper", "rear_cover",
                 "pod_top_L", "pod_top_R", "pod_inner_L", "pod_inner_R",
                 "pod_louvres_L", "pod_louvres_R", "engine_cover_R", "engine_cover_louvres"}
# the damage groups (kart_model.DAMAGE_GROUPS) are meshes of their own. The plastic ones (PLASTIC_GROUPS) each ride on
# nodes of their own, taken from the part's mesh (part_nodes), hung on the frame by soft mounts that break together
# (one breakGroup per part): a knock dents a part (its own beams bend for good) and a crash tears it off. The others
# (seat, engine, the protector's sections) ride on the frame's nodes
PLASTIC_GROUPS = {"PART_NOSE", "PART_FRONT_PANEL", "PART_POD_L", "PART_POD_R", "PART_REAR_COVER"}
PART_NODES = {"PART_NOSE": 6, "PART_FRONT_PANEL": 4, "PART_POD_L": 6, "PART_POD_R": 6, "PART_REAR_COVER": 5}
PART_MOUNTS = 3          # frame nodes each part node hangs on
MOUNTS_PER_NODE = 3      # part mounts a frame node may hold per kg of its mass (at least 3): with a flat 3 the left
                         # pod took the left rear's heavy nodes and the rear cover's left corner hung on the front
                         # of the frame, a metre away, and shook (the user)
MOUNT_MIN_MASS = 0.8     # kg: lighter frame nodes (the bumper ends, the axle middle) carry no part mounts
PART_K = 50000           # N/m between a part's own nodes: the moulding's stiffness (~0.4 kg nodes, within OMEGA_DT)
PART_DAMP = 30           # Ns/m on them
PART_DEFORM = 1500       # N past which a part's own beams bend for good: a dented nose or pod
# the nose (its wings too), the front panel and the rear cover softer than the pods, in stiffness and dent (the user)
PART_SOFT = {"nose": 0.8}     # (0.6, pushed by the protector: crumpled; the front panel and rear cover at 0.8: rubbery, the user)
# and on softer mounts (damping scaled to keep its share of critical), to shake on bumps as they did at ~18-23 Hz
# before their nodes went out to the surface (~29-33 Hz there: they stopped moving, the user)
# (the nose at 0.4 and the front panel at 0.7 moved so far they passed through each other, the user, 2026-12-07)
# (the nose at 0.6 still moved a lot, and the front panel at 0.9 hardly at all: both at 0.8, the user, 2026-12-08)
MOUNT_SOFT = {"nose": 0.8, "front_panel": 0.8, "rear_cover": 0.7}     # (0.4 and 0.45 on those two: rubbery, the user)
# parts across the middle get nodes in mirrored pairs (farthest-point sampling on one half): sampled whole, the rear
# cover's left and right corners sat in different places and shook differently (the user)
MIRRORED = {"PART_NOSE", "PART_FRONT_PANEL", "PART_REAR_COVER"}
# the nose is bolted on in the middle and its wings hang free, flexing on bumps (the user: they didn't). Its nodes
# this far out are the wings': on soft beams to the nose's middle and soft mounts to the frame (the nose's middle
# nodes are nearly in one plane: on those alone a wing flapped at 0.6 Hz), that bend for good in a knock (WING_DEFORM)
WING_X = 0.40                # m off the middle
WING_K = 5000                # N/m per beam to the nose's middle and per mount (~14 Hz flex; 1200: 7 Hz, rubbery, the user)
WING_DAMP = 6                # Ns/m (~0.08 of critical)
WING_DEFORM = 150            # N (~3 cm of flex; 25 N: bent like rubber in a crash, the user)
PART_MOUNT_BREAK = 2000  # N on any of a part's mounts tears the whole part off (12 cm stretch on PLASTIC_K)
# a beam holds only along itself, so mounts that run level hold a node fore and aft but hardly up and down. The nose's
# all ran back to the frame's front nodes, at most ~0.3 up: it bounced on them at ~6 Hz, a third of the front panel's,
# and the 0.8 mounts barely changed it (the user, 2026-12-08). How well a node is held up and down: the sum over its
# mounts of their upward share squared (1: as well as along any other way). A part held under UP_HOLD_PART in all gets
# one more mount on each of its nodes held under UP_HOLD_NODE, on the nearest node of the raised truss, as the
# protector's sections (the pods, the front panel and the rear cover are held 3.5 to 5: they keep their mounts)
UP_HOLD_PART = 2.0
UP_HOLD_NODE = 0.1


def bng(p):
    return (B @ np.asarray(p, float)).tolist()


def r3(p):
    return [round(float(v), 4) for v in p]


# ----------------------------------------------------------------- meshes
def mesh_sets(variant, nodes, baked):
    """Group baked parts into BeamNG meshes. Returns {mesh_name: (subs, kind, key)}."""
    pre = "tskart_%s_" % variant
    groups = {}
    for b in baked:
        node = b.node
        if b.optional and b.name.startswith("ballast_kg"):      # the setup's ballast: a mesh per weight
            key = pre + b.name[:12]
        elif node == "BODY":
            base = b.name.rsplit("_", 1)[0] if b.name.rsplit("_", 1)[-1].isdigit() else b.name   # "<part>_<material>"
            key = pre + ("plastic" if b.name in PLASTIC_PARTS or base in PLASTIC_PARTS
                         else "struts" if base.startswith("frame_protector_strut") else "body")
        elif node == "STEER_HR":
            key = pre + "steeringwheel"
        elif node in PEDAL_NODES:
            key = pre + PEDAL_NODES[node]
        elif node.startswith("WHEEL_"):
            w = node[6:]
            key = pre + ("tire_" if b.material == "tyre" else "wheel_") + w
        elif node.startswith("SUSP_"):
            key = pre + "spindle_" + node[5:]
        elif node.startswith("TIEROD_"):             # both halves of a tie rod (TIEROD_xx, TIEROD_xx_OUT)
            key = pre + "tierod_" + node[7:9]
        elif node == "STEER_PLATE":
            key = pre + "steerplate"
        elif node == "SENSOR":                      # the timing sensor: drawn with the front panel, it moves with it
            key = pre + "front_panel"
        elif node.startswith("PART_"):              # a damage group
            key = pre + node[5:].lower()
        else:
            key = pre + "body"
        groups.setdefault(key, []).append(b)
    out = {}
    for key, parts in groups.items():
        local = key.endswith("steeringwheel")
        pedal = key[len(pre):] in PEDAL_NODES.values()
        subs = {}
        for b in parts:
            if pedal:
                # pedal props hang on the steering wheel's frame with its baseRotation, so they are laid out as
                # the wheel is: in STEER_HR's axes (the PEDAL_ nodes are square to the kart), then the same swap
                r = bb.node_world(nodes, "STEER_HR")[:3, :3]
                r = r / np.linalg.norm(r, axis=0)
                swap = lambda v: np.c_[-v[:, 0], -v[:, 2], -v[:, 1]]
                pos, nrm = swap(b.pos @ r), swap(b.nrm @ r)
            elif local:
                # prop mesh in its own frame, laid out like the game's common steer_01a: centred on the
                # column, +z towards the driver, +y to the bottom of the wheel, +x to the left. STEER_HR has
                # +x to the right, +y down the column and +z to the top (see kart_model: AC's convention)
                swap = lambda v: np.c_[-v[:, 0], -v[:, 2], -v[:, 1]]
                pos, nrm = swap(b.pos), swap(b.nrm)
            else:
                w = bb.node_world(nodes, b.node)
                pos = b.pos @ w[:3, :3].T + w[:3, 3]
                nrm = b.nrm @ w[:3, :3].T
                pos, nrm = pos @ B.T, nrm @ B.T
            mat = mat_name(variant, b.material)
            subs.setdefault(mat, []).append((pos, nrm, b.uv, b.tris))
        merged = []
        for mat, items in subs.items():
            off, P, N, U, T = 0, [], [], [], []
            for p, n, u, t in items:
                P.append(p), N.append(n), U.append(u), T.append(t + off)
                off += len(p)
            merged.append((mat, np.vstack(P), np.vstack(N), np.vstack(U), np.vstack(T)))
        out[key] = merged
    return out


def mat_name(variant, m):
    return "tskart_%s_livery" % variant if m == "body_livery" else "tskart_" + m


def materials_json(variants):
    mats = {}

    def stage(spec, tex):
        st = {"metallicFactor": spec["metal"], "roughnessFactor": spec["rough"]}
        if tex:
            st["baseColorMap"] = VDIR + tex
        else:
            st["baseColorFactor"] = [*spec["color"], spec.get("alpha", 1.0)]
        if spec.get("alpha", 1.0) < 1.0:
            st["opacityFactor"] = spec["alpha"]
        if spec.get("rough_map"):                       # surface maps (textures._surface_maps)
            st["roughnessMap"] = VDIR + spec["rough_map"]
        if spec.get("normal_map"):
            st["normalMap"] = VDIR + spec["normal_map"]
        return st

    for name, spec in MATERIALS.items():
        if name == "body_livery":
            continue
        mats["tskart_" + name] = dict(name="tskart_" + name, mapTo="tskart_" + name, **{"class": "Material"},
                                      Stages=[stage(spec, spec.get("texture")), {}, {}, {}],
                                      dynamicCubemap=True, version=1.5)
        if spec.get("alpha", 1.0) < 1.0:               # see-through (clear plastic)
            mats["tskart_" + name].update(translucent=True, translucentZWrite=False, castShadows=False)
    spec = MATERIALS["body_livery"]
    for v in variants:
        base = "tskart_%s_livery" % v
        skins = list(skins_for(v))
        mats[base] = dict(name=base, mapTo=base, **{"class": "Material"},
                          Stages=[stage(spec, "%s/skins/%s/body_livery.png" % (v, skins[0])), {}, {}, {}],
                          dynamicCubemap=True, version=1.5)
        for i, s in enumerate(skins):
            nm = "%s.skin.s%d" % (base, i + 1)
            mats[nm] = dict(name=nm, mapTo=nm, **{"class": "Material"},
                            Stages=[stage(spec, "%s/skins/%s/body_livery.png" % (v, s)), {}, {}, {}],
                            dynamicCubemap=True, version=1.5)
    # the liveries flagged worn come on worn tyres (no red line): a skin variant of the shared tyre material. The
    # slots are shared by the variants (sN), so the flag must agree between them (the fleets: every third number)
    tspec = MATERIALS["tyre"]
    worn = {i + 1 for v in variants for i, sk in enumerate(skins_for(v).values()) if sk.get("worn")}
    for n in sorted(worn):
        nm = "tskart_tyre.skin.s%d" % n
        mats[nm] = dict(name=nm, mapTo=nm, **{"class": "Material"}, Stages=[stage(tspec, "tyre_used.png"), {}, {}, {}],
                        dynamicCubemap=True, version=1.5)
    # the timing sensor's light: the jbeam's glowMap swaps the mesh's material for one of these (SENSOR_LUA)
    led = MATERIALS["sensor_led"]
    for state in ("off", "on"):
        nm = "tskart_sensor_led_" + state
        st = stage(led, None)
        if state == "on":
            st.update(baseColorFactor=[*led["glow"], 1.0], emissiveFactor=list(led["glow"]), emissiveIntensityNits=5000)
        mats[nm] = dict(name=nm, mapTo=nm, **{"class": "Material"}, Stages=[st, {}, {}, {}], dynamicCubemap=True,
                        version=1.5)
    return mats


# ----------------------------------------------------------------- jbeam
def part_nodes(pts, n, depth=0.0, pull=0.15, mirror=False):
    """n places spread over a part's mesh (kart frame): farthest-point sampling from the vertex farthest from the
    middle, each pulled `pull` of the way towards the part's middle, off the sharpest corner."""
    pts = np.unique(np.round(np.asarray(pts, float), 3), axis=0)
    mid = pts.mean(axis=0)
    if mirror:                                 # sampled on one half, then mirrored (nodes near the middle kept on it)
        mid[0] = 0.0
        half = pts[pts[:, 0] >= 0]
        for k in range(1, n + 1):
            q = part_nodes(half, k, pull=0.0)
            if sum(1 if abs(v[0]) < 0.06 else 2 for v in q) >= n:
                break
        out = []
        for v in q:
            v = np.array(v) + pull * (mid - np.array(v))
            if abs(v[0]) < 0.06:
                out.append((0.0, float(v[1]), float(v[2])))
            else:
                out += [tuple(float(c) for c in v), (float(-v[0]), float(v[1]), float(v[2]))]
        # nearly flat (the front panel's mirrored four: BeamNG left it undrawn, "VY node not found"): one more node on
        # the middle line, at the part's vertex farthest off the set's plane
        a = np.array(out)
        _, sv, vt = np.linalg.svd(a - a.mean(axis=0))
        if sv[2] < 0.15 * sv[0]:
            mids = pts[np.abs(pts[:, 0]) < 0.06]
            v = mids[int(np.argmax(np.abs((mids - a.mean(axis=0)) @ vt[2])))]
            v = v + pull * (mid - v)
            out.append((0.0, float(v[1]), float(v[2])))
        return out
    chosen = [int(np.argmax(np.linalg.norm(pts - mid, axis=1)))]
    d = np.linalg.norm(pts - pts[chosen[0]], axis=1)
    while len(chosen) < n:
        chosen.append(int(np.argmax(d)))
        d = np.minimum(d, np.linalg.norm(pts - pts[chosen[-1]], axis=1))
    out = [pts[i] + pull * (mid - pts[i]) for i in chosen]
    # BeamNG maps a flexbody only onto nodes spread in 3D ("FLEXBODY ERROR ... VY node not found": the protector's
    # sides and rear, their tubes in one upright plane, were not drawn). With a depth asked for, one more node off the
    # set's plane, towards the kart's middle, far enough that its thinnest spread is `depth` of its widest
    for _ in range(2 if depth else 0):         # (a set nearly in a line, the rear's, takes two)
        mean = np.mean(out, axis=0)
        _, sv, vt = np.linalg.svd(np.array(out) - mean)
        if sv[2] >= depth * sv[0]:
            break
        # mostly upright: up (pointing down it went under the ground and the kart spawned on it, tipped 45 deg);
        # mostly level: in towards the kart's middle
        nrm = vt[2]
        if abs(nrm[2]) > 0.5:
            nrm = nrm if nrm[2] > 0 else -nrm
        elif nrm[:2] @ -mean[:2] < 0:
            nrm = -nrm
        for off in np.arange(0.06, 0.40, 0.02):
            q = np.array(out + [mean + off * nrm])
            if np.linalg.svd(q - q.mean(axis=0), compute_uv=False)[2] >= depth * sv[0]:
                break
        out.append(mean + off * nrm)
    return [tuple(float(v) for v in q) for q in out]


def part_points(meshes, pre):
    """Each plastic and protector damage group's mesh vertices, back in the kart's frame (mesh_sets puts them in
    BeamNG's)."""
    out = {}
    for g in (*PLASTIC_GROUPS, *PROTECTOR_GROUPS):
        subs = meshes.get(pre + g[5:].lower())
        if subs:
            out[g] = np.vstack([q[1] for q in subs]) @ B.T          # B is its own inverse
    return out


def chassis_part(variant, car, hp, nodes, mesh_keys, part_points):
    W = hp["wheels"]
    yF, yR = Y_F, Y_R       # layout coordinates: add() stretches them to the real wheelbase (kart_model.warp_y)
    rf, rr = W["RF"]["radius"], W["RR"]["radius"]
    kp_x = W["RF"]["center"][0] - hp["kingpin_inboard"]
    protector = family(variant) == "rental"
    band = VARIANTS[variant]["protector"] == "band"            # v1: the band has no raised rear arches
    pre ="tskart_%s_" % variant

    N = []          # (id, kart pos, groups, weight, extra)
    # the layout below is the frame as drawn in kart_model: 1.04 m wheelbase, stretched to the real 1.12 m
    # by warp_y, and ridden `lift` higher on the axles (rental). Points taken from the wheels or the
    # measured source (world=True) are already where they belong.
    lift = hp["lift"]

    def add(nid, p, groups=("kart_chassis",), w=1.0, world=False, **kw):
        if not world:
            p = (p[0], float(warp_y(p[1])), p[2] + lift)
        N.append((nid, tuple(p), list(groups), w, kw))

    def pair(base, p, **kw):
        x, y, z = p
        add(base + "r", (abs(x), y, z), **kw)
        add(base + "l", (-abs(x), y, z), **kw)

    # ---- rigid frame (steel tubes, floor, seat, engine, protector): weights assigned below
    frame = [("c1", (0.13, 0.80, 0.07)), ("c2", (0.16, yF, 0.055)), ("c3", (0.27, 0.15, 0.05)),
             ("c4", (0.33, -0.15, 0.05)), ("c5", (0.38, -0.45, 0.06)), ("c6", (0.39, yR - 0.08, 0.085))]
    for nid, p in frame:
        pair(nid, p)
    pair("n1", (0.58, 0.25, 0.10))
    pair("n2", (0.61, -0.22, 0.11))
    pair("ra", (0.20, hp["y_rear"], rr), world=True)          # axle bearings, on the axle line
    add("rac", (0.0, hp["y_rear"], rr), world=True)
    pair("kt", (kp_x, yF - 0.012, rf + 0.045))
    pair("kb", (kp_x, yF + 0.012, rf - 0.050))
    # steering rack: the column plate's tie rod ends slide sideways (see the steering section). "sc": the
    # hydros' ends beside the frame rails; "rf"/"rv": the links each rack end hangs on, ahead on the front
    # cross tube and up by the column, both in the rack end's own fore-aft plane so it can only slide across
    pair("sc", (0.155, COL_BASE[1] - TIE_ROD_IN_BACK, COL_PLATE_Z))
    pair("rf", (TIE_ROD_IN_X, 0.80, 0.072))
    pair("rv", (TIE_ROD_IN_X, 0.35, 0.40), groups=("kart_chassis", "steeringrack"), collision=False)
    add("col", (0.0, 0.30, 0.42))
    pair("sb", (0.19, -0.30, 0.34))                   # seat back (kart_model.SEAT_BACK_TOP)
    pair("fb", (0.20, 0.93, 0.07))                    # front bumper tubes
    pair("bb", (0.45, -0.68, 0.10))                   # rear bumper tubes
    add("ref", (0.0, 0.15, 0.05))
    add("up", (0.0, 0.15, 0.32), collision=False)
    # the aluminium floor plate's underside (kart_model: 3 cm under the frame as drawn): the frame nodes sit on
    # the tube centres 2 cm higher, so over a tall kerb the plate sank into it before anything touched and the
    # kart never bottomed. Metal nodes here scrape and spark on the ground like the real plate.
    if protector:
        pair("fpa", (0.14, 0.76, FLOOR_Z))
        pair("fpb", (0.30, 0.38, FLOOR_Z))
        pair("fpc", (0.40, 0.0, FLOOR_Z))
        add("fpm", (0.0, 0.40, FLOOR_Z), groups=("kart_chassis", "fuel"))      # under the tank: carries the fuel
    if protector:
        # between the protector's two stacked tubes (measured layout); higher at the rear arches (v2); on the v1's
        # band, at its middle all round
        pf, pr, ps, psf, psp = PROTECTOR_FRONT, PROTECTOR_REAR, PROTECTOR_SIDE, PROTECTOR_SIDE_F, PROTECTOR_SIDE_P
        zm = 0.105 if band else sum(PROTECTOR_Z) / 2       # between the v2's tubes (kart_model.PROTECTOR_Z)
        if band:
            # on the v1's band's own plan (kart_model.BAND_PLAN; on the right it runs out past the engine, so the
            # side node sits between the two sides' lines): the same places round the kart as the v2's
            left = np.array(BAND_PLAN)

            def on_band(x, y):
                return tuple(float(v) for v in left[int(np.argmin((left[:, 0] - x) ** 2 + (left[:, 1] - y) ** 2))])

            pts = [on_band(0.30, pf), on_band(0.58, pf), on_band(1.0, 0.55), ((BAND_SIDE_P + BAND_ENGINE_X) / 2, 0.05),
                   on_band(1.0, -0.45), on_band(0.62, pr + 0.04), on_band(0.30, pr)]
            pts = [p + (zm,) for p in pts]
        else:
            pts = ((0.30, protector_front_y(0.30), zm), (0.58, protector_front_y(0.58), zm), (psf, 0.55, zm),
                   (psp, 0.05, zm), (ps, -0.45, zm), (0.60, pr + 0.035, 0.18), (0.30, pr, 0.18))
        for i, p in enumerate(pts):
            pair("p%d" % i, p)
    # raised truss: the frame nodes all lie close to one plane, so beams between them alone leave it free
    # to bend and twist out of that plane. A second layer of invisible nodes ~0.3 m up (not in the
    # flexbody, no collision) turns the frame into a 3D truss that only the plastics can move against.
    truss = []
    for i, p in enumerate(((0.22, 0.85, 0.30), (0.35, 0.40, 0.34), (0.45, -0.10, 0.34), (0.45, -0.60, 0.34))):
        pair("t%d" % i, p, groups=("kart_truss",), collision=False)
        truss += ["t%dr" % i, "t%dl" % i]
    # the engine is bolted to the right-hand rails: its mass goes on those frame nodes, no nodes of its own
    eng_mass = 31.0 if family(variant) == "rental" else 18.0
    frame_ids = [n[0] for n in N]
    for nid, _, g, _, _ in N:
        if nid in ENGINE_NODES:
            g.append("kart_engine")
        # the frame bar the protector's ring of nodes: what the protector's struts start from ("kart_strut_base")
        if ("kart_chassis" in g or "kart_truss" in g) and not (nid[0] == "p" and nid[1:2].isdigit()):
            g.append("kart_strut_base")

    # ---- plastic bodywork: light nodes on soft mounts, the only thing that visibly shakes. Each part (PLASTIC_GROUPS)
    # on nodes of its own, spread over its mesh (part_nodes), so it can dent and come off on its own
    plastic, part_of, wing = [], {}, set()
    # (the nodes are what hits a wall: pulled far in, the drawn surface went into the wall first, the user)
    places = {g: part_nodes(part_points[g], PART_NODES[g], pull=0.05, mirror=g in MIRRORED)
              for g in part_points if g in PLASTIC_GROUPS}
    w_part = PLASTIC_MASS / sum(len(q) for q in places.values())
    for group in sorted(places):
        tag = group[5:].lower()                        # nose, front_panel, pod_l, ...
        for i, q in enumerate(places[group]):
            nid = "pp%s%d" % ("".join(w[0] for w in tag.split("_")), i)
            add(nid, q, groups=("kart_plastic", "part_" + tag), w=w_part, world=True)
            plastic.append(nid)
            part_of[nid] = tag
            if tag == "nose" and abs(q[0]) >= WING_X:
                wing.add(nid)
    # ---- the protector's sections, each on nodes of its own spread over its tubes (see PROTECTOR_GROUPS)
    guard = []
    for group in sorted(g for g in part_points if g in PROTECTOR_GROUPS):
        tag = group[5:].lower()                        # protector_front, ...
        for i, q in enumerate(part_nodes(part_points[group], PROTECTOR_NODES[group], depth=PROTECTOR_DEPTH,
                                                pull=0.0)):
            nid = "pk%s%d" % (tag.split("_")[1][:2], i)
            add(nid, q, groups=("part_" + tag,), w=PROTECTOR_NODE, world=True)
            guard.append(nid)
            part_of[nid] = tag

    # ---- steering wheel prop frame (light, soft). Same layout as the game's own cars (pigeon + steer_01a):
    # idX straight back from the wheel centre, idY straight down; baseRotation then tilts the wheel.
    sw = hp["steer"]
    c = sw[:3, 3]
    col_dir = sw[:3, 1] / np.linalg.norm(sw[:3, 1])            # down the column, away from the driver
    steer_tilt = math.degrees(math.acos(max(-1.0, min(1.0, -col_dir[2]))))   # wheel face from horizontal
    for nid, p in (("stw", c), ("stwx", c + (0, -0.12, 0)), ("stwy", c + (0, 0, -0.12))):
        add(nid, tuple(p), groups=("kart_steer",), w=0.5, collision=False, world=True)
    # driver camera aim: the occupant camera looks from cam_back through cam_ref, cam_left to its left.
    # The game gives the driver camera no default pitch, and a kart driver's eyes sit so far above the
    # low wheel that a level view misses it, so the aim frame is tilted down by CAM_PITCH.
    t = math.radians(CAM_PITCH)
    cam_ref = np.array([0.0, 0.0, 0.40])
    for nid, p in (("cam_ref", cam_ref), ("cam_back", cam_ref + 0.3 * np.array([0.0, -math.cos(t), math.sin(t)])),
                   ("cam_left", cam_ref + (-0.3, 0.0, 0.0))):
        add(nid, tuple(p), groups=("kart_cam",), w=0.5, collision=False)
    # the onboard cameras (kart_model.ONBOARD_CAMERAS, AC's F6 views): each looks from its eye node away from its
    # back node ("<tag>b"), up towards its up node ("<tag>u"). BeamNG's own "rotation" for an onboard camera adds
    # itself again every frame (the camera spins), so the aim is nodes: light ones (ONBOARD_NODE) on beams scaled
    # to them, in the camera list as "onboard.<name>"
    onboard = []
    for cam in ONBOARD_CAMERAS:
        name, eye, fwd, fov = onboard_camera(cam, {k: w["center"] for k, w in W.items()})
        up_ = np.array([0.0, 0.0, 1.0]) - fwd * fwd[2]
        up_ /= np.linalg.norm(up_)
        tag = "ob_" + name.lower().replace(" ", "")
        for nid, p in ((tag, eye), (tag + "b", eye - 0.25 * fwd), (tag + "u", eye + 0.25 * up_)):
            add(nid, tuple(p), groups=("kart_cam",), w=ONBOARD_NODE, collision=False, world=True)
        onboard.append((name, tag, fov))

    # ---- knuckles and hubs
    arm, hub_nodes = {}, {}
    for key, side in (("FR", 1), ("FL", -1), ("RR", 1), ("RL", -1)):
        ac_key = {"FR": "RF", "FL": "LF", "RR": "RR", "RL": "LR"}[key]
        cx, cy, cz = W[ac_key]["center"]
        s_ = key[1].lower()
        o, i_ = "w%s_o" % key.lower(), "w%s_i" % key.lower()
        add(o, (cx + side * 0.04, cy, cz), groups=("wheelhub_" + key,), w=1.0, world=True)
        add(i_, (cx - side * 0.04, cy, cz), groups=("wheelhub_" + key,), w=1.0, world=True)
        hub_nodes[key] = (o, i_)
        if key[0] == "F":
            a = "sa" + s_
            add(a, (side * STEER_ARM_END[0], STEER_ARM_END[1], STEER_ARM_END[2]), groups=("knuckle_" + key, "tierod_" + key),
                w=1.0)
            arm[key] = a
            # the stub axle's upper and lower ears round the kingpin bolt: with only the hub and arm nodes the
            # knuckle was a flat triangle at axle height, hinged on two pivots 3 and 6.5 cm off its plane, and
            # a cornering load cambered the wheel ~10 deg on it ("a joint not holding"). Two ears level with
            # the pivots make it a 3D body, as the pigeon's 4-node hub (tools/dev/bng_wheel_load.py). Ears
            # staggered fore and aft measured worse: they turn the kingpin box into diagonals. Toe needs a
            # node off the axle line ahead of it (the caliper mount), against the steering arm behind
            for e, p in (("ku", (kp_x + KNUCKLE_EAR, yF - 0.012, rf + 0.045)),
                         ("kd", (kp_x + KNUCKLE_EAR, yF + 0.012, rf - 0.050)),
                         ("kf", (kp_x + KNUCKLE_EAR, yF + 0.07, rf - lift))):
                # the ears also carry the tie rod's flexbody: BeamNG needs its nodes spread in 3D ("VY node
                # not found" with just the rack end and the arm, and the tie rods were not drawn)
                add(e + s_, (side * p[0], p[1], p[2]), groups=("knuckle_" + key, "tierod_" + key), w=KNUCKLE_NODE)
            for nid, _p, g, _w, _kw in N:
                if nid in ("kt" + s_, "kb" + s_, o, i_):
                    g.append("knuckle_" + key)

    # ---- steering rack: the tie rods' inner rod ends on the column plate
    for key, s_, x in (("FR", "r", TIE_ROD_IN_X), ("FL", "l", -TIE_ROD_IN_X)):
        add("rk" + s_, (x, COL_BASE[1] - TIE_ROD_IN_BACK, COL_PLATE_Z + 0.0075), groups=("steeringrack", "tierod_" + key), w=RACK_NODE,
            collision=False)

    # ---- the drag plate's two nodes across the driver's chest (see DRAG_NODE); the driver is the game's occupant
    drag_nodes = []
    for s_, x in (("r", 1), ("l", -1)):
        add("dg" + s_, (SEAT_OFFSET_X + x * 0.15, -0.15, 0.53), groups=("kart_drag",), w=DRAG_NODE, collision=False)
        drag_nodes.append("dg" + s_)

    # ---- mass: the kart without its driver; everything not fixed above goes into the frame, the engine's on the
    # rails it is bolted to
    wheel_mass = 4 * (RAYS * 2 * HUB_NODE + RAYS * 2 * TYRE_NODE)
    cam_mass = 0.5
    fixed_mass = sum(w for nid, _, _, w, _ in N if nid not in frame_ids) + wheel_mass + cam_mass
    kart_mass = car["mass"] - DRIVER_MASS[family(variant)]
    heavy = {n: HEAVY_NODES[n[:2]] for n in frame_ids if n[:2] in HEAVY_NODES}
    rest = kart_mass - fixed_mass - eng_mass - sum(heavy.values())
    # every frame node at least its floor (FRAME_NODE_MIN, ...; the heavy nodes theirs plus their extra): the 80 kg
    # driver is no longer on the frame, and the kart's own mass is short of the floors plus the engine's share. Each
    # engine node takes the more of its floor and its share, the share scaled down to fit the kart's mass (with mass
    # to spare, the rest spread evenly as before). (Scaling the heavy nodes' extras too left the steering's n1 nodes
    # light under their damped mounts: c*dt/m 1.95 on the v1)
    floor = {n: AXLE_TRUSS_MIN if n[:2] in ("t2", "t3") else OCCUPANT_NODE_MIN if n in OCCUPANT_NODES
             else TRUSS_NODE_MIN if n in truss else FRAME_NODE_MIN for n in frame_ids}
    floor = {n: f + heavy.get(n, 0) for n, f in floor.items()}
    share = {n: eng_mass / len(ENGINE_MOUNT) if n in ENGINE_MOUNT else 0 for n in frame_ids}
    pool = rest + eng_mass + sum(heavy.values())             # all the frame's mass
    if rest / len(frame_ids) >= max(floor.values()):
        W8 = {n: rest / len(frame_ids) + share[n] + heavy.get(n, 0) for n in frame_ids}
    else:
        lo, hi = 0.0, 1.0
        for _ in range(50):
            s = (lo + hi) / 2
            lo, hi = (s, hi) if sum(max(floor[n], s * share[n]) for n in frame_ids) < pool else (lo, s)
        extra = pool - sum(max(floor[n], s * share[n]) for n in frame_ids)
        base = {n: max(floor[n], s * share[n]) for n in frame_ids}
        # the mass to spare goes rearwards, sloped along the kart, so that with the game's default occupant the
        # front axle carries cars.py's front_weight (as in AC): spread evenly it sat on the long nose and front
        # protector, 48% front, and the kart pushed off the throttle and stepped out on it (the user, 2026-12-07)
        at_ = {nid: np.array(p) for nid, p, _, _, _ in N}
        yf = np.mean([at_[n][1] for k in ("FR", "FL") for n in hub_nodes[k]])
        yr = np.mean([at_[n][1] for k in ("RR", "RL") for n in hub_nodes[k]])
        pan = np.mean([at_[n] for n in ("c3r", "c3l", "c4r", "c4l")], axis=0)
        fixed_y = ([(w, at_[nid][1]) for nid, _, _, w, _ in N if nid not in frame_ids]
                   + [(wheel_mass / 2, yf), (wheel_mass / 2, yr), (OCCUPANT_DEFAULT, pan[1] + OCCUPANT_COG[1])])

        def spread(k):
            u = {n: max(0.0, 1 + k * (at_[n][1] - yf) / (yr - yf) - k / 2) for n in frame_ids}
            tot = sum(u.values())
            return {n: base[n] + extra * u[n] / tot for n in frame_ids}

        def front(W):
            items = fixed_y + [(W[n], at_[n][1]) for n in frame_ids]
            y = sum(a * b for a, b in items) / sum(a for a, _ in items)
            return (yr - y) / (yr - yf)
        lo, hi = 0.0, 20.0
        for _ in range(40):
            k = (lo + hi) / 2
            lo, hi = (k, hi) if front(spread(k)) > car["front_weight"] else (lo, k)
        W8 = spread(k)
        print("  %s %.1f kg to spare sloped rearwards (%.1f): %.1f%% on the front wheels with a %d kg occupant "
              "(cars.py %.0f%%)" % (variant, extra, k, front(W8) * 100, OCCUPANT_DEFAULT, car["front_weight"] * 100))
        print("  %s frame nodes held at %.2f kg (the truss %.2f, over the rear axle %.2f, the seat %.2f)"
              ": the engine's share on its rails at %.0f%%" % (variant, FRAME_NODE_MIN, TRUSS_NODE_MIN, AXLE_TRUSS_MIN,
                                                                    OCCUPANT_NODE_MIN, s * 100))
    N = [(nid, p, g, W8.get(nid, w), kw) for nid, p, g, w, kw in N]
    total = sum(w for _, _, _, w, _ in N) + wheel_mass + cam_mass
    cg_x = sum(w * p[0] for _, p, _, w, _ in N) / sum(w for _, _, _, w, _ in N)
    print("  %s centre of gravity %+.1f cm across (+ right, without wheels or driver)" % (variant, cg_x * 100))
    print("  %s mass: target %.0f kg without the driver, nodes %.1f kg (frame nodes %.1f-%.1f kg)" %
          (variant, kart_mass, total, min(W8.values()), max(W8.values())))
    mass = {nid: w for nid, _, _, w, _ in N}
    pos = {nid: np.array(p) for nid, p, _, _, _ in N}

    # ---- beam topology
    stiff = set()
    struct = [n for n in frame_ids if n not in truss]
    for a in struct:
        for d, b in sorted((np.linalg.norm(pos[a] - pos[b]), b) for b in struct if b != a)[:8]:
            if d < 0.9:
                stiff.add(tuple(sorted((a, b))))
        for _d, b in sorted((np.linalg.norm(pos[a] - pos[b]), b) for b in truss)[:3]:
            stiff.add(tuple(sorted((a, b))))
    for i, a in enumerate(truss):              # the truss layer braced in itself
        for b in truss[i + 1:]:
            stiff.add(tuple(sorted((a, b))))
    # knuckle beams: a tight cluster of stiff beams on light nodes. Damped like the frame the explicit step
    # can't hold it ((omega*dt)^2 + 2*c*dt/m over 4, the kart exploded at spawn), so they get KNUCKLE_DAMP of
    # the frame's damping (the pigeon's hub beams: 4 MN/m, damp 50) and the stock links' 500 Hz low-pass;
    # stable even with the low-pass ignored (tools/dev/bng_step_check.py --unfiltered on the chassis)
    knuckle_beams = set()
    for key, s_ in (("FR", "r"), ("FL", "l")):
        o, i_ = hub_nodes[key]
        body = [o, i_, arm[key], "ku" + s_, "kd" + s_, "kf" + s_]       # the knuckle, braced in itself
        for n1 in body:
            for n2 in ("kt" + s_, "kb" + s_):               # hinged on the kingpin pivots
                knuckle_beams.add((n1, n2))
        for j, n1 in enumerate(body):
            for n2 in body[j + 1:]:
                knuckle_beams.add((n1, n2))
    stiff |= knuckle_beams
    for s_ in ("r", "l"):     # rack ends on their two links each, the rack itself and the tie rods
        for b in ("rv" + s_, "rf" + s_, "sa" + s_):
            stiff.add(tuple(sorted(("rk" + s_, b))))
    stiff.add(("rkl", "rkr"))
    for key, s_ in (("RR", "r"), ("RL", "l")):
        o, i_ = hub_nodes[key]
        # the frame round the rear hubs lies nearly in the axle's plane, so it alone barely holds the hub
        # against camber (~14 deg under a cornering load); the raised truss above stands in for the stiff
        # axle shaft in its bearings
        for n1 in (o, i_):
            for n2 in ("c5" + s_, "c6" + s_, "ra" + s_, "n2" + s_, "rac", "c4" + s_, "t2" + s_, "t3" + s_):
                stiff.add((n1, n2))
        stiff.add((o, i_))
    # ---- steering: a rack, as the stock cars have (pigeon). The two rod ends on the column plate (rkr/rkl)
    # slide across the kart, driven by two crossed hydros, and fixed-length tie rods push the steering arms,
    # so the tie rod meshes can follow them (they stood still while the wheels turned). The stroke gives the
    # front wheels steer_lock / steer_ratio degrees at full lock on average. A positive steering input
    # turns right: the arms (behind the kingpins) and so the rack move to the left.
    # The arms swing through a wide arc and lose leverage towards ~60 deg, where a knuckle can go over centre
    # and never come back (the "broken axle" with the wheel flailing), so each knuckle also gets push-only
    # stops (|SUPPORT, as the stock cars' bump stops) that engage STEER_STOP degrees past full lock.
    lock = math.radians(car["steer_lock"] / car["steer_ratio"])
    grid = np.radians(np.arange(-70.0, 70.05, 0.05))
    kn = {}
    for key, s_ in (("FL", "l"), ("FR", "r")):
        kb, kt = pos["kb" + s_], pos["kt" + s_]
        ax = (kt - kb) / np.linalg.norm(kt - kb)

        def turned(n, ang, kb=kb, ax=ax):
            k = np.array([[0, -ax[2], ax[1]], [ax[2], 0, -ax[0]], [-ax[1], ax[0], 0]])
            r = np.eye(3) + math.sin(ang) * k + (1 - math.cos(ang)) * k @ k
            return kb + r @ (pos[n] - kb)

        a, rk = arm[key], "rk" + s_
        tie = np.linalg.norm(pos[a] - pos[rk])
        arc = np.array([turned(a, g) for g in grid])

        def angle(u, arc=arc, rk=rk, tie=tie):
            """Knuckle angle with the rack moved u along x: the tie rod length root nearest straight ahead."""
            err = np.linalg.norm(arc - (pos[rk] + (u, 0.0, 0.0)), axis=1) - tie
            roots = [i for i in range(len(grid) - 1) if err[i] * err[i + 1] <= 0]
            if not roots:                    # the rack past the arm's reach: beyond any lock
                return math.copysign(math.pi / 2, -u)
            return grid[min(roots, key=lambda i: abs(grid[i]))]

        kn[key] = (turned, angle)

    def mean_lock(u):
        return np.mean([(abs(kn[k][1](u)) + abs(kn[k][1](-u))) / 2 for k in kn])

    lo, hi = 0.0, 0.10
    for _ in range(40):                      # rack stroke that gives the target lock
        mid = (lo + hi) / 2
        lo, hi = (mid, hi) if mean_lock(mid) < lock else (lo, mid)
    stroke = (lo + hi) / 2
    hydro_pairs = []
    for rk, sc_, sign in (("rkr", "scl", -1), ("rkl", "scr", 1)):
        hydro_pairs.append((rk, sc_, sign * round(stroke / np.linalg.norm(pos[rk] - pos[sc_]), 4)))
    print("  %s steering rack: stroke +/-%.1f mm" % (variant, stroke * 1000))
    stops = []
    for key in ("FL", "FR"):
        turned, angle = kn[key]
        a = arm[key]
        th_a, th_b = angle(stroke), angle(-stroke)
        full = {1: max(th_a, th_b), -1: min(th_a, th_b)}
        print("  %s steer %s: knuckle %+.1f / %+.1f deg at full lock" % (variant, key, math.degrees(full[1]), math.degrees(full[-1])))
        for d in (1, -1):
            th = full[d] + d * math.radians(STEER_STOP)
            rng = np.linspace(full[-d] + -d * math.radians(STEER_STOP), th + d * math.radians(10), 80)
            cands = []
            for n in (hub_nodes[key][0], hub_nodes[key][1], a):
                for b in frame_ids:
                    if b[0] == "p":            # frame only: the protector takes the knocks
                        continue
                    l = np.array([np.linalg.norm(turned(n, g) - pos[b]) for g in rng])
                    if l[0] > 0.6 or l.min() < 0.08 or np.any(np.diff(l) >= 0):
                        continue               # must shorten all the way through the travel into the stop
                    lt = np.linalg.norm(turned(n, th) - pos[b])
                    lev = abs(np.linalg.norm(turned(n, th + 0.01) - pos[b]) - lt) / 0.01
                    cands.append((lev, n, b, lt / np.linalg.norm(pos[n] - pos[b])))
            cands.sort(reverse=True)
            used = set()
            for _lev, n, b, prec in cands:
                if b in used:
                    continue
                used.add(b)
                stops.append((n, b, round(prec, 4)))
                if len(used) == 2:
                    break
    soft, held = [], {}                        # each part node hangs on its PART_MOUNTS nearest frame nodes, none

    def room(b):                               # holding over its share (the mounts' damping on a light frame node
        return held.get(b, 0) < max(MOUNTS_PER_NODE, int(MOUNTS_PER_NODE * mass[b]))   # strained the 2 kHz step)

    for pnode in plastic:
        near = sorted((np.linalg.norm(pos[pnode] - pos[b]), b) for b in frame_ids)
        near = [c for c in near if mass[c[1]] >= MOUNT_MIN_MASS]
        pick = [c for c in near if room(c[1])][:PART_MOUNTS]
        pick += [c for c in near if c not in pick][:PART_MOUNTS - len(pick)]     # (all near ones full: the nearest)
        for _d, b in pick:
            soft.append((pnode, b))
            held[b] = held.get(b, 0) + 1

    def up_hold(n, mounts):
        return sum(((pos[b] - pos[n]) / np.linalg.norm(pos[b] - pos[n]))[2] ** 2 for b in mounts)
    for tag in sorted(set(part_of[n] for n in plastic)):
        nodes_ = [n for n in plastic if part_of[n] == tag]
        hold = {n: up_hold(n, [b for a, b in soft if a == n]) for n in nodes_}
        if sum(h for n, h in hold.items() if n not in wing) >= UP_HOLD_PART:
            continue
        for n in nodes_:
            if hold[n] < UP_HOLD_NODE and n not in wing:
                t_ = min(truss, key=lambda t: np.linalg.norm(pos[n] - pos[t]))
                soft.append((n, t_))
                held[t_] = held.get(t_, 0) + 1
    shell = []                                 # and each part is braced in itself: all its nodes to each other
    for i, pa in enumerate(plastic):
        shell += [(pa, pb) for pb in plastic[i + 1:] if part_of[pb] == part_of[pa]]
    stw_pairs = [(n, b) for n in ("stw", "stwx", "stwy") for b in ("col", "scr", "scl", "c2r", "c2l", "up")]
    stw_pairs += [(n, b) for n in ("cam_ref", "cam_back", "cam_left") for b in ("c3r", "c3l", "c2r", "c2l", "up", "col")]
    stw_pairs += [("cam_ref", "cam_back"), ("cam_ref", "cam_left"), ("cam_back", "cam_left")]
    stw_pairs += [("stw", "stwx"), ("stw", "stwy"), ("stwx", "stwy")]

    # ---- stiffness: as stiff as each node's mass allows at the 2 kHz step (omega*dt <= OMEGA_DT)
    deg = {}
    for a, b in list(stiff) + [(h[0], h[1]) for h in hydro_pairs] + [(t[0], t[1]) for t in stops]:
        deg[a] = deg.get(a, 0) + 1
        deg[b] = deg.get(b, 0) + 1
    kcap = (OMEGA_DT / 0.0005) ** 2

    def k_of(a, b):
        return min(kcap * mass[a] / deg[a], kcap * mass[b] / deg[b], K_MAX)

    def row(a, b, k, extra=None, damp=1.0):
        mm = min(mass[a] / deg.get(a, 1), mass[b] / deg.get(b, 1))
        # ~0.3 of critical damping, capped so c*dt/m stays under 0.8 for the explicit step (stock cars reach 1.1+)
        opts = {"beamSpring": int(k), "beamDamp": round(damp * min(0.6 * math.sqrt(k * mm), 1600 * mm), 1)}
        if extra:
            opts.update(extra)
        return [a, b, opts]

    def deform(a, b):
        if any(n.startswith("rk") for n in (a, b)):
            return "FLT_MAX"
        if any(n[:2] in ("wr", "ra") for n in (a, b)):
            return AXLE_DEFORM
        if any((n[0] == "p" and n[1:2].isdigit()) or n[:2] in ("fb", "bb") for n in (a, b)):
            return BUMPER_DEFORM
        return FRAME_DEFORM

    beams = [row(a, b, k_of(a, b), {"dampCutoffHz": 500, "beamDeform": "FLT_MAX"}, KNUCKLE_DAMP) if (a, b) in knuckle_beams
             else row(a, b, k_of(a, b), {"beamDeform": deform(a, b)}) for a, b in sorted(stiff)]
    plastic_beams = [[a, b, {"beamSpring": WING_K, "beamDamp": WING_DAMP, "beamDeform": WING_DEFORM,
                             "beamStrength": PART_MOUNT_BREAK, "breakGroup": "part_" + part_of[a]} if a in wing else
                      {"beamSpring": round(PLASTIC_K * MOUNT_SOFT.get(part_of[a], 1.0)),
                       "beamDamp": round(PLASTIC_DAMP * math.sqrt(MOUNT_SOFT.get(part_of[a], 1.0)), 1),
                       "beamDeform": PART_MOUNT_BREAK * 0.6,
                       "beamStrength": PART_MOUNT_BREAK, "breakGroup": "part_" + part_of[a]}] for a, b in soft]
    def flap(a, b):                            # a wing to the nose's middle, or across to the other wing
        return (a in wing) != (b in wing) or (a in wing and b in wing and pos[a][0] * pos[b][0] < 0)

    plastic_beams += [[a, b, {"beamSpring": WING_K, "beamDamp": WING_DAMP, "beamDeform": WING_DEFORM,
                              "beamStrength": "FLT_MAX"} if flap(a, b) else
                       {"beamSpring": round(PART_K * PART_SOFT.get(part_of[a], 1.0)), "beamDamp": PART_DAMP,
                        "beamDeform": round(PART_DEFORM * PART_SOFT.get(part_of[a], 1.0)), "beamStrength": "FLT_MAX"}]
                      for a, b in shell]
    guard_beams = []                           # the protector's sections: braced in themselves, mounted on the frame
    for i, a in enumerate(guard):
        guard_beams += [[a, b, {"beamSpring": PROTECTOR_K, "beamDamp": PROTECTOR_DAMP, "beamDeform": PROTECTOR_DEFORM,
                                "beamStrength": "FLT_MAX"}] for b in guard[i + 1:] if part_of[b] == part_of[a]]
        near = [c for c in sorted((np.linalg.norm(pos[a] - pos[b]), b) for b in struct) if mass[c[1]] >= MOUNT_MIN_MASS]
        pick = [c for c in near if room(c[1])][:PROTECTOR_MOUNTS]   # (as the plastics')
        pick += [c for c in near if c not in pick][:PROTECTOR_MOUNTS - len(pick)]
        # and on the nearest node of the raised truss: the tubes and the frame round them are nearly level, so on those
        # alone a section node was held up and down only at ~17 Hz
        pick += sorted((np.linalg.norm(pos[a] - pos[t]), t) for t in truss)[:1]
        for _d, b in pick:
            held[b] = held.get(b, 0) + 1
            guard_beams.append([a, b, {"beamSpring": PROTECTOR_K, "beamDamp": PROTECTOR_DAMP,
                                       "beamDeform": PROTECTOR_DEFORM, "beamStrength": PROTECTOR_BREAK,
                                       "breakGroup": "part_" + part_of[a]}])
    # and welded to each other where their tubes meet: each on its own frame nodes, the sections moved apart as the
    # frame flexed and the joints opened (the user, 2026-12-07). The nodes of each nearest the other, braced
    # across; they tear like the mounts (no breakGroup: one section coming off doesn't take its neighbours along)
    seams = 0
    for s1, s2 in (("protector_front", "protector_left"), ("protector_front", "protector_right"),
                   ("protector_rear", "protector_left"), ("protector_rear", "protector_right")):
        n1 = [a for a in guard if part_of[a] == s1]
        n2 = [b for b in guard if part_of[b] == s2]
        if not n1 or not n2:
            continue
        e1 = sorted(n1, key=lambda a: min(np.linalg.norm(pos[a] - pos[b]) for b in n2))[:SEAM_NODES]
        e2 = sorted(n2, key=lambda b: min(np.linalg.norm(pos[a] - pos[b]) for a in n1))[:SEAM_NODES]
        guard_beams += [[a, b, {"beamSpring": SEAM_K, "beamDamp": SEAM_DAMP, "beamDeform": PROTECTOR_DEFORM,
                                "beamStrength": PROTECTOR_BREAK}] for a in e1 for b in e2
                        if np.linalg.norm(pos[a] - pos[b]) >= SEAM_MIN]
        seams += 1
    print("  %s protector: %d sections, %d joints welded" % (variant, len({part_of[a] for a in guard}), seams))
    push = set()                               # the protector onto the plastics behind it (PUSH_*)
    for a in guard:
        near = sorted((np.linalg.norm(pos[a] - pos[b]), b) for b in plastic)
        push.update((a, b) for d, b in near[:PUSH_PER_NODE] if d <= PUSH_REACH)
    push_beams = [{"beamPrecompression": PUSH_PRECOMP, "beamType": "|SUPPORT", "beamLongBound": 4}]
    push_beams += [[a, b, {"beamSpring": PUSH_K, "beamDamp": PUSH_DAMP, "beamDeform": "FLT_MAX",
                           "beamStrength": "FLT_MAX"}] for a, b in sorted(push)]
    stop = set()
    for a in guard:
        stop.update((a, b) for d, b in sorted((np.linalg.norm(pos[a] - pos[b]), b) for b in struct)[:STOP_PER_NODE])
    push_beams += [{"beamPrecompression": STOP_PRECOMP}]
    push_beams += [[a, b, {"beamSpring": STOP_K, "beamDamp": STOP_DAMP, "beamDeform": "FLT_MAX",
                           "beamStrength": "FLT_MAX"}] for a, b in sorted(stop)]
    push_beams += [{"beamPrecompression": 1, "beamType": "|NORMAL", "beamLongBound": 1.0}]
    print("  %s protector pushes: %d onto the plastics, %d stops on the frame" % (variant, len(push), len(stop)))
    stw_beams = [[a, b, {"beamSpring": MOUNT_K, "beamDamp": MOUNT_DAMP}] for a, b in stw_pairs]
    # each onboard camera node on the 4 frame nodes nearest it and the nearest truss node (so the frame holds it in
    # 3D, not only in the floor's plane), and on its two siblings
    ob_k, ob_c = MOUNT_K * ONBOARD_NODE / 0.5, MOUNT_DAMP * ONBOARD_NODE / 0.5    # the driver camera's 200 Hz
    truss_ids = [b for b in frame_ids if b in truss]
    for _, tag, _ in onboard:
        trio = (tag, tag + "b", tag + "u")
        for a in trio:
            near = sorted(frame_ids, key=lambda b: np.linalg.norm(pos[a] - pos[b]))
            picks = near[:4] + [b for b in sorted(truss_ids, key=lambda b: np.linalg.norm(pos[a] - pos[b]))
                                if b not in near[:4]][:1]
            stw_beams += [[a, b, {"beamSpring": round(ob_k), "beamDamp": round(ob_c, 2)}] for b in picks]
        stw_beams += [[a, b, {"beamSpring": round(ob_k), "beamDamp": round(ob_c, 2)}]
                      for a, b in ((trio[0], trio[1]), (trio[0], trio[2]), (trio[1], trio[2]))]
    drag_beams = [[t, b, {"beamSpring": MOUNT_K, "beamDamp": MOUNT_DAMP}] for t in drag_nodes
                  for b in ("sbr", "sbl", "c3r", "c3l", "c4r", "c4l", "t1r", "t1l", "t2r", "t2l")]
    drag_beams.append([drag_nodes[0], drag_nodes[1], {"beamSpring": MOUNT_K, "beamDamp": MOUNT_DAMP}])
    # steering damper: the knuckle twists about its kingpin on the tie-rod link at ~15 Hz with under 1% damping.
    # A rolling tyre damps that, a sliding one doesn't, so at full lock at speed the front wheels shimmied
    # and kicked. In a real kart the driver's arms and the column take it out. A pure damper from the outer hub
    # node (the longest lever, ~0.2 m) back to the side bar node behind it, close to the hub's path when it
    # steers, gives ~0.45 of critical (tools/dev/bng_steer_mode.py); 850 Ns/m on ~1 kg nodes is c*dt/m ~0.43
    # at the 2 kHz step, low-passed like the stock suspension links.
    damper_beams = [[hub_nodes[k][0], "n1" + k[1].lower(), {"beamSpring": 0, "beamDamp": STEER_DAMP,
                                                             "dampCutoffHz": 500}] for k in ("FR", "FL")]
    stop_beams = [row(a, b, k_of(a, b), {"beamType": "|SUPPORT", "beamPrecompression": p, "beamLongBound": 4})
                  for a, b, p in stops]
    hydro_rows = [row(a, b, k_of(a, b), {"factor": f, "steeringWheelLock": car["steer_lock"], "inRate": 2.5,
                                          "outRate": 2.5}) for a, b, f in hydro_pairs]
    ks = [r[2]["beamSpring"] for r in beams]
    print("  %s frame beams: %d, %.0f-%.0f kN/m" % (variant, len(beams), min(ks) / 1000, max(ks) / 1000))

    def node_rows():
        rows = [["id", "posX", "posY", "posZ"]]
        rows += [{"selfCollision": False}, {"collision": True}, {"frictionCoef": 0.6},
                 {"nodeMaterial": "|NM_METAL"}]
        for nid, p, g, w, kw in N:
            opts = {"group": g, "nodeWeight": round(w, 3)}
            if kw.get("collision") is False:
                opts["collision"] = False
            rows.append([nid, *r3(bng(p)), opts])
        return rows

    hydros = [["id1:", "id2:"],
              {"beamPrecompression": 1.0, "beamType": "|NORMAL", "beamLongBound": 1, "beamShortBound": 1},
              {"beamDeform": "FLT_MAX", "beamStrength": "FLT_MAX"},
              *hydro_rows]

    cmp_ = COMPOUND[family(variant)]

    def wheel_rows(axle):
        rows = []
        r = rf if axle == "F" else rr
        k1 = "RF" if axle == "F" else "RR"
        width = W[k1]["width"]
        front_brake = car["brake_torque"] * car["brake_front_share"] / 2
        rear_brake = car["brake_torque"] * (1 - car["brake_front_share"]) / 2
        bt = front_brake if axle == "F" else rear_brake
        rows += [{"brakeTorque": "$=%.1f * $brakestrength" % (bt * BRAKE_SCALE)}, {"parkingTorque": 0}, {"brakeSpring": 50},
                 {"enableBrakeThermals": False},
                 {"hasTire": True}, {"radius": round(r, 4)}, {"tireWidth": round(width * 0.92, 4)},
                 {"hubRadius": round(W[k1]["rim_radius"], 4)}, {"hubWidth": round(width * 0.85, 4)},
                 {"wheelOffset": 0.0}, {"numRays": RAYS},
                 # rim: rigid next to the tyre (the stock 10" wheel runs 701k-901k on 0.3 kg nodes)
                 {"hubTreadBeamSpring": 181000, "hubTreadBeamDamp": 5}, {"hubPeripheryBeamSpring": 181000, "hubPeripheryBeamDamp": 5},
                 {"hubSideBeamSpring": 201000, "hubSideBeamDamp": 5}, {"hubReinfBeamSpring": 151000, "hubReinfBeamDamp": 5},
                 {"hubNodeWeight": HUB_NODE}, {"hubNodeMaterial": "|NM_METAL"}, {"hubFrictionCoef": 0.5},
                 # carcass laid out like the stock 165/70R10 race tyre (pigeon), scaled to the kart's size:
                 # a pre-tensioned tread ring and periphery hold the shape. A kart tyre's short sidewall
                 # carries load on its own, so it is stiff in compression too (the pigeon's is 255 N/m per
                 # psi and leaves the load to the air): ~100-180 kN/m once squashed past the pre-tension,
                 # 2-3 mm under the kart's weight (tools/dev/bng_tyre_load.py). The front tyre has only 5.5 cm
                 # of sidewall: softer than 60 kN/m (with 30 kN/m L-beams) a sharp kerb punched a tread node
                 # past the rim and the tyre turned inside out in game (tools/dev/bng_wheel_roll.py kerb runs)
                 {"enableTireLbeams": True}, {"enableTireSideReinfBeams": False}, {"enableTreadReinfBeams": True},
                 {"enableTirePeripheryReinfBeams": True}, {"enableTireReinfBeams": False},
                 {"wheelSideBeamSpring": 60000, "wheelSideBeamDamp": 28},
                 {"wheelSideBeamSpringExpansion": 171000, "wheelSideBeamDampExpansion": 23},
                 {"wheelSideTransitionZone": 0.1, "wheelSideBeamPrecompression": 0.99},
                 # damping low-passed like the stock tyre; the unfiltered part (sidewalls) stays light for
                 # the tyre nodes: above ~1.2 c*dt/m the wheel blows up at spawn (tools/dev/bng_wheel_modes.py)
                 {"wheelTreadBeamSpring": 66000, "wheelTreadBeamDamp": 38, "wheelTreadBeamDampCutoffHz": 500,
                  "wheelTreadBeamPrecompression": 0.99},
                 {"wheelTreadReinfBeamSpring": 41000, "wheelTreadReinfBeamDamp": 32, "wheelTreadReinfBeamDampCutoffHz": 500,
                  "wheelTreadReinfBeamPrecompression": 0.99},
                 {"wheelPeripheryBeamSpring": 36000, "wheelPeripheryBeamDamp": 19, "wheelPeripheryBeamDampCutoffHz": 500,
                  "wheelPeripheryBeamPrecompression": 0.99},
                 {"wheelPeripheryReinfBeamSpring": 36000, "wheelPeripheryReinfBeamDamp": 19,
                  "wheelPeripheryReinfBeamDampCutoffHz": 500, "wheelPeripheryReinfBeamPrecompression": 0.99},
                 # L-beams across the sidewall: the stock tyre's lateral support
                 {"wheelReinfBeamSpring": 30000, "wheelReinfBeamDamp": 77, "wheelReinfBeamDampCutoffHz": 500,
                  "wheelReinfBeamPrecompression": 0.99},
                 {"nodeWeight": TYRE_NODE}, {"nodeMaterial": "|NM_RUBBER"}, {"triangleCollision": False},
                 {"pressurePSI": "$tirepressure_" + axle}, {"dragCoef": 4},
                 {"frictionCoef": round(cmp_["mu"] * car["tyre_grip"], 3)},
                 {"slidingFrictionCoef": round(cmp_["sliding"] or cmp_["mu"] * car["tyre_grip"], 3)},
                 {"stribeckExponent": cmp_["stribeck"]}, {"treadCoef": 1.0},
                 {"noLoadCoef": cmp_["no_load"]}, {"loadSensitivitySlope": 0.0006}, {"fullLoadCoef": cmp_["full_load"]},
                 {"softnessCoef": 0.6},
                 {"skinDragCoef": 6}]
        # the tyre's and rim's springs and dampers scaled with their nodes' mass (WHEEL_SCALE)
        return [{k: v * WHEEL_SCALE if k.startswith(("hub", "wheel")) and k.endswith(("Spring", "SpringExpansion", "Damp",
                                                                                         "DampExpansion")) else v
                 for k, v in r.items()} for r in rows]

    pw = [["name", "hubGroup", "group", "node1:", "node2:", "nodeS", "nodeArm:", "wheelDir"]]
    pw += wheel_rows("F")
    pw.append(["FR", "wheelhub_FR", "tire_FR", hub_nodes["FR"][0], hub_nodes["FR"][1], 9999, "c2r", 1, {}])
    pw.append(["FL", "wheelhub_FL", "tire_FL", hub_nodes["FL"][0], hub_nodes["FL"][1], 9999, "c2l", -1, {}])
    pw += wheel_rows("R")
    # nodeArm must sit off the axle line (it is the torque-reaction lever)
    pw.append(["RR", "wheelhub_RR", "tire_RR", hub_nodes["RR"][0], hub_nodes["RR"][1], 9999, "c5r", 1, {}])
    pw.append(["RL", "wheelhub_RL", "tire_RL", hub_nodes["RL"][0], hub_nodes["RL"][1], 9999, "c5l", -1, {}])

    flex = [["mesh", "[group]:", "nonFlexMaterials"],
            *[[k, ["kart_chassis"]] for k in (pre + "body",) if k in mesh_keys],
            *[[k, ["kart_plastic"]] for k in (pre + "plastic",) if k in mesh_keys],
            # the protector's struts run from the frame to the protector's bushes: each end rides on what it is bolted
            # to (drawn with the frame, the ring of protector nodes included, they came apart from the bushes when the
            # protector was knocked in, the user)
            *[[k, ["kart_strut_base", *("part_" + g[5:].lower() for g in PROTECTOR_GROUPS)]]
              for k in (pre + "struts",) if k in mesh_keys],
            *[[pre + n[5:].lower(), ["part_" + n[5:].lower() if n in part_points
                                     else "kart_engine" if n == "PART_ENGINE" else "kart_chassis"]]
              for n in sorted(nodes) if n.startswith("PART_") and pre + n[5:].lower() in mesh_keys],
            # the column plate slides with the rack ends; the rack links' upper ends give its frame depth
            [pre + "steerplate", ["steeringrack"]]]
    for key in ("FR", "FL"):
        ac_key = {"FR": "RF", "FL": "LF"}[key]
        flex.append([pre + "spindle_" + ac_key, ["knuckle_" + key]])
        flex.append([pre + "tierod_" + ac_key, ["tierod_" + key, "steeringrack"]])
    for key in ("FR", "FL", "RR", "RL"):
        ac_key = {"FR": "RF", "FL": "LF", "RR": "RR", "RL": "LR"}[key]
        flex.append([pre + "wheel_" + ac_key, ["wheel_" + key, "wheelhub_" + key]])
        flex.append([pre + "tire_" + ac_key, ["wheel_" + key, "tire_" + key]])

    eye = np.array([DRIVER_EYE_X, hp["steer"][1, 3] - DRIVER_EYE_BACK, DRIVER_EYE_Z])   # the driver's eyes
    def drag_plate():
        tris = [("dgl", "dgr", "c4r"), ("dgl", "c4r", "c4l")]
        frontal = sum(abs(np.cross(pos[b] - pos[a], pos[c] - pos[a])[1]) / 2 for a, b, c in tris)
        cda = car["drag_area"] * (bng_drag_scale(rr) if protector else 1.0)
        coef = round(100 * cda / frontal, 1)
        print("  %s drag plate: %.2f m2 frontal, dragCoef %.0f%% (Cd x A %.2f m2)" % (variant, frontal, coef, cda))
        return [["id1:", "id2:", "id3:"], {"triangleType": "NONCOLLIDABLE", "dragCoef": coef, "liftCoef": 0},
                *[list(t) for t in tris], {"dragCoef": 100, "liftCoef": 100, "triangleType": "NORMAL"}]

    # the driver's seat: the game's occupant, laid back on the seat (OCCUPANT_*), its camera on the kart's eyes
    def occupant_slot():
        # BeamNG (jbeam/utils.lua) turns the part's nodes by nodeRotate1 about the origin, then moves them by
        # nodeMove in the turned axes: p' = R (p + move). Negative x lies the top back (the covet's reclined -10)
        def rot(a):
            c_, s = math.cos(a), math.sin(a)
            return np.array([[1, 0, 0], [0, c_, s], [0, -s, c_]])
        e = np.array(bng(eye))
        pan = np.mean([pos[n] for n in ("c3r", "c3l", "c4r", "c4l")], axis=0)
        s_t = np.array(bng((SEAT_OFFSET_X, pan[1], pan[2] + OCCUPANT_SEAT_UP)))
        best = None
        for d in np.arange(0.0, 60.01, 0.5):        # how far it lies back: its bottom nearest the seat target
            R = rot(math.radians(d))
            moved = e - R @ np.array(OCCUPANT_CAM)
            err = np.linalg.norm(R @ np.array(OCCUPANT_BOTTOM) + moved - s_t)
            if best is None or err < best[0]:
                best = (err, d, R.T @ e - np.array(OCCUPANT_CAM), R @ np.array(OCCUPANT_BOTTOM) + moved - s_t)
        err, recline, move, off = best
        print("  %s driver: the game's occupant laid back %.1f deg, its bottom %.0f mm off the seat target "
              "(%+.0f across, %+.0f back, %+.0f up)" % (variant, recline, err * 1000, *(off * (1000, 1000, 1000))))
        return ["seat_occupant_" + SEAT_ID,["seat_occupant"], [], "occupant_generic", "Driver", {
            "coreSlot": True,
            "nodeMove": {"x": round(float(move[0]), 4), "y": round(float(move[1]), 4), "z": round(float(move[2]), 4)},
            "nodeRotate1": {"x": -recline, "y": 0, "z": 0},
            "variables": {
                "$seatID": SEAT_ID, "$isDriver": "LHD", "$seatName": "Driver", "$seatSide": "left",
                # the head kept level on the laid-back torso (the mesh only to 30 deg)
                "$occupant_camPitch": round(min(recline, 30.0), 1),
                # the view aimed by the kart's own frame, tilted down CAM_PITCH (see cam_ref)
                "$occupant_camNodeRef": "cam_ref", "$occupant_camNodeLeft": "cam_left",
                "$occupant_camNodeBack": "cam_back",
                "$TriggerHighlightMesh": pre + "seat",
                "$occupantDragCoef": 1,
                # on the seat pan's rails (front c3, back c4) and the seat back's top; no rigifier (OCCUPANT_NODE_MIN)
                **{"$occupant_attachnode" + k: n for k, n in zip(("FR", "FL", "RR", "RL", "TR", "TL"), OCCUPANT_NODES)}}}]

    # the setup's ballast (the Ballast slot, empty by default): a part per weight, its blocks' mesh and a node of that
    # weight at their middle, held to the nearest frame nodes, each beam a quarter as stiff as the frame node's own beams
    # (on top of them, its share of the step's budget) and no stiffer than the ballast's mass allows
    ballast_slot, ballast = "techspeed_ballast_" + variant, {}
    for kg, c in sorted(hp.get("ballast", {}).items()):
        near = sorted((float(np.linalg.norm(pos[b] - c)), b) for b in struct
                      if mass[b] >= MOUNT_MIN_MASS and b not in ("ref", "up", "col"))[:4]   # (frame, not the aim nodes)
        rows = []
        for _d, b in near:
            k = min(0.25 * kcap * mass[b] / deg[b], kcap * kg / len(near), K_MAX)
            mm = min(0.25 * mass[b] / deg[b], kg / len(near))
            rows.append(["blst", b, {"beamSpring": int(k), "beamDamp": round(min(0.6 * math.sqrt(k * mm), 1600 * mm), 1)}])
        ballast["%s_%02d" % (ballast_slot, kg)] = {
            "information": {"authors": "", "name": "Ballast %d kg" % kg, "value": 10 * kg},
            "slotType": ballast_slot,
            "flexbodies": [["mesh", "[group]:", "nonFlexMaterials"], [pre + "ballast_kg%02d" % kg, ["kart_chassis"]]],
            "nodes": [["id", "posX", "posY", "posZ"],
                      {"selfCollision": False, "collision": False, "nodeMaterial": "|NM_METAL", "frictionCoef": 0.6,
                       "group": "techspeed_ballast", "nodeWeight": kg},
                      ["blst", *r3(bng(c))], {"group": ""}],
            "beams": [["id1:", "id2:"],
                      {"beamType": "|NORMAL", "beamPrecompression": 1, "beamLongBound": 1, "beamShortBound": 1},
                      {"beamDeform": "FLT_MAX", "beamStrength": "FLT_MAX"}, *rows],
        }
    if ballast:
        print("  %s ballast node held to %s" % (variant, ", ".join(r[1] for r in rows)))

    part = {
        "information": {"authors": "", "name": "Techspeed %s chassis" % variant.replace("_", " ").title().replace("V1", "v1"),
                        "value": 4000},
        "slotType": "techspeed_chassis",
        "slots2": [["name", "allowTypes", "denyTypes", "default", "description"],
                   ["techspeed_engine_" + family(variant), ["techspeed_engine_" + family(variant)], [],
                    "techspeed_engine_%s" % ("gx390" if family(variant) == "rental" else "125"), "Engine", {"coreSlot": True}],
                   ["paint_design", ["paint_design"], [], "techspeed_livery_1", "Livery"],
                   occupant_slot()] + ([[ballast_slot, [ballast_slot], [], "", "Ballast"]] if ballast else []),
        "refNodes": [["ref:", "back:", "left:", "up:"], ["ref", "rac", "c3l", "up"]],
        # the tuning menu (Vehicle Config, Tuning), as AC's setup screen has them; each starts at the kart's own
        "variables": [VARIABLE_COLUMNS,
                      ["$brakestrength", "range", "", "Brakes", 1, BRAKE_POWER[0] / 100, 1, "Brake Power",
                       "The rear brake's torque, as a share of the kart's", {"stepDis": 0.01}],
                      ["$tirepressure_F", "range", "psi", "Wheels", TYRE_PSI, *TYRE_PSI_RANGE, "Front Tyre Pressure",
                       "Cold pressure of the front tyres", {"stepDis": 0.5}],
                      ["$tirepressure_R", "range", "psi", "Wheels", TYRE_PSI, *TYRE_PSI_RANGE, "Rear Tyre Pressure",
                       "Cold pressure of the rear tyres", {"stepDis": 0.5}],
                      ["$fuel", "range", "L", "Chassis", car["fuel_l"], 1, car["fuel_max"], "Fuel",
                       "Fuel in the tank at the start", {"stepDis": 0.5}]],
        # an open kart: the driver's camera hears the outside sound. The occupant's camera counts as inside (isInside),
        # so no cabin filter; the engine sound sits on the engine node, so up beside it in the seat it's louder
        "sounds": {"cabinFilterCoef": 0},
        # (the driver's camera is the occupant's: occupant_slot)
        "cameraExternal": {"distance": 3.0, "distanceMin": 1.5, "offset": {"x": 0, "y": 0.0, "z": 0.45}, "fov": 65},
        # the onboard cameras on their own aim nodes (no x/y/z here, so the game adds no node of its own)
        "camerasInternal": [["name", "idCam:", "idBack:", "idUp:", "fov"],
                            *[[name, tag, tag + "b", tag + "u", fov] for name, tag, fov in onboard]],
        "nodes": node_rows(),
        "beams": [["id1:", "id2:"],
                  {"beamType": "|NORMAL", "beamPrecompression": 1, "beamLongBound": 1, "beamShortBound": 1},
                  {"beamDeform": "FLT_MAX", "beamStrength": "FLT_MAX"},
                  *beams,
                  {"beamDeform": 20000, "beamStrength": "FLT_MAX"},
                  *plastic_beams, *guard_beams, *push_beams, *stw_beams, *damper_beams,
                  {"beamDeform": "FLT_MAX", "beamStrength": "FLT_MAX"}, *stop_beams, *drag_beams,
                  {"beamDeform": "FLT_MAX", "beamStrength": "FLT_MAX"}],
        "hydros": hydros,
        "triangles": drag_plate(),
        "pressureWheels": pw,
        "flexbodies": flex,
        "props": [["func", "mesh", "idRef:", "idX:", "idY:", "baseRotation", "rotation", "translation",
                   "min", "max", "offset", "multiplier"],
                  ["steering", pre + "steeringwheel", "stw", "stwx", "stwy",
                   {"x": -round(steer_tilt, 1), "y": 180, "z": 90},
                   {"x": 0, "y": 0, "z": 1}, {"x": 0, "y": 0, "z": 0}, -1000, 1000, 0, 1],
                  # the pedals: on the wheel's frame, laid out in its axes (mesh_sets), turned about their pivots
                  # (the prop's origin) around the kart's lateral axis, the wheel mesh's x (to the left): a
                  # positive turn about it takes the plate's top forwards. The travel goes in the rotation, the
                  # input (0-1) is clamped to min/max after the multiplier (as the atv's throttle): with the travel
                  # as the multiplier and max 1 the pedals turned 1 degree
                  ["throttle", pre + "pedal_gas", "stw", "stwx", "stwy", {"x": -round(steer_tilt, 1), "y": 180, "z": 90},
                   {"x": PEDAL_TRAVEL["gas"], "y": 0, "z": 0}, {"x": 0, "y": 0, "z": 0}, 0, 1, 0, 1],
                  ["brake", pre + "pedal_brake", "stw", "stwx", "stwy", {"x": -round(steer_tilt, 1), "y": 180, "z": 90},
                   {"x": PEDAL_TRAVEL["brake"], "y": 0, "z": 0}, {"x": 0, "y": 0, "z": 0}, 0, 1, 0, 1]],
        "energyStorage": [["type", "name"], ["fuelTank", "mainTank"]],
        "mainTank": {"energyType": "gasoline", "fuelCapacity": car["fuel_max"], "startingFuelCapacity": "$fuel",
                     "fuel": {"[engineGroup]:": ["fuel"]}},
    }
    return part, ballast


def engine_part(car_id, car, variant, r_tyre):
    ratio = car["chain"][1] / car["chain"][0]
    two_stroke = variant == "racing"
    friction, dyn_friction = (1.2, 0.0004) if not two_stroke else (0.8, 0.00012)
    # BeamNG takes its torque table as gross and subtracts the engine's friction from it (combustionEngine.lua),
    # while cars.py has Honda's net figures, so the friction goes back on: what comes out is Honda's torque. The
    # governor closes the throttle as in the AC build (cars.governed_torque); maxRPM only backs it up.
    tq = [["rpm", "torque"]] + [[int(r), round(t + friction + dyn_friction * r * math.pi / 30, 2) if t > 0 else 0]
                                for r, t in governed_torque(car)]
    chain_loss = bng_chain_loss(car, r_tyre)
    print("  %s: top %.1f km/h, chain loss %.1f%%" % (car_id, model_top_speed(car, r_tyre) * 3.6, chain_loss * 100))
    sample = "I3_2" if not two_stroke else "I3_3"
    clutch = {"engageRPMStart": car["clutch_engage"][0], "engageRPMEnd": car["clutch_engage"][1],
              "additionalEngineInertia": 0.005}
    if not two_stroke:
        # a rental clutch only holds a little over the engine's peak torque, so it slips rather than bogs the
        # Honda, and the slip heats a ~1.2 kg drum and shoes cooling in open air (time constant ~40 s).
        # A standing start on the tall chain puts ~27 kJ into it (+45 C); flat out through slow corners it
        # climbs past the warning at 150 C and from 200 C loses grip and slips more, damaged at 320 C.
        # (export_ac.CLUTCH_THERMALS: the AC build's CSP script runs the same model)
        th = CLUTCH_THERMALS
        clutch.update({"lockTorque": round(max(t for _, t in car["torque"]) * car["clutch_lock"], 1),
                       "clutchMass": th["mass"], "clutchSpecificHeat": th["cp"], "coolingCoef": th["cool"] / 20.0,
                       "warningTemp": th["warn"], "maxSafeClutchTemp": th["safe"], "clutchOverheatRange": th["span"],
                       "maxClutchTemp": th["ruin"]})
    return {
        "information": {"authors": "", "name": "%s (%s)" % (car["engine"], car["bhp"]), "value": 1500},
        "slotType": "techspeed_engine_" + family(variant),
        # the sprocket, over the same range as AC's setup (cars.py chain_options), the kart's own first
        "variables": [VARIABLE_COLUMNS,
                      ["$finaldrive", "range", ":1", "Gearing", round(ratio, 4),
                       round(min(b / a for a, b in car["chain_options"]), 3), round(max(b / a for a, b in car["chain_options"]), 3),
                       "Sprockets", "Chain ratio, axle sprocket teeth over the engine's (%d/%d)" % (car["chain"][1], car["chain"][0]),
                       {"stepDis": 0.01}]],
        "powertrain": [["type", "name", "inputName", "inputIndex"],
                       ["combustionEngine", "mainEngine", "dummy", 0],
                       # direct drive, as the real kart: no gearbox, so no neutral and no reverse, only the one
                       # chain ratio; the centrifugal clutch on the engine engages as the throttle revs it up and
                       # lets go when the pedal comes back (it fed a CVT "gearbox" with R/N/D modes)
                       ["centrifugalClutch", "clutch", "mainEngine", 1, {"uiName": "Centrifugal Clutch"}],
                       ["differential", "rearAxle", "clutch", 1,
                        {"diffType": "locked", "lockTorque": 50000, "gearRatio": "$finaldrive", "uiName": "Chain + solid axle",
                         "defaultVirtualInertia": 0.05, "friction": 0.4, "dynamicFriction": 0.0003,
                         "torqueLossCoef": chain_loss}],
                       ["shaft", "wheelaxleRR", "rearAxle", 1, {"connectedWheel": "RR", "friction": 0.2}],
                       ["shaft", "wheelaxleRL", "rearAxle", 2, {"connectedWheel": "RL", "friction": 0.2}]],
        "mainEngine": {
            "torque": tq, "idleRPM": car["idle"], "maxRPM": car["limiter"], "revLimiterRPMDrop": 200,
            "inertia": car["engine_inertia"], "friction": friction, "dynamicFriction": dyn_friction,
            "engineBrakeTorque": 2.5 if not two_stroke else 3.0,
            "burnEfficiency": [[0, 0.12], [0.05, 0.2], [0.4, 0.28], [0.7, 0.3], [1, 0.27]],
            "energyStorage": "mainTank", "requiredEnergyType": "gasoline",
            "thermalsEnabled": False,
            "torqueReactionNodes:": ["c4r", "c5r", "c5l"],     # heavy frame rails under the engine
            "uiName": "Engine", "soundConfig": "soundConfig", "soundConfigExhaust": "soundConfigExhaust",
            "starterSample": "event:>Engine>Starter>i4_2011_eng", "starterSampleExhaust": "event:>Engine>Starter>i4_2011_exh",
            "shutOffSampleEngine": "event:>Engine>Shutoff>i4_2011_eng", "shutOffSampleExhaust": "event:>Engine>Shutoff>i4_2011_exh",
            "starterVolume": 0.5, "starterVolumeExhaust": 0.5, "shutOffVolumeEngine": 0.5, "shutOffVolumeExhaust": 0.5,
            "idleRPMStartRate": 2, "idleRPMStartCoef": 1,
        },
        "soundConfig": {"sampleName": sample + "_engine", "intakeMuffling": 0.8, "mainGain": -4,
                        "onLoadGain": 1.0, "offLoadGain": 0.6, "maxLoadMix": 0.7, "minLoadMix": 0,
                        "lowShelfGain": -6, "lowShelfFreq": 160, "highShelfGain": 4, "highShelfFreq": 6000,
                        "eqLowGain": 0, "eqLowFreq": 250, "eqLowWidth": 0.1, "eqHighGain": 2, "eqHighFreq": 900,
                        "eqHighWidth": 0.1, "fundamentalFrequencyCylinderCount": 1, "eqFundamentalGain": -2},
        "soundConfigExhaust": {"sampleName": sample + "_exhaust", "mainGain": -2, "onLoadGain": 1.0, "offLoadGain": 0.3,
                               "maxLoadMix": 0.8, "minLoadMix": 0, "lowShelfGain": -6, "lowShelfFreq": 120,
                               "highShelfGain": 3, "highShelfFreq": 5000, "eqLowGain": -2, "eqLowFreq": 400,
                               "eqLowWidth": 0.1, "eqHighGain": 3, "eqHighFreq": 1500, "eqHighWidth": 0.2,
                               "fundamentalFrequencyCylinderCount": 1, "eqFundamentalGain": -2},
        "clutch": clutch,
        # with no "gearbox" device the vehicle controller runs its pass-through "dummy" shift logic: throttle and
        # brake straight through, no gear to select (game lua: vehicleController.lua, shiftLogic/dummy.lua)
        "vehicleController": {"shiftLogicName": "dummy"},
        # the rental's brake pedal frees the clutch (lua/controller/techspeed_brakeclutch.lua, BRAKE_CLUTCH_LUA)
        **({"controller": [["fileName"], ["techspeed_brakeclutch", {"brakeFrom": car["brake_clutch"][0],
                                                                    "brakeTo": car["brake_clutch"][1]}]]}
           if car.get("brake_clutch") else {}),
    }


# the rental's brake-clutch interlock: BeamNG's centrifugalClutch has no brake input, but it reads its lockTorque
# every step, so this vehicle controller (loaded from the vehicle's own lua/controller folder) scales it down to
# nothing as the brake pedal goes on. The AC build's clutch script does the same (export_ac.CLUTCH_SCRIPT).
BRAKE_CLUTCH_LUA = """\
-- Techspeed rental kart: the brake pedal frees the centrifugal clutch; it only couples with the brake off.
local M = {}
M.type = "auxiliary"
M.relevantDevice = nil

local clutch, baseLock
local brakeFrom, brakeTo = 0.05, 0.2

local function init(jbeamData)
  brakeFrom = jbeamData.brakeFrom or brakeFrom
  brakeTo = jbeamData.brakeTo or brakeTo
  clutch = powertrain.getDevice("clutch")
  baseLock = clutch and clutch.lockTorque
end

local function updateGFX(dt)
  if not clutch or not baseLock then return end
  -- only for a human driver: an AI riding brake and throttle together would lose its drive (as AC's AI did)
  if ai and ai.mode and ai.mode ~= "disabled" then
    clutch.lockTorque = baseLock
    return
  end
  local x = clamp(((electrics.values.brake or 0) - brakeFrom) / (brakeTo - brakeFrom), 0, 1)
  clutch.lockTorque = baseLock * (1 - x * x * (3 - 2 * x))
end

local function reset()
  if clutch and baseLock then clutch.lockTorque = baseLock end
end

M.init = init
M.updateGFX = updateGFX
M.reset = reset
return M
"""


# the timing sensor's light on the front panel (kart_model._timing_sensor): blinks slowly, always on, as AC's does
# (export_ac.csp_plastics); the glowMap reads the value
SENSOR_GLOW = {"tskart_sensor_led": {"simpleFunction": {"techspeed_sensor": 1}, "off": "tskart_sensor_led_off",
                                     "on": "tskart_sensor_led_on"}}
SENSOR_LUA = """\
-- Techspeed rental kart: the timing sensor's green light on the front panel blinks slowly.
local M = {}
M.type = "auxiliary"
M.relevantDevice = nil

local EVERY, LIT = 1.6, 0.35             -- s: a blink each, and how long it is lit
local clock = 0

local function init()
  clock = math.random() * EVERY          -- (not every kart's at once)
  electrics.values.techspeed_sensor = 0
end

local function updateGFX(dt)
  clock = (clock + dt) % EVERY
  electrics.values.techspeed_sensor = clock < LIT and 1 or 0
end

M.init = init
M.updateGFX = updateGFX
return M
"""


# ----------------------------------------------------------------- export
def export(out_root):
    vdir = os.path.join(out_root, "vehicles", MODEL)
    if os.path.isdir(vdir):
        shutil.rmtree(vdir)
    os.makedirs(vdir)
    jb = {MODEL: {
        "information": {"authors": "", "name": "Techspeed Kart"},
        "slotType": "main",
        "slots2": [["name", "allowTypes", "denyTypes", "default", "description"],
                   ["techspeed_chassis", ["techspeed_chassis"], [], "techspeed_chassis_rental", "Chassis", {"coreSlot": True}]],
        # KART_PROBE=1 builds in the debug probe (tools/dev/bng_probe.lua): which node runs away when the kart goes
        # unstable in game, written to beamng.log
        "controller": [["fileName"], ["vehicleController", {}], ["techspeed_sensor", {}]] +
                      ([["techspeed_probe", {}]] if PROBE else []),
        "glowMap": SENSOR_GLOW,
        "scaledragCoef": 1,
        "variables": [VARIABLE_COLUMNS],
    }}
    variants = []
    for variant in BUILD_VARIANTS:
        car_ids = [c for c in CARS if CARS[c]["variant"] == variant]
        car0 = CARS[car_ids[0]]
        bb.open_source(os.path.join(ROOT, "source", variant, variant + ".blend"))
        nodes, baked = bb.collect(optional=True)
        hp = hardpoints(nodes, [b for b in baked if not b.optional])
        hp["ballast"] = ballast_points(nodes, baked)
        meshes = mesh_sets(variant, nodes, baked)
        # (the parts' own shapes place their nodes, not the timing sensor, which only rides on the front panel)
        bare = mesh_sets(variant, nodes, [b for b in baked if b.node != "SENSOR"])
        mats = sorted({s[0] for subs in meshes.values() for s in subs})
        # the steering wheel prop is laid out like steer_01a but kept in the vehicle's own DAE, so (as the
        # stock cars do with theirs, e.g. etk800_steer) its node sits where the wheel is: the game draws a
        # vehicle-DAE prop at its node position, carried by the ref frame. At the origin it was drawn under
        # the floor tray. Only the translation counts; the orientation comes from baseRotation.
        def place(k):
            m4 = np.eye(4)
            if k.endswith("steeringwheel"):
                m4[:3, 3] = r3(bng(hp["steer"][:3, 3]))
                return m4
            for node, name in PEDAL_NODES.items():      # the pedals' props sit at their pivots
                if k.endswith(name):
                    m4[:3, 3] = r3(bng(bb.node_world(nodes, node)[:3, 3]))
                    return m4
            return None

        collada.write(os.path.join(vdir, "tskart_%s.dae" % variant), [(k, v, place(k)) for k, v in meshes.items()],
                      mats)
        print("  %s: %d triangles" % (variant, sum(len(s[4]) for subs in meshes.values() for s in subs)))
        jb["techspeed_chassis_" + variant], ballast = chassis_part(variant, car0, hp, nodes, set(meshes),
                                                                   part_points(bare, "tskart_%s_" % variant))
        jb.update(ballast)
        for cid in car_ids:
            eng_key = cid.split("_")[-1]
            ename = {"9hp": "gx270", "11hp": "gx340", "13hp": "gx390", "125": "125"}[eng_key]
            jb["techspeed_engine_" + ename] = engine_part(cid, CARS[cid], variant, hp["wheels"]["RR"]["radius"])
        tdir = os.path.join(ROOT, "source", variant, "textures")
        for skin in skins_for(variant):
            shutil.copytree(os.path.join(skins_dir(variant), skin), os.path.join(vdir, variant, "skins", skin),
                            ignore=shutil.ignore_patterns("preview*.jpg"))
        for fn in os.listdir(tdir):
            if fn.endswith(".png"):
                shutil.copy(os.path.join(tdir, fn), vdir)
        variants.append(variant)
    # liveries: shared slots, each variant mapping s1..sN to its own artwork (the rental fleets: kart numbers)
    names = {v: list(skins_for(v)) for v in variants}
    for i in range(max(len(n) for n in names.values())):
        nums = sorted({names[v][i].split("_")[0].lstrip("0") for v in variants if i < len(names[v])})
        jb["techspeed_livery_%d" % (i + 1)] = {"information": {"authors": "", "name": "Kart #%s" % "/".join(nums), "value": 100},
                                               "slotType": "paint_design", "skinName": "s%d" % (i + 1)}
    json.dump(jb, open(os.path.join(vdir, MODEL + ".jbeam"), "w", encoding="utf-8"), indent=1)
    json.dump(materials_json(variants), open(os.path.join(vdir, "main.materials.json"), "w", encoding="utf-8"), indent=1)
    os.makedirs(os.path.join(vdir, "lua", "controller"))
    with open(os.path.join(vdir, "lua", "controller", "techspeed_sensor.lua"), "w", encoding="utf-8", newline="\n") as f:
        f.write(SENSOR_LUA)
    if any(c.get("brake_clutch") for c in ACTIVE_CARS.values()):
        with open(os.path.join(vdir, "lua", "controller", "techspeed_brakeclutch.lua"), "w", encoding="utf-8", newline="\n") as f:
            f.write(BRAKE_CLUTCH_LUA)
    if PROBE:
        shutil.copy(os.path.join(ROOT, "tools", "dev", "bng_probe.lua"), os.path.join(vdir, "lua", "controller", "techspeed_probe.lua"))

    for cid in ACTIVE_CARS:
        pc = cid.replace("techspeed_", "")                   # rental_9hp, rental_v1_9hp, ...
        car = CARS[cid]
        eng = {"9hp": "gx270", "11hp": "gx340", "13hp": "gx390", "125": "125"}[cid.split("_")[-1]]
        parts = {"techspeed_chassis": "techspeed_chassis_" + car["variant"],
                 "techspeed_engine_" + family(car["variant"]): "techspeed_engine_" + eng,
                 "paint_design": "techspeed_livery_1"}
        peak_kw = max(t * r * 2 * math.pi / 60 for r, t in car["torque"]) / 1000
        kart_mass = round(car["mass"] - DRIVER_MASS[family(car["variant"])])
        json.dump({"format": 2, "model": MODEL, "parts": parts}, open(os.path.join(vdir, pc + ".pc"), "w", encoding="utf-8"), indent=2)
        json.dump({"Configuration": car["name"].replace("Techspeed ", ""),
                   "Description": "%s, %s, %d kg without the driver (the game seats you, 89 kg by default)." % (
                       car["engine"], car["bhp"], kart_mass),
                   "Config Type": "Factory", "Drivetrain": "RWD",
                   "Transmission": "Direct drive", "Fuel Type": "Gasoline", "Induction Type": "NA",
                   "Propulsion": "ICE", "Power": round(peak_kw * 1.341, 1), "Weight": kart_mass,
                   "Value": 6000 if family(car["variant"]) == "rental" else 9000,
                   "Population": 0}, open(os.path.join(vdir, "info_%s.json" % pc), "w", encoding="utf-8"), indent=2)
    json.dump({"Name": "Techspeed Kart", "Brand": "Techspeed", "Author": "", "Country": "Brazil", "Body Style": "Kart",
               "Type": "Car", "Description": "Techspeed rental kart, built from photos of the real kart.",
               "default_pc": "rental_13hp", "Years": {"min": 2015, "max": 2026},
               "paints": {"Black": {"baseColor": [0.02, 0.02, 0.02, 1.2], "metallic": 0, "roughness": 0.5,
                                    "clearcoat": 0, "clearcoatRoughness": 0}}},
              open(os.path.join(vdir, "info.json"), "w", encoding="utf-8"), indent=2)
    print("BeamNG: wrote", vdir)
    return vdir


if __name__ == "__main__":
    export(os.path.join(ROOT, "build", "beamng"))
