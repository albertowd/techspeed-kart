"""rFactor 2 physics for the rental karts (tools/export_rf2.py calls it), first version: written from the kart's own data
(cars.py, the source's wheel nodes) onto Studio 397's SkipBarber sample files (ModDev/Vehicles/SkipBarber, read from
the game's folder, not kept here), which give the file layouts and everything the kart doesn't set.

    ts_<variant>_chassis.ini      the chassis (rF2's UltraChassis, the sample's file with every body and link moved):
                                  the frame as two halves on a stiff joint, the wheels and spindles where the source
                                  has them, each on four short links and a steering / toe link (a kart has no
                                  suspension: the corners' springs are stiff and short; the tyres give)
    ts_<variant>.pm               the same as a plain .pm (unused: rF2 takes the UltraChassis, and the kart on the .pm
                                  alone crashed the game as it loaded)
    ts_<car>.hdv                  per engine: the kart's mass, weight split, centre of gravity, drag (no wings, no
                                  downforce), one chain ratio, a locked rear axle, the centrifugal clutch, rear brakes
                                  only, 25 degrees of lock; the track and wheelbase forced to the source's
    ts_<car>_engine.ini           the Honda's torque table with the governor folded in (cars.governed_torque)
    TechspeedKart.tbc, ts_kart_<f|r>.tgm
                                  the tyres: the sample's, scaled to 10x4.50-5 / 11x7.10-5 on 5" rims. Stand-ins: the
                                  .tgm's lookup table ([LookupData], what rF2's tTool computes from the tyre's build)
                                  is still the car tyre's, so the tyre's size is right but not how it deflects and
                                  grips. Load the .tgm files in tTool (rF2 Dev Mode, +tTool) to recompute it.

Frames: rF2 is Y-up, +X left, +Z back. The graphics are exported with the reference plane (rF2's y = 0) REF_HEIGHT
over the ground, so the corners' ride height is REF_HEIGHT; the .pm is in the same frame as the meshes. The .hdv's
positions are relative to the rear axle's centre on the reference plane.
"""
import math
import os
import re

import numpy as np

from cars import governed_torque

REF_HEIGHT = 0.035           # the reference plane over the ground: the stretched sample's front ride height (~3.6 cm)
STEER_LOCK = 25.0            # road wheel lock (degrees) (cars: steer_lock 100 at the wheel, ratio 4)
TYRES = {                    # radius, width, rim radius (5" rims), the source's
    "f": (0.128, 0.125, 0.0635),
    "r": (0.140, 0.185, 0.0635),
}
TYRE_MASS = {"f": 1.1, "r": 1.4}     # kg, a kart tyre (the car tyre's 9.4)
RIM_MASS = {"f": 1.0, "r": 1.3}      # kg, a 5" aluminium rim with its hub
FUEL_DENSITY = 0.74
UPGRADES = "ts_upgrades.ini"
SAMPLE_TGM = {"f": "BFGoodrich_g-ForceSport_195-55-R15x7", "r": "BFGoodrich_g-ForceSport_225-50-R16x7"}
CORNERS = (("FRONTLEFT", "fl", "LF"), ("FRONTRIGHT", "fr", "RF"), ("REARLEFT", "rl", "LR"), ("REARRIGHT", "rr", "RR"))


def rf2(p):
    """Source (x right, y forward, z up, ground at 0) to the rF2 graphics frame (reference plane at y 0)."""
    return np.array([-p[0], p[2] - REF_HEIGHT, -p[1]])


def fmt(v):
    """(x,y,z) as the sample's files write it: no spaces (the UltraChassis reader may not take them)."""
    return "(%s)" % ",".join("%.4f" % float(a) for a in v)


# ----------------------------------------------------------------- chassis
# The chassis is Studio 397's SkipBarber's (its UltraChassis file, its .pm and the .hdv's lines tied to them) stretched
# to the kart: x by the front tracks' ratio, z by the wheelbases', y by the tyres' radii (stretch_of), the rear wheels
# moved out along their axles to the kart's rear track, every link's length worked out again. The kart's own chassis
# (its links laid out from the source's kingpins) read invalid from the first physics step whatever was tried, while
# the stretched sample ran (2026-11-24, test kart S1); its layout, link angles and steering table stay the car's.
# Masses: the frame's halves and the spindles the kart's (inertia scaled with the mass and the stretch), the wheels the
# tyre model's own mass and inertia plus the rim's (the sample's ModelWheelsIncludeAllTireMass=1: rF2 takes the tyre's
# off the wheel, and below zero it fails). Joint rates scale with the lighter body's mass, rotational ones with its
# inertia, so the parts ring as the car's.
def _vec(s):
    return np.array([float(v) for v in s.strip("()").split(",")])


def _fv(v):
    return "(%s)" % ",".join("%.6f" % float(a) for a in v)


def stretch_of(sample_hdv, wheels, ky):
    """The stretch (x, y, z) from the sample car to the kart, how far each rear wheel moves out after it, the kart's
    tracks and wheelbase."""
    t = open(sample_hdv, encoding="latin-1").read()
    tf = float(re.search(r"(?m)^FrontWheelTrackRange=\(([0-9.]+)", t).group(1))
    tr = float(re.search(r"(?m)^RearWheelTrackRange=\(([0-9.]+)", t).group(1))
    wb = float(re.search(r"(?m)^LeftWheelBase=([0-9.]+)", t).group(1))
    w = {k: rf2(v) for k, v in wheels.items()}
    kart = dict(track_f=float(w["LF"][0] - w["RF"][0]), track_r=float(w["LR"][0] - w["RR"][0]),
                wheelbase=float(w["LR"][2] - w["LF"][2]))
    k = np.array([kart["track_f"] / tf, ky, kart["wheelbase"] / wb])
    rear_out = (kart["track_r"] - tr * k[0]) / 2
    return k, rear_out, kart


def _axis_factors(k):
    """How a body's inertia (about x, y, z) grows with the stretch."""
    kx, ky, kz = k
    return np.array([(ky * ky + kz * kz) / 2, (kx * kx + kz * kz) / 2, (kx * kx + ky * ky) / 2])


def write_chassis(src, dst, k, rear_out, frame_mass, spindle_mass, wheel_mass, wheel_inertia, kingpin_x):
    """The sample's UltraChassis stretched (see above). spindle_mass / wheel_mass / wheel_inertia: {"FL": ...}.
    kingpin_x: {"FL": x, "FR": x} the front spindles' centres across (rF2 frame): the kart's kingpins, the links' outer
    ends going with them and the stub axles longer, so the wheels steer about them (about the stretched car's, ~8 cm
    further out, the wheels swung away from the kingpins, arms and tie rods drawn on the frame)."""
    blocks = re.split(r"(?m)^(?=\[)", open(src, encoding="latin-1").read().replace("\r\n", "\n"))

    def name(b):
        m = re.search(r'(?m)^Name="([^"]+)"', b)
        return m.group(1) if m else None

    def side(n):
        return 1.0 if n[1] == "L" else -1.0

    pos, mass0, inertia0 = {}, {}, {}
    for b in blocks:
        n, p = name(b), re.search(r"(?m)^Position=(\([^)]*\))", b)
        if n and p:
            pos[n] = _vec(p.group(1)) * k
            if n[:2] in ("RL", "RR") and n.endswith("WHEEL"):
                pos[n][0] += side(n) * rear_out
            mass0[n] = float(re.search(r"(?m)^Mass=([0-9.eE+-]+)", b).group(1))
            inertia0[n] = _vec(re.search(r"(?m)^Inertia=(\([^)]*\))", b).group(1))
    moved = {c: kingpin_x[c] - pos[c + "_SPINDLE"][0] for c in kingpin_x}
    for c, dx in moved.items():
        pos[c + "_SPINDLE"][0] += dx
    subs = [n for n in pos if n.endswith("SUBBODY")]
    sub0 = sum(mass0[n] for n in subs)
    mass, inertia = dict(mass0), dict(inertia0)
    f = _axis_factors(k)
    for n in pos:
        if n in subs:
            mass[n] = mass0[n] * frame_mass / sub0
        elif n.endswith("SPINDLE"):
            mass[n] = spindle_mass[n[:2]]
        elif n.endswith("WHEEL"):
            mass[n], inertia[n] = wheel_mass[n[:2]], np.asarray(wheel_inertia[n[:2]], float)
            continue
        else:
            continue
        inertia[n] = inertia0[n] * mass[n] / mass0[n] * f

    def put(b, key, value):
        return re.sub(r"(?m)^%s=.*$" % re.escape(key), lambda _: "%s=%s" % (key, value), b)

    out = []
    for b in blocks:
        n = name(b)
        if b.startswith("[RigidBody]") and n in pos:
            b = put(b, "Position", _fv(pos[n]))
            b = put(b, "Mass", "%.4f" % mass[n])
            b = put(b, "Inertia", _fv(inertia[n]))
        elif b.startswith("[Constraint]") and n:
            ba = re.search(r'(?m)^BodyA="([^"]+)"', b).group(1)
            bb = re.search(r'(?m)^BodyB="([^"]+)"', b).group(1)
            offs = {}
            for key in ("LocalOffsetA", "LocalOffsetB"):
                m = re.search(r"(?m)^%s=(\([^)]*\))" % key, b)
                if m:
                    offs[key] = _vec(m.group(1)) * k
            if n[:2] in ("RL", "RR") and n.endswith("_BJ") and "LocalOffsetB" in offs:
                offs["LocalOffsetB"][0] += side(n) * rear_out          # the wheel on its spindle, further out
            if n[:2] in moved and n.endswith("_BJ") and "LocalOffsetB" in offs:
                offs["LocalOffsetB"][0] -= moved[n[:2]]                # the wheel where it was, its spindle moved
            for key, v in offs.items():
                b = put(b, key, _fv(v))
            if re.search(r"(?m)^Type=Bar_2", b):
                L = float(np.linalg.norm(pos[ba] + offs["LocalOffsetA"] - pos[bb] - offs["LocalOffsetB"]))
                b = put(b, "MinError0", "%.6f" % L)
                b = put(b, "MaxError0", "%.6f" % (L + 1e-6))
            if re.search(r"(?m)^Type=(AnisoOriJoint|PureHinge)", b):
                r = min(min(inertia[x]) / min(inertia0[x]) for x in (ba, bb))
            else:
                r = min(mass[x] / mass0[x] for x in (ba, bb))
            b = re.sub(r"(?m)^((?:Spring|Damper)Rate\d)=([0-9.eE+-]+)",
                       lambda m: "%s=%.4g" % (m.group(1), float(m.group(2)) * r), b)
        out.append(b)
    with open(dst, "w", newline="\r\n", encoding="latin-1") as fh:
        fh.write("".join(out))
    return pos


def write_pm(src, dst, k, rear_out, spindle_mass, wheel_mass, kingpin_x):
    """The sample's .pm stretched as the UltraChassis (rF2 reads it next to it), the kart's spindle and wheel masses,
    the front spindles and their links' outer ends on the kingpins (write_chassis)."""
    blocks = re.split(r"(?m)^(?=\[)", open(src, encoding="latin-1").read().replace("\r\n", "\n"))
    moved = {}
    for b in blocks:
        m = re.search(r"(?m)name=(f[lr])_spindle", b)
        if b.startswith("[BODY]") and m:
            c = m.group(1).upper()
            moved[c] = kingpin_x[c] - _vec(re.search(r"\bpos=(\([^)]*\))", b).group(1))[0] * k[0]
    out = []
    for b in blocks:
        m = re.search(r"(?m)name=(\w+)", b)
        n = m.group(1) if m else ""
        b = re.sub(r"\b(pos|neg)=(\([^)]*\))", lambda mm: "%s=%s" % (mm.group(1), _fv(_vec(mm.group(2)) * k)), b)
        c = n[:2].upper()
        neg = re.search(r"negbody=(f[lr])_spindle", b)
        if b.startswith("[BAR]") and neg:
            dx = np.array([moved[neg.group(1).upper()], 0.0, 0.0])
            b = re.sub(r"\bneg=(\([^)]*\))", lambda mm: "neg=%s" % _fv(_vec(mm.group(1)) + dx), b)
        if b.startswith("[BODY]") and n.endswith("spindle") and c in moved:
            dx = np.array([moved[c], 0.0, 0.0])
            b = re.sub(r"\bpos=(\([^)]*\))", lambda mm: "pos=%s" % _fv(_vec(mm.group(1)) + dx), b)
        if b.startswith("[BODY]") and c in wheel_mass:
            if n.endswith("wheel"):
                if c[0] == "R":
                    shift = np.array([(1 if c[1] == "L" else -1) * rear_out, 0.0, 0.0])
                    b = re.sub(r"\bpos=(\([^)]*\))", lambda mm: "pos=%s" % _fv(_vec(mm.group(1)) + shift), b)
                b = re.sub(r"mass=\([^)]*\)", "mass=(%.3f)" % wheel_mass[c], b)
            elif n.endswith("spindle"):
                b = re.sub(r"mass=\([^)]*\)", "mass=(%.3f)" % spindle_mass[c], b)
        out.append(b)
    with open(dst, "w", newline="\r\n", encoding="latin-1") as fh:
        fh.write("".join(out))


PUSHROD_RISE = 0.15          # the spring's body end straight above its spindle end (m)
GRAPHIC_DROP = 0.045         # the drawn body lowered onto the wheels (write_hdv's GraphicalOffset; looks only)


def stretch_hdv(t, k, rear_out, kart, pos):
    """The .hdv's lines tied to the chassis, stretched with it (its other values set by write_hdv). pos: the chassis'
    bodies' places (write_chassis)."""
    for key in ("SteeringShaftBaseLeft", "SteeringShaftBaseRight", r"Undertray\d\d"):
        t = re.sub(r"(?m)^(%s)=(\([^)]*\))" % key, lambda m: "%s=%s" % (m.group(1), _fv(_vec(m.group(2)) * k)), t)
    # the steering table: its middle stretched, its travel to full lock the kart's 25 degrees on the stretched arm (the
    # sample's rack travel stretched across, x 0.83, on an arm shortened fore and aft, x 0.46, turned the wheels ~37
    # degrees, into the floor plate)
    rows = [(_vec(a) * k, _vec(b) * k) for a, b in re.findall(r"(?m)^SteeringInnerTable=(\([^)]*\)):(\([^)]*\))", t)]
    mid = ((rows[0][0] + rows[1][0]) / 2, (rows[0][1] + rows[1][1]) / 2)
    travel = kart["steer_arm"] * math.sin(math.radians(STEER_LOCK))
    it = iter(rows)

    def table(_):
        a, b = next(it)
        da, db = a - mid[0], b - mid[1]
        return "SteeringInnerTable=%s:%s" % (_fv(mid[0] + da * travel / abs(da[0])), _fv(mid[1] + db * travel / abs(db[0])))
    t = re.sub(r"(?m)^SteeringInnerTable=\([^)]*\):\([^)]*\)", table, t)
    t = re.sub(r"(?m)^CorrectedInnerSuspHeightAll=(\([^)]*\))",
               lambda m: "CorrectedInnerSuspHeightAll=%s" % _fv(_vec(m.group(1)) * k[1]), t)
    t = re.sub(r"(?m)^FrontWheelTrackRange=\([^)]*\)", "FrontWheelTrackRange=(%.4f,0,1)" % kart["track_f"], t)
    t = re.sub(r"(?m)^RearWheelTrackRange=\([^)]*\)", "RearWheelTrackRange=(%.4f,0,1)" % kart["track_r"], t)
    t = re.sub(r"(?m)^(Left|Right)WheelBase=[0-9.]+", lambda m: "%sWheelBase=%.4f" % (m.group(1), kart["wheelbase"]), t)
    parts = re.split(r"(?m)^(?=\[)", t)
    for i, part in enumerate(parts):
        sec = part.split("]")[0].strip("[")
        if sec not in ("FRONTLEFT", "FRONTRIGHT", "REARLEFT", "REARRIGHT"):
            continue
        corner = ("F" if sec.startswith("FRONT") else "R") + ("L" if "LEFT" in sec else "R")
        m = re.search(r"(?m)^PushrodOutboard=\(1:\w+:(\([^)]*\))", part)
        # on the spindle, from its centre (the sample's rear corners give none: the spindle's centre)
        outboard = _vec(m.group(1)) * k if m else np.zeros(3)
        part = re.sub(r"(?m)^(PushrodOutboard=\(1:\w+:)(\([^)]*\))", lambda mm: mm.group(1) + _fv(outboard), part)
        # the spring stands straight up from its spindle end (its body end is given from the wheel's centre). The
        # stretched sample's pushrods lay nearly flat (0.38 m in, 0.06 up): a wheel moving up barely worked the spring
        # (~0.27 of the travel, ~7% of its rate at the wheel) and the body rode up and down on the wheels
        from_wheel = outboard + pos[corner + "_SPINDLE"] - pos[corner + "_WHEEL"]
        part = re.sub(r"(?m)^PushrodBody=\([^)]*\)",
                      lambda mm: "PushrodBody=%s" % _fv(from_wheel + np.array([0.0, PUSHROD_RISE, 0.0])), part)
        # the ride height the sample's setting picks, stretched; one setting
        m = re.search(r"(?m)^RideHeightRange=\(([^,]+),([^,]+),", part)
        sel = int(re.search(r"(?m)^RideHeightSetting=(\d+)", part).group(1))
        rh = (float(m.group(1)) + sel * float(m.group(2))) * k[1]
        part = re.sub(r"(?m)^RideHeightRange=\([^)]*\)", "RideHeightRange=(%.5f,0,1)" % rh, part)
        part = re.sub(r"(?m)^RideHeightSetting=\d+", "RideHeightSetting=0", part)
        parts[i] = part
    return "".join(parts)


# ----------------------------------------------------------------- engine
ENGINE = """// %(name)s: engine (tools/rf2_physics.py). Torque at the crank, Nm: the Honda's curve with the governor folded
// in (cars.governed_torque), the chain losses as the .hdv's GeneralTorqueMult. rF2's air/fuel engine model, as the
// sample's: per rpm (rpm, coast torque, full throttle torque, throttle to hold idle, pressure exponent), the throttle's
// share of air in 16 steps and the fuel mixture in 4 (both at the reference here: the torque is the table's)
ReferenceConditions=(101325,1.225,0.073)
%(table)s
FuelAirMixtureTable=(0.0, 0.1)
FuelAirMixtureEffects=(0.00, 0.00)
FuelAirMixtureEffects=(0.10, 0.11)
FuelAirMixtureEffects=(0.20, 0.22)
FuelAirMixtureEffects=(0.30, 0.33)
FuelAirMixtureEffects=(0.40, 0.44)
FuelAirMixtureEffects=(0.50, 0.55)
FuelAirMixtureEffects=(0.60, 0.66)
FuelAirMixtureEffects=(0.70, 0.77)
FuelAirMixtureEffects=(0.80, 0.88)
FuelAirMixtureEffects=(0.89, 0.99)
FuelAirMixtureEffects=(1.00, 1.00)
FuelAirMixtureEffects=(1.00, 0.97)
FuelAirMixtureEffects=(0.97, 0.90)
FuelAirMixtureEffects=(0.85, 0.80)
FuelAirMixtureEffects=(0.65, 0.60)
FuelAirMixtureEffects=(0.40, 0.40)
FuelAirMixtureEffects=(0.10, 0.10)
FuelAirMixtureEffects=(0.00, 0.00)
FuelConsumption=%(fuel).2e
FuelEstimate=1.0
FuelDensity=0.74
EngineInertia=%(inertia).3f
IdleRPMLogic=(%(idle_lo)d, %(idle)d)
LaunchEfficiency=0
LaunchRPMLogic=(2600, 3200)
LaunchVariables=0
RevLimitRange=(%(limiter)d, 0, 1)
RevLimitSetting=0
RevLimitAvailable=1
RevLimitLogic=0
RevLimitHardTime=0.1
EngineMapRange=(0, 1, 1)
EngineMapSetting=0
EngineBrakingMapRange=(0, 0.0005, 1)
EngineBrakingMapSetting=0
EngineBoostRange=(0, 0, 1)
EngineBoostSetting=0
OptimumOilTemp=95.0
CombustionHeat=20.0
EngineSpeedHeat=4.0e-04
OilMinimumCooling=9.0e-3
OilWaterHeatTransfer=(0.014, 8.1e-5)
WaterMinimumCooling=8.0e-3
RadiatorCooling=(8.0e-6, 8.0e-5)
LifetimeEngineRPM=(5000, 250)
LifetimeOilTemp=(130.0, 5.0)
LifetimeAvg=360000
LifetimeVar=0
EngineEmission=%(emission)s
EngineSound=%(emission)s
SpeedLimiter=0
OnboardStarter=1
StarterTiming=(0.3, 0.2, 1.0)
"""


def write_engine(path, car, emission):
    full = dict(governed_torque(car))
    rpms = sorted(set([0, 500, 1000] + list(range(1400, int(car["limiter"]) + 401, 200)) + list(full)))
    pts = sorted(full.items())

    def tq(rpm):
        return float(np.interp(rpm, [p[0] for p in pts], [p[1] for p in pts], right=0.0))

    vol = "VolumeFract=(%s)" % ",".join("%.3f" % (i / 15.0) for i in range(16))
    rows = []
    for r in rpms:
        idle = 0.08 if r < car["idle"] else 0.0
        coast = 1.0 + 0.0015 * r
        # the full-throttle column takes the engine braking back: rF2 adds the coast torque at any throttle (as the
        # table's own torque the 13hp topped out at 75 km/h at ~3400 rpm, ~6 Nm short); none past the governor
        full = tq(r) + coast if tq(r) > 0 else 0.0
        rows += ["RPMBase=(%d,%.2f,%.2f,%.3f,0.95)" % (r, -coast, full, idle), vol,
                 "MixtureFract=(1.0,1.0,1.0,1.0)"]
    table = "\n".join(rows)
    # AC burns rpm * throttle * fuel_consumption / 1000 l/s, i.e. fuel_consumption * 60 / 1000 litres a revolution at
    # full throttle; rF2's figure is the SkipBarber's (2.9e-5 for ~35 l/h at 6000 rpm) scaled by the same per revolution
    fuel = 2.9e-5 * (car["fuel_consumption"] * 60 / 1000.0) / (35.0 / 3600.0 / 100.0)
    with open(path, "w", newline="\r\n") as f:
        f.write(ENGINE % dict(name=car["name"], table=table, fuel=fuel, inertia=car["engine_inertia"],
                              idle=car["idle"], idle_lo=car["idle"] - 100, limiter=car["limiter"], emission=emission))


# ----------------------------------------------------------------- .hdv
def nospace(value):
    """A value's brackets without spaces, as the sample's files write them."""
    return re.sub(r"\s+", "", value) if value.lstrip().startswith("(") else value


def _set(text, key, value, section=None):
    """Every `key=` (or `key*=`, a multiplier) line (in `section` only, if given) set to value, its comment kept."""
    def sub(t):
        return re.sub(r"^(\s*)%s\*?=[^/\n]*?(\s*//.*)?$" % re.escape(key),
                      lambda m: "%s%s=%s%s" % (m.group(1), key, nospace(value), m.group(2) or ""), t, flags=re.M)
    if section is None:
        return sub(text)
    parts = re.split(r"(?m)^(?=\[)", text)
    return "".join(sub(p) if p.startswith("[%s]" % section) else p for p in parts)


def _drop(text, *patterns):
    return "\n".join(ln for ln in text.split("\n") if not any(re.search(p, ln) for p in patterns))


def write_hdv(path, sample_hdv, car, geo, pm, chassis, engine, tbc, gear_tag, stretch):
    """stretch: (k, rear_out, kart, pos) (stretch_of, write_chassis): the lines tied to the chassis go with it
    (stretch_hdv)."""
    t = open(sample_hdv, encoding="latin-1").read().replace("\r\n", "\n")
    # the sample's *ForceDistrib / *TorqueDistrib lines (the forces' shares on the frame's two halves) stay: without
    # them, despite the file's note that forces then go on evenly, the physics blew up as a session started
    t = _drop(t, r"^\s*SteerLockSpecial", r"^\s*Gear[2-9](Range|Special|Setting)")
    fuel = car["fuel_l"]
    mass = car["mass"] - fuel * FUEL_DENSITY
    L, W, H = 1.85, 1.40, 0.55                           # a box round the kart and its driver, inertia at 0.8 of its own
    inertia = tuple(0.8 * mass / 12.0 * v for v in (L * L + H * H, L * L + W * W, W * W + H * H))
    wb, tf, tr = geo["wheelbase"], geo["track_f"], geo["track_r"]
    s = [
        ("Mass", "%.1f" % mass), ("Inertia", "(%.2f, %.2f, %.2f)" % inertia),
        ("FuelTankPos", "(0.0, 0.10, %.3f)" % (-wb * 0.55)), ("FuelTankMotion", "(500.0, 0.6)"),
        ("Notes", '"%s"' % car["name"]),
        ("CGHeightRange", "(%.3f, 0.0, 1)" % (car["cg_height"] - REF_HEIGHT)), ("CGHeightSetting", "0"),
        ("CGRightRange", "(0.5, 0.005, 1)"), ("CGRightSetting", "0"),
        # (the weight split stays the sample's 0.604 rear, its frame's halves' masses and places are: the kart's 0.58)
        ("TireBrand", os.path.splitext(tbc)[0]),
        ("FuelRange", "(1.0, 0.5, %d)" % (int((car["fuel_max"] - 1.0) / 0.5) + 1)),
        ("FuelSetting", "%d" % int((fuel - 1.0) / 0.5)),
        ("NumPitstopsRange", "(0, 1, 1)"), ("NumPitstopsSetting", "0"),
        # no wings, no downforce: the kart's drag is the driver and the bumpers (cars: CdA)
        ("FWDragParams", "(0.0, 0.0, 0.0)"), ("FWLiftParams", "(0.0, 0.0, 0.0)"),
        ("RWDragParams", "(0.0, 0.0, 0.0)"), ("RWLiftParams", "(0.0, 0.0, 0.0)"),
        ("BodyDragBase", "(%.4f)" % (0.5 * 1.225 * car["drag_area"])),
        ("BodyDragHeightAvg", "(0.0)"), ("BodyDragHeightDiff", "(0.0)"),
        ("BodyFore", "(0.00, 0.0, 0.20)"), ("BodyCenter", "(0.0, 0.35, %.3f)" % (-wb * 0.45)),
        ("RadiatorDrag", "(0.0)"), ("RadiatorLift", "(0.0)"), ("OilRadiatorDrag", "(0.0)"), ("OilRadiatorLift", "(0.0)"),
        ("BrakeDuctDrag", "(0.0)"), ("BrakeDuctLift", "(0.0)"), ("VehicleWidth", "1.40"),
        ("DiffuserBasePlus", "(0.0, 0.0, 0.0, 0.0)"), ("DiffuserFrontHeightPlus", "(0.0, 0.0, 0.0, 0.1)"),
        ("DiffuserRake", "(0.0, 0.0, 0.0)"),
        # the chassis: the stretched sample's (write_chassis, stretch_hdv; its AlignWheels, CenterWheelsOnBodyX,
        # ModelWheelsIncludeAllTireMass kept)
        ("UltraChassis", chassis), ("PhysicalModelFile", pm),
        # the drawn body lowered onto the wheels (it doesn't touch the physics): in game the wheels sat ~4-5 cm lower on
        # the body than the model has them, the front knuckles below their yokes (2026-11-24). The physics' extra
        # height is still to be found (the garage's ride heights)
        ("GraphicalOffset", "(0.0,%.3f,0.0)" % -GRAPHIC_DROP),
        ("FrontAntiSwayRange", "(0, 0, 1)"), ("RearAntiSwayRange", "(0, 0, 1)"),
        ("FrontAntiSwaySetting", "0"), ("RearAntiSwaySetting", "0"),
        ("FrontToeInRange", "(0.0, 0.05, 1)"), ("FrontToeInSetting", "0"),
        ("RearToeInRange", "(0.0, 0.05, 1)"), ("RearToeInSetting", "0"),
        ("LeftCasterRange", "(12.0, 0.5, 1)"), ("LeftCasterSetting", "0"),
        ("RightCasterRange", "(12.0, 0.5, 1)"), ("RightCasterSetting", "0"),
        # steering: 200 degrees at the wheel for 25 at the road wheels (cars: steer_lock, steer_ratio)
        ("NominalMaxSteeringTorque", "4.0"),
        ("TurnsLockToLock", "%.4f" % (2 * car["steer_lock"] / 360.0)),
        ("SteerLockRange", "(%.1f, 0, 1)" % STEER_LOCK), ("SteerLockSetting", "0"),
        ("RearBrakeRange", "(1.0, 0.0, 1)"), ("RearBrakeSetting", "0"),
        ("BrakePressureRange", "(1.0, 0.0, 1)"), ("BrakePressureSetting", "0"),
        ("UpshiftAlgorithm", "(0.99, 0.0)"), ("DownshiftAlgorithm", "(0.5, 0.4, 0.4)"),
        ("Normal", os.path.splitext(engine)[0]),
        ("GeneralTorqueMult", "%.3f" % car["chain_eff"]), ("GeneralPowerMult", "1.0"),
        ("GeneralEngineBrakeMult", "1.0"),
        # one chain ratio behind a centrifugal clutch (cars: clutch_engage), a solid rear axle
        # (start, range): the second value is how many rpm it takes to bite fully (the sample's "(1500,-1)", -1 to
        # disable it); as (2200, 2800) the clutch would lock only at 5000 rpm, past the governor: it showed half in
        ("ClutchEngineRPM", "(%d, %d)" % (car["clutch_engage"][0], car["clutch_engage"][1] - car["clutch_engage"][0])),
        ("ClutchInertia", "0.003"),
        ("ClutchTorque", "60"), ("ClutchFriction", "0.5"), ("BaulkTorque", "60"),
        ("SemiAutomatic", "1"), ("AntiStallLogic", "(-1, 1, 10)"),
        ("AllowReverseAndNeutral", "(0, 1)"),
        ("FinalDriveRange", "(0, 0, 1)"), ("FinalDriveSpecial", '(0,,,"1,1,1,1")'), ("FinalDriveSetting", "0"),
        ("ForwardGears", "1"),
        ("Gear1Range", "(0, 1, %d)" % len(car["chain_options"])), ("Gear1Setting", "%d" % gear_tag),
        ("DiffPumpTorque", "0"), ("DiffPumpRange", "(0.0, 0.0, 1)"),
        ("DiffPowerRange", "(1.0, 0.0, 1)"), ("DiffCoastRange", "(1.0, 0.0, 1)"),
        ("DiffPreloadRange", "(5000, 0, 1)"),
    ]
    for k, v in s:
        t = _set(t, k, v)
    chain = "\n".join('Gear1Special=(%d,,,"%d,%d")  // %.3f' % (i, a, b, b / a)
                      for i, (a, b) in enumerate(car["chain_options"]))
    t = re.sub(r"(?m)^Gear1Range=.*$", lambda m: m.group(0) + "\n" + chain, t, count=1)
    t = _drop(t, r'^\s*Gear1Special=\(0,,,"15,31"\)')
    # the corners: stiff and short (a kart's frame flexes, it has no springs), rear brakes only
    for sec, n, key in CORNERS:
        front = sec.startswith("FRONT")
        # (the travels and bump stops stay the sample's: the kart's 4 / 15 mm, on the file's "base 0 ride height"
        # convention, may have left the wheel nowhere to sit)
        for k, v in (("CamberRange", "(0.0, 0.1, 1)"), ("CamberSetting", "0"),
                     ("PackerRange", "(0.0, 0.001, 1)"), ("PackerSetting", "0"),
                     # (straight on the wheel, stretch_hdv's upright pushrods: several times the tyres' own rate, a
                     # kart has no suspension, but no stiffer, the wheels being light against them)
                     ("SpringRange", "(%d, 0, 1)" % (600000 if front else 700000)), ("SpringSetting", "0"),
                     ("SlowBumpRange", "(9000, 0, 1)"), ("FastBumpRange", "(9000, 0, 1)"),
                     ("SlowReboundRange", "(9000, 0, 1)"), ("FastReboundRange", "(9000, 0, 1)"),
                     ("SlowBumpSetting", "0"), ("FastBumpSetting", "0"), ("SlowReboundSetting", "0"),
                     ("FastReboundSetting", "0"),
                     ("BrakeDiscRange", "(0.008, 0.0, 1)"), ("BrakeDiscInertia", "0.5"),
                     ("BrakeResponseCurve", "(-200, 0, 600, 900)"), ("BrakeFailure", "(0.0, 0.0)"),
                     ("BrakeTorque", "%d" % (1 if front else car["brake_torque"] // 2 * 2)),
                     ("BrakeTorqueAI", "%d" % (1 if front else car["brake_torque"] // 2 * 2))):
            t = _set(t, k, v, section=sec)
    t = stretch_hdv(t, *stretch)
    with open(path, "w", newline="\r\n", encoding="latin-1") as f:
        f.write("// %s (tools/rf2_physics.py, on Studio 397's SkipBarber .hdv)\n" % car["name"] + t)


# ----------------------------------------------------------------- tyres
def write_tgm(src, dst, end, mass):
    """The sample's tyre model, untouched but for its [Realtime] SizeMultiplier=(width, radius) and
    MassInertiaMultiplier=(mass, inertia x3), sized to the kart tyre: the placeholder Studio 397's tyre guide allows
    ("We do not recommend using this multiplier for tyres of greater size differences than a few millimetres except
    for use as place holders"). Editing the cross-section itself instead left the [LookupData] (tTool's analysis of
    that cross-section) describing another tyre: the physics blew up as a session started."""
    R, Wd, rim = TYRES[end]
    t = open(src, "rb").read().decode("latin-1")
    geo = [tuple(float(v) for v in m.split(",")) for m in re.findall(r"^Geometry=\(([^)]*)\)", t, re.M)]
    r_out = max(-g[1] for g in geo)
    w = 2 * max(abs(g[0]) for g in geo)
    m0 = float(re.search(r"(?m)^TotalMass=([0-9.eE+-]+)", t).group(1))
    # the mass and inertia stay the car tyre's (MassInertiaMultiplier 1): at 0.12 / 0.02 of them (a kart tyre's) every
    # value read invalid from the first step, the tyres' temperatures first (2026-11-24): the [LookupData] and the
    # thermal model are built for the tyre's own mass. `mass` is unused until tTool builds a kart tyre
    k_w, k_r, k_m = Wd / w, R / r_out, 1.0
    k_i = 1.0
    t = re.sub(r"(?m)^SizeMultiplier=\([^)]*\)", "SizeMultiplier=(%.4f,%.4f)" % (k_w, k_r), t)
    t = re.sub(r"(?m)^MassInertiaMultiplier=\([^)]*\)",
               "MassInertiaMultiplier=(%.4f,%.4f,%.4f,%.4f)" % (k_m, k_i, k_i, k_i), t)
    assert "SizeMultiplier=(%.4f" % k_w in t and "MassInertiaMultiplier=(%.4f" % k_m in t, src
    with open(dst, "wb") as f:
        f.write(t.encode("latin-1"))
    print("rF2: tyre %s: %s x (width %.3f, radius %.3f, mass %.3f)" % (end, os.path.basename(src), k_w, k_r, k_m))
    i0 = _vec(re.search(r"(?m)^TotalInertiaStandard=(\([^)]*\))", t).group(1))
    return m0 * k_m, i0 * k_i, k_r


def write_tbc(src, dst, tgm, grip):
    t = open(src, encoding="latin-1").read().replace("\r\n", "\n")
    out, end = [], None
    for ln in t.split("\n"):
        s = ln.strip()
        if s.startswith("FRONT:"):
            end = "f"
        elif s.startswith("REAR:"):
            end = "r"
        if end and s.startswith("TGM="):
            ln = 'TGM="%s" // tools/rf2_physics.py' % tgm[end]
        elif end and s.startswith("Radius="):
            ln = "Radius=%.4f" % TYRES[end][0]
        elif end and s.startswith("Width="):
            ln = "Width=%.4f" % TYRES[end][1]
        elif end and s.startswith("Rim="):
            ln = "Rim=(%.4f,400000,3000,3.0)" % TYRES[end][2]
        elif end and s.startswith("RadiusRPM="):
            ln = "RadiusRPM=0.0"
        elif end and (s.startswith("DryLatLong=") or s.startswith("WetLatLong=")):
            k, v = s.split("=", 1)
            a, b = (float(x) for x in v.split(")")[0].strip("(").split(","))
            ln = "%s=(%.3f,%.3f)" % (k, a * grip, b * grip)
        out.append(ln)
    with open(dst, "w", newline="\r\n", encoding="latin-1") as f:
        f.write("// Techspeed kart tyres (tools/rf2_physics.py, on Studio 397's SkipBarber .tbc)\n" + "\n".join(out))


# ----------------------------------------------------------------- all of it
def write_all(out_dir, sample_dir, variant, cars, wheels, kingpins):
    """The physics files for one version's cars. Returns {car_id: hdv file name}. kingpins: unused since the chassis is
    the stretched sample's (its links keep the car's layout)."""
    tbc = "TechspeedKart.tbc"
    tgm = {e: "ts_kart_%s" % e for e in ("f", "r")}
    tyre = {}
    for e in ("f", "r"):
        tyre[e] = write_tgm(os.path.join(sample_dir, SAMPLE_TGM[e] + ".tgm"), os.path.join(out_dir, tgm[e] + ".tgm"),
                            e, TYRE_MASS[e])
    sample_hdv = os.path.join(sample_dir, "skipbarber.hdv")
    # height: the tyres' radii against the car's (their size multipliers), so the wheel centres sit on the kart tyres
    k, rear_out, kart = stretch_of(sample_hdv, wheels, (tyre["f"][2] + tyre["r"][2]) / 2)
    # the steering arm's reach fore and aft (the sample's FL_STEERING link's spindle end, stretched): its travel sets
    # the lock (stretch_hdv)
    ch = open(os.path.join(sample_dir, "SkipBarber_Chassis.ini"), encoding="latin-1").read()
    arm = re.search(r'(?m)^Name="FL_STEERING"[\s\S]*?^LocalOffsetB=(\([^)]*\))', ch).group(1)
    kart["steer_arm"] = abs(float(_vec(arm)[2] * k[2]))
    geo = dict(wheelbase=kart["wheelbase"], track_f=kart["track_f"], track_r=kart["track_r"])
    w = {key: rf2(v) for key, v in wheels.items()}
    rear_axle = (w["LR"] + w["RR"]) / 2
    # masses (one chassis per version, sized on its first car: they differ by a few kg). The wheels hold their tyres
    car0 = cars[0][1]
    spindle_mass = {"FL": 1.5, "FR": 1.5, "RL": 2.0, "RR": 2.0}
    wheel_mass, wheel_inertia = {}, {}
    for c in ("FL", "FR", "RL", "RR"):
        e = "f" if c[0] == "F" else "r"
        m_rim, r = RIM_MASS[e], TYRES[e][0]
        wheel_mass[c] = tyre[e][0] + m_rim
        wheel_inertia[c] = tuple(tyre[e][1] + np.array([0.6, 0.35, 0.35]) * m_rim * r * r)
    frame = (car0["mass"] - car0["fuel_l"] * FUEL_DENSITY - sum(wheel_mass.values()) - sum(spindle_mass.values()))
    chassis, pm = "ts_%s_chassis.ini" % variant, "ts_%s.pm" % variant
    kingpin_x = {"FL": float(rf2(kingpins["LF"])[0]), "FR": float(rf2(kingpins["RF"])[0])}
    pos = write_chassis(os.path.join(sample_dir, "SkipBarber_Chassis.ini"), os.path.join(out_dir, chassis), k,
                        rear_out, frame, spindle_mass, wheel_mass, wheel_inertia, kingpin_x)
    write_pm(os.path.join(sample_dir, "SkipBarber.pm"), os.path.join(out_dir, pm), k, rear_out, spindle_mass,
             wheel_mass, kingpin_x)
    # no upgrades (the sample's swap in its own tyre brand)
    with open(os.path.join(out_dir, UPGRADES), "w", newline="\r\n") as f:
        f.write("// Techspeed kart: no upgrades (tools/rf2_physics.py)\nBaseVehiclePrice=0\n")
    out = {}
    for car_id, car in cars:
        write_tbc(os.path.join(sample_dir, "SkipBarber.tbc"), os.path.join(out_dir, tbc), tgm, car["tyre_grip"])
        engine = "%s_engine.ini" % car_id.replace("techspeed_", "ts_")
        # the engine on the right, behind the seat (kart_model.GX_X, GX_Y): relative to the rear axle on the ref plane
        em = rf2((0.49, -0.12, 0.25)) - np.array([0.0, 0.0, rear_axle[2]])
        write_engine(os.path.join(out_dir, engine), car, fmt(em))
        hdv = "%s.hdv" % car_id.replace("techspeed_", "ts_")
        tag = car["chain_options"].index(tuple(car["chain"]))
        write_hdv(os.path.join(out_dir, hdv), sample_hdv, car, geo, pm, chassis, engine, tbc, tag,
                  (k, rear_out, kart, pos))
        out[car_id] = hdv
    print("rF2: %s physics: the sample's chassis x %s, rear wheels %.3f m further out; frame %.1f kg, wheels %.1f / "
          "%.1f kg" % (variant, np.round(k, 3), rear_out, frame, wheel_mass["FL"], wheel_mass["RL"]))
    return out
