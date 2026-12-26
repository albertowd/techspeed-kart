"""Car definitions shared by the AC and BeamNG converters.

Engine torque is crank torque in Nm (AC power.lut gets it after chain losses).
Masses include an 80 kg driver for rentals and a 75 kg driver for racing. The rentals are 140-146 kg without the driver (the
v1 8 kg less), as GX390 rental karts are: Sodikart's Sport 38 141 kg, IPK's senior rental 140 kg (their spec sheets,
2026-12-07). They were 110-116 kg, a first guess that left the BeamNG build short of mass for its nodes.

Honda figures (net, as installed with air cleaner and muffler: the performance curves on
engines.honda.com, read 2000-3600 rpm; above 3600 they fall on at the curves' own rate):
  GX270 270 cc 77x58  6.3 kW (8.4 hp)  @ 3600   19.1 Nm @ 2500   (16.8 Nm @ 3600)
  GX340 337 cc 82x64  8.0 kW (10.7 hp) @ 3600   26.0 Nm @ 2500   (21.3 Nm @ 3600)
  GX390 389 cc 88x64  8.7 kW (11.7 hp) @ 3600   26.3 Nm @ 2500   (23.1 Nm @ 3600)
They were the gross figures (6.7 / 8.2 / 9.6 kW), ~1 / 0.4 / 2.4 Nm more at 3600 rpm than the engines give
fitted.
Rental karts have no gearbox: one chain ratio behind a centrifugal clutch. The engines keep Honda's figures and
Honda's stock governor setting (no-load 3850 +/- 150 rpm): it starts closing the throttle at 3750 rpm and has it
shut at 4000 (governed_torque). Everything else that sets the speed is the kart's: drag (an upright adult, the
bumpers and the protector: CdA 1.0 m2), the chain (88%: a rental chain and worn sprockets; 97% on the league
13hp) and the hard rental tyres' rolling resistance (0.0216: the 0.025 fitted at the old 190 kg, the same force at
220). Fitted to videos of the real karts (2026-11-19): a 9hp tops out at 71-72 km/h alone, held
by drag a little below the governor, and gains at most ~3 km/h in a draft or a bump draft, where the governor stops
it; the 13hp does ~82 km/h alone in the league videos. That takes a taller sprocket on the bigger engines: 24/65
(9hp, ~0.0195 km/h per rpm on the 11" rears, governor shut at ~78), 26/65 (11hp), 27/65 (13hp, shut at ~88). Offline
model: 9hp 71.7 alone, +2.6 in a draft, +2.0 bump drafting; 11hp 78. The 13hp runs on Honda's gross curve (its
torque table): ~82 alone, reaching 81 in ~320 m from a 40 km/h corner, ~83-84 in a draft (the governor).

Racing 125: TaG-style 125 cc 2-stroke direct drive (~29 hp @ 11500 rpm),
CIK-style minimum weight 160 kg with driver. Placeholder until real data.
"""

RENTAL_COMMON = dict(
    variant="rental", source="rental",
    # centrifugal clutch: starts to bite at 2200, locks at 2800 rpm (~53 km/h on the 24/65 chain). Below
    # that it slips with the engine held near its torque peak, so slow corners taken flat out heat it up
    idle=1400, clutch_engage=(2200, 2800), clutch_lock=1.15,
    # the brake pedal frees the clutch (user, from the real karts: it only couples with the brake off): it starts
    # letting go at the first share of pedal and is free by the second
    brake_clutch=(0.05, 0.20),
    # Honda's stock governor: full throttle up to the first rpm, shut at the second. The hard rev limiter
    # (limiter) only backs it up
    governor=(3750, 4000), limiter=4100,
    # the kart's own losses (see the top of the file): air drag (Cd x frontal area, m2) on frontal_area, the
    # chain's efficiency and the tyres' rolling resistance coefficient
    drag_area=1.0, frontal_area=0.8, chain_eff=0.88, rolling_crr=0.0216,
    engine_inertia=0.020, cg_height=0.27, front_weight=0.42,
    brake_torque=150, brake_front_share=0.0, fuel_l=4.0, fuel_max=6.0,
    tyre_grip=0.93,                    # harder rental compound
    steer_lock=100, steer_ratio=4.0, ffb=18,
)

CARS = {
    "techspeed_rental_9hp": dict(RENTAL_COMMON,
        name="Techspeed Rental v2 9hp", engine="Honda GX270", cc=270, mass=220,
        chain=(24, 65), chain_options=[(22, 65), (23, 65), (24, 65), (25, 65)],
        torque=[(0, 0), (1400, 14.0), (2000, 18.6), (2500, 19.1), (3000, 18.6), (3600, 16.8),
                (4000, 15.2), (4300, 13.8), (4800, 10.3), (5200, 0)],
        # AC burns rpm * throttle * fuel_consumption / 1000 litres a second. At the track a rental runs two 25 min
        # heats on a tank: a lap at rental pace averages rpm * throttle ~2500 (0.074 l per 2.37 km lap of vp_2500
        # at 0.00019), so these give a full 6 l ~55 min (9hp), ~50 (11hp), ~45 (13hp), and the 4 l the karts start
        # with lasts a heat. (Honda's catalogue 2.5-3.5 L/h made a tank last over three hours.) The AI's fuel plan
        # comes from fuel_cons.ini, which export_ac works out from this.
        fuel_consumption=0.00070,
        bhp="9hp", top_kmh="~72"),
    "techspeed_rental_11hp": dict(RENTAL_COMMON,
        name="Techspeed Rental v2 11hp", engine="Honda GX340", cc=337, mass=225,
        chain=(26, 65), chain_options=[(24, 65), (25, 65), (26, 65), (27, 65)],
        torque=[(0, 0), (1400, 19.0), (2000, 24.7), (2500, 26.0), (3000, 24.5), (3600, 21.3),
                (4000, 19.0), (4300, 17.0), (4800, 12.6), (5200, 0)],
        fuel_consumption=0.00078,                 # a full tank ~50 min
        bhp="11hp", top_kmh="~78"),
    "techspeed_rental_13hp": dict(RENTAL_COMMON,
        name="Techspeed Rental v2 13hp", engine="Honda GX390", cc=389, mass=226,
        chain=(27, 65), chain_options=[(25, 65), (26, 65), (27, 65), (28, 65)],
        # Honda's gross curve (9.6 kW, the engine's "13 hp"), not the net one the other two use: the videos of the
        # rental 13hp (the user, 2026-11-20) show ~81 km/h at the end of a straight alone and ~84 in a draft; on the net
        # curve it tops out at ~80 and needs ~650 m to get there (78 at the end of Velopark's straight in game)
        torque=[(rpm, round(t * 1.10, 1)) for rpm, t in
                [(0, 0), (1400, 20.0), (2000, 25.0), (2500, 26.3), (3000, 26.1), (3600, 23.1),
                 (4000, 21.0), (4300, 19.2), (4800, 14.8), (5200, 0)]],
        fuel_consumption=0.00085,                 # a full tank ~45 min
        # a well-kept chain (the league karts): a league race video (2026-11-22, Velopark vp_1500, lap 1:18.7) pulls
        # ~0.75 m/s2 at 70-78 km/h where 88% gave 0.56 / 0.41 in game; the same air drag as the others (a 9hp video
        # matches the shared CdA 1.0 at 70-71 km/h)
        chain_eff=0.97,
        bhp="13hp", top_kmh="~82"),
    "techspeed_racing_125": dict(
        variant="racing", source="racing",
        name="Techspeed Racing 125", engine="125cc 2-stroke TaG", cc=125, mass=160,
        torque=[(0, 0), (2500, 5.0), (4000, 7.5), (6000, 11.0), (8000, 15.5), (9500, 18.2),
                (10500, 19.0), (11500, 18.3), (12500, 15.5), (13500, 11.0), (14500, 6.0), (15500, 0)],
        idle=2800, limiter=15000, clutch_engage=(4500, 6500), clutch_lock=1.6,
        chain=(11, 80), chain_options=[(10, 80), (11, 80), (11, 76), (12, 80), (11, 84)],
        engine_inertia=0.004, cg_height=0.26, front_weight=0.42,
        brake_torque=200, brake_front_share=0.30, fuel_l=4.0, fuel_max=8.0,
        tyre_grip=1.0, fuel_consumption=0.0007,
        drag_area=0.85 * 0.55, frontal_area=0.55, chain_eff=0.92, rolling_crr=0.008,   # a crouched driver
        steer_lock=100, steer_ratio=4.0, ffb=20,
        bhp="~29hp", top_kmh="~110"),
}

# Rental v1 (kart_model.VARIANTS["rental_v1"]): the first protector, a band instead of the steel tubes, with two
# small side pods and no engine cover; the same engines. ~8 kg lighter: the two steel tube rings and their hoops weigh
# more than the band, pods and cover together.
V1_MASS_DELTA = -8
for _hp in ("9hp", "11hp", "13hp"):
    _v2 = CARS["techspeed_rental_" + _hp]
    CARS["techspeed_rental_v1_" + _hp] = dict(_v2, variant="rental_v1", source="rental_v1",
                                               name="Techspeed Rental v1 " + _hp, mass=_v2["mass"] + V1_MASS_DELTA)

# the 13hp again with a Christmas hat on the engine's air box, a kart of its own so that nobody has to have it (AC only)
CHRISTMAS_CAR = "techspeed_rental_13hp_christmas"
CHRISTMAS_SKIN = "25_techspeed"      # its only livery, for 25 December (36 more made the download bigger)


def governed_torque(car, step=50):
    """The engine's full-throttle torque as the exporters write it: the torque table with the governor's throttle
    closing linearly from governor[0] to governor[1] rpm (nothing past it). Cars without a governor get the table."""
    pts = [(float(r), float(t)) for r, t in car["torque"]]
    if not car.get("governor"):
        return pts

    def tq(rpm):
        for (r0, t0), (r1, t1) in zip(pts, pts[1:]):
            if r0 <= rpm <= r1:
                return t0 + (t1 - t0) * (rpm - r0) / (r1 - r0)
        return 0.0
    full, shut = car["governor"]
    out = [p for p in pts if p[0] < full]
    rpm = full
    while rpm < shut:
        out.append((rpm, tq(rpm) * (shut - rpm) / (shut - full)))
        rpm += step
    out.append((float(shut), 0.0))
    out.append((float(car["limiter"]), 0.0))
    return out


def kmh_per_rpm(car, tyre_radius):
    """Road speed per engine rpm on the car's chain."""
    return 2 * 3.141592653589793 * tyre_radius * 60 / 1000 * car["chain"][0] / car["chain"][1]


# variants built and packed; the racing kart is parked for now (its definitions stay for later)
BUILD_VARIANTS = ("rental", "rental_v1")
ACTIVE_CARS = {cid: c for cid, c in CARS.items() if c["variant"] in BUILD_VARIANTS}


# what the AC converter builds
AC_CARS = dict(ACTIVE_CARS, **{CHRISTMAS_CAR: dict(CARS["techspeed_rental_13hp"], christmas_hat=True, skins=(CHRISTMAS_SKIN,),
                                                   name=CARS["techspeed_rental_13hp"]["name"] + " Christmas")})


def release_build():
    """True for the release build (tools/build_all.py --release, run by the GitHub release workflow)."""
    import os
    return os.environ.get("TECHSPEED_RELEASE") == "1"


def built_skins(names):
    """The skins a build carries: the source keeps every livery of the fleet (textures.FLEET_SIZE), the release
    build ships them all, a local build only the first (fewer previews to render, smaller archives). A car with
    "skins" of its own (the Christmas kart) carries those instead, in both builds."""
    names = sorted(names)
    return names if release_build() else names[:1]
