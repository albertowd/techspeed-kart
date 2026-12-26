# techspeed-kart

<img src="source/logos/logo.png" alt="Techspeed, kart equipment" width="300">

The Techspeed rental karts from Velopark, Brazil, for Assetto Corsa and BeamNG.drive. Both versions of the rental
are here: the v2 with the steel tube protector, and the earlier v1 with the rubber band. Each comes with three Honda
engines (9, 11 and 13 hp). They are modelled from photos of the real karts and drive like them: one gear, a
centrifugal clutch, a governed engine and a solid rear axle.

| | |
|---|---|
| ![Rental v2](docs/screens/1-rental.jpg) | ![Rental v1](docs/screens/2-rental-v1.jpg) |
| ![Rental v2 from behind](docs/screens/3-rental-rear.jpg) | ![Rental v1 from the side](docs/screens/4-rental-v1-side.jpg) |

## Karts

| Kart | Engine | Top speed | Weight with driver | Brakes |
|---|---|---|---|---|
| Techspeed Rental v2 9hp | Honda GX270 | ~72 km/h | 220 kg | rear |
| Techspeed Rental v2 11hp | Honda GX340 | ~78 km/h | 225 kg | rear |
| Techspeed Rental v2 13hp | Honda GX390 | ~81 km/h | 226 kg | rear |
| Techspeed Rental v1 9hp | Honda GX270 | ~72 km/h | 212 kg | rear |
| Techspeed Rental v1 11hp | Honda GX340 | ~78 km/h | 217 kg | rear |
| Techspeed Rental v1 13hp | Honda GX390 | ~81 km/h | 218 kg | rear |

- **Rental v2:** the steel tube protector all round, side pods, an engine cover, the fuel filler in the left pod and
  a ballast box beside it.
- **Rental v1:** a flat protector band on rubber buffers, two small side pods, the engine in the open and two ballast
  pins beside the seat.
- **Rental v2 13hp Christmas** (Assetto Corsa only): the same v2 13hp with a small Santa hat on the engine, which swings as
  you drive (with Custom Shaders Patch).

![The Christmas kart at Tarumã](docs/christmas.gif)

In BeamNG.drive the three rentals of each version share one chassis, so they weigh the same there: 140 kg (v2) and
132 kg (v1) without the driver. The game seats you in the kart, 89 kg by default; set your weight in the pause menu's
vehicle configuration, Occupants. AI karts run without a driver's weight unless you seat one there.

Every kart comes in its fleet's livery, karts 1 to 36, as on the real karts. The v2 wears Techspeed's new livery, gloss
black with red and yellow stripes, and the v1 is black, red and gold, both with Techspeed's own lettering and a yellow
number card. Beside the front number is the timing sensor, its green light blinking. Every third kart runs on worn tyres.
The Christmas kart comes only as number 25, for 25 December.

![Liveries](docs/liveries.jpg)

## Installing

Download the archives from the [releases page](https://github.com/albertowd/techspeed-kart/releases).

- **Assetto Corsa:** extract `techspeed_kart_ac.7z` into your `assettocorsa` folder. It adds seven cars,
  `techspeed_rental_*`, to `content/cars`. In the game they are listed as Techspeed Rental.
- **BeamNG.drive** (0.40 or later): put `techspeed_kart_beamng.zip` as it is in BeamNG's `mods` folder
  (`%LOCALAPPDATA%\BeamNG\BeamNG.drive\current\mods`). Pick Techspeed Kart in the vehicle list; the six rentals are
  its configurations. To update, replace the old zip with the new one; if you have `techspeed-kart-0.1.1-beamng.zip`
  from version 0.1.1, delete it first.

The karts were made for the Techspeed Velopark track, also on overtake.gg.

### Assetto Corsa needs Custom Shaders Patch

The karts run in plain Assetto Corsa, but with [Custom Shaders Patch](https://acstuff.club/patch/) they get:

- One gear, as on the real kart: no neutral or reverse. Without CSP the gearbox still has N and R; select first gear
  to move.
- Clutch heat (see below).
- The engine sounding louder from the cockpit than from outside, and the pedals and the driver's feet moving.
- Tyres that change with the rain, and a new tyre's red line that wears off over the first 2 km.
- A nose and rear cover that crumple in crashes.
- The ballast: its blocks and their weight.
- The nose, side pods, front panel and rear cover shaking as you drive, and the timing sensor's green light blinking.
- The Christmas kart's hat swinging; without CSP it stands still.

## Driving them

- **One gear and a centrifugal clutch.** Open the throttle and the clutch starts to bite at 2200 rpm and locks at
  2800 rpm (~53 km/h). Lift off and it lets go. There is no clutch pedal and nothing to shift. As on the real
  rentals, the brake pedal frees the clutch: it only couples with the brake off.
- **The clutch heats up while it slips.** Standing starts, and corners taken so slowly that the clutch has to slip
  on the way out, warm it up; it cools in the air. From 200 °C it loses grip, and at 320 °C it's ruined. Take the
  slow corners with some speed and it stays well below that. BeamNG.drive shows a warning at 150 °C; in Assetto
  Corsa the temperature shows in CSP's Lua debug app.
- **Top speed:** the Hondas keep their stock speed governor, which starts closing the throttle at 3750 rpm. On its
  own a 9hp runs out of breath at about 72 km/h; behind another kart or pushed in a bump draft, it gains up to
  ~3 km/h before the governor stops it (less in BeamNG.drive, see Known issues). The 11hp and 13hp have
  taller sprockets (26/65 and 27/65 against the 9hp's 24/65), so they reach about 78 and 81 km/h. The sprocket can
  be changed in the setup (see below).
- **Fuel:** as at the track, a rental runs two 25-minute heats on one tank. A full 6 l tank lasts ~55 min on the 9hp
  and ~45 min on the 13hp, and the 4 l the karts start with lasts a heat. The AI in Assetto Corsa plans its fuel
  from the same figures.
- **Brakes on the rear axle only**, as on the real rentals.

### Setup

Nothing is adjustable on the real rentals, so every setting starts as the kart is at the track; change them to suit
yourself.

- **Assetto Corsa** (the setup screen): the sprocket, the fuel, each tyre's pressure, the brake power (50 to 100%),
  each front wheel's camber (-2.0 to +1.0 degrees) and toe (about 1 degree either way), and the front's and the rear
  axle's stiffness (half to one and a half times the kart's), and the ballast (with Custom Shaders Patch).
- **BeamNG.drive** (Vehicle Config, Tuning): the brake power, the front and rear tyre pressures, the sprocket and
  the fuel at the start; the ballast is a part (Vehicle Config, Parts, Ballast).
- **Ballast**, 0 to 20 kg, as the rental tracks add it to even out the drivers' weights: painted steel blocks beside
  the seat, white 1 kg, yellow 2, red 5 and black 10, the fewest that make the weight (19 kg is 10 + 5 + 2 + 2). On
  the v2 they stand in the box by the left pod, the strap closed down on them and each one pinned to it; on the v1
  they stack on two pins in the same place. In Assetto Corsa you see them on your own kart only, not in replays or
  on other drivers' karts online.

## Known issues

- The physics are matched to videos of the real karts (top speeds, the 13hp's pull on the straights), but the
  handling isn't tuned by driving yet.
- BeamNG.drive: its tyres roll harder than real ones, so the karts carry less air drag there to reach the same top
  speeds; they coast down quicker and gain less from a draft than in Assetto Corsa.
- BeamNG.drive: the steering wheel's direction and the driver camera still need a look. The driver is the game's
  own seat occupant (BeamNG.drive 0.40 or later), drawn as a torso and head with no arms or legs, and sits a little
  high in the seat.
- In Assetto Corsa the karts have lower-detail models for distance; BeamNG.drive has none. Damage: in BeamNG.drive
  the bodywork dents and comes off; in Assetto Corsa (with CSP) the nose and rear cover crumple.

## Credits

- Assetto Corsa sounds and the starting point of the physics: the GoKart 0.5c mod by mclarenf1papa, bobskype, Lunae
  and SimonTek.
- BeamNG.drive engine sounds: the game's own samples.

To build the karts from source or work on them, see [CONTRIBUTING.md](CONTRIBUTING.md).
